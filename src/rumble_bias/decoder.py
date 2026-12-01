"""Rumble-2-Flash transcription with hotword biasing: one wrapper for every mode.

Modes (`BiasConfig.mode`):
- "none": plain greedy decoding (rumblex's transcriber).
- "prompt": glossary terms in the system prompt (`prompt=`), up to `prompt_max` of them.
- "static": trie biasing over the whole glossary, bonus alpha on every trie edge.
- "ctc": the CTC spotter shortlists each utterance's top entries; only those are biased, with bonus
  alpha * exp(score / tau). The spotter runs inside the first decoding step on the encoder states that the
  prefill just computed (forward hook on `ln_post`), so there is no second encoder pass.
- "two_pass": decode once unbiased (the "ctc" mode with alpha 0, so the text is the "none" output and the CTC
  shortlist comes from the same pass), add the glossary entries spelled close to that text (`firstpass`,
  ratio >= fp_threshold, top fp_top_k, score fp_score), then decode again biased like "ctc" on the union.
  Costs a second full decode; its time is under `first_pass_s`.

Built on `rumblex.transcriber.RumbleTranscriber` (subclassed, not modified): batching, feature padding and
output parsing are the same, so "none" here is exactly rumblex's output.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
import torch
from rumblex.transcriber import (
    MAX_TOKENS_OVERHEAD,
    MAX_TOKENS_PER_SECOND,
    ChunkTranscript,
    RumbleTranscriber,
    language_name,
    make_batches,
    parse_generated,
    prepare_clip,
    split_packed,
    zero_feature_padding,
)

from rumble_bias.ctc_spotter import BLANK, CTCSpotter, emissions_from_states
from rumble_bias.logits_processor import (
    ASR_TEXT_ID,
    FIRST_SPECIAL_ID,
    RowBias,
    TrieBiasProcessor,
    word_start_mask,
)
from rumble_bias.trie import Entry, TokenTrie

MODES = ("none", "prompt", "static", "ctc", "two_pass")


@dataclass
class BiasConfig:
    mode: str = "none"
    alpha: float = 3.0  # logit bonus per trie edge (static) or at spot score 0 (ctc)
    tau: float = 2.0  # ctc: bonus = alpha * exp(score / tau); inf gives a flat bonus alpha
    top_k: int = 20  # ctc: shortlist size per utterance
    min_score: float = -6.0  # ctc: drop spots below this
    beam: float = 10.0  # spotter pruning beam (>= -min_score; scores below -beam are lost)
    prompt_max: int = 50  # prompt mode: at most this many terms in the prompt
    repeat_decay: float = 1.0  # trie modes: gain multiplier for an entry each time it is emitted (1 = off)
    eos_guard: bool = False  # trie modes: no bias at steps where the unbiased argmax is a special token
    abandon_decay: float = 1.0  # trie modes: bonus multiplier on a prefix whose match died (1 = off)
    fp_threshold: float = 85.0  # two_pass: min rapidfuzz ratio (0-100) of an entry to the first-pass text
    fp_top_k: int = 20  # two_pass: at most this many fuzzy matches per utterance
    fp_score: float = 0.0  # two_pass: spot score given to fuzzy-only entries (0 = full alpha)

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")


class Glossary:
    """A hotword list compiled once: trie (with spotter) over decoder token ids."""

    def __init__(self, entries: Sequence[Entry | str], encode: Callable[[str], list[int]]):
        self.trie = TokenTrie.from_glossary(entries, encode)
        self.spotter = CTCSpotter(self.trie)
        self.terms = [e.term for e in self.trie.entries]
        self._norm_terms: list[str] | None = None

    @property
    def norm_terms(self) -> list[str]:
        """Lowercased terms without punctuation, for first-pass matching (computed once)."""
        if self._norm_terms is None:
            from rumble_bias.firstpass import norm_term

            self._norm_terms = [norm_term(t) for t in self.terms]
        return self._norm_terms

    def prompt(self, limit: int = 50) -> str | None:
        return ", ".join(self.terms[:limit]) or None


@dataclass
class BiasedChunk:
    transcript: ChunkTranscript
    spots: list[tuple[str, float]] = field(default_factory=list)  # (term, score) shortlisted


def check_token_ids(tokenizer, ctc_classes: int) -> None:
    """The ids this package hard-codes, checked against the loaded checkpoint."""
    found = {
        "<asr_text>": (tokenizer.convert_tokens_to_ids("<asr_text>"), ASR_TEXT_ID),
        "first special token": (tokenizer.vocab_size, FIRST_SPECIAL_ID),
        "CTC blank": (ctc_classes - 1, BLANK),
    }
    wrong = {k: v for k, v in found.items() if v[0] != v[1]}
    if wrong:
        raise ValueError(f"token ids differ from this checkpoint (found, expected): {wrong}")


class BiasedTranscriber(RumbleTranscriber):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from rumblex.aligner import CTCHead

        self.ctc = CTCHead.from_pretrained(self.model.name_or_path, device=self.device)
        check_token_ids(self.tokenizer, self.ctc.weight.shape[0])
        self.word_start = word_start_mask(self.tokenizer, FIRST_SPECIAL_ID)
        self.timing = {"spot_s": 0.0, "generate_s": 0.0, "processor_s": 0.0, "first_pass_s": 0.0}

    def shortlist(self, states: torch.Tensor, gloss: Glossary, cfg: BiasConfig) -> list[tuple[int, float]]:
        t0 = time.perf_counter()
        em = emissions_from_states(states, self.ctc.weight, self.ctc.bias, gloss.spotter.token_ids)
        spots = gloss.spotter.spot(em, top_k=cfg.top_k, min_score=cfg.min_score, beam=cfg.beam)
        self.timing["spot_s"] += time.perf_counter() - t0
        return [(s.entry, s.score) for s in spots]

    @torch.inference_mode()
    def transcribe_biased(
        self,
        audio: np.ndarray,
        chunks: Sequence,
        glossaries: Glossary | Sequence[Glossary | None] | None,
        cfg: BiasConfig,
        *,
        language: str | None = None,
    ) -> list[BiasedChunk]:
        """Transcribe each chunk of 16 kHz `audio`, biased towards its glossary (one shared or one per chunk)."""
        if glossaries is None or isinstance(glossaries, Glossary):
            glossaries = [glossaries] * len(chunks)
        results: list[BiasedChunk | None] = [None] * len(chunks)
        for idx in make_batches([c.duration for c in chunks], self.batch_size):
            out = self._run_biased(
                audio, [chunks[i] for i in idx], [glossaries[i] for i in idx], cfg, language
            )
            for i, r in zip(idx, out):
                results[i] = r
        return results  # type: ignore[return-value]

    def _first_pass(self, audio, batch, glosses, cfg: BiasConfig, language) -> list[list[tuple[int, float]]]:
        """two_pass: unbiased decode + CTC shortlist, then the union with fuzzy matches on the text."""
        from rumble_bias.firstpass import fuzzy_spots, merge_spots

        t0 = time.perf_counter()
        gen0 = self.timing["generate_s"]
        proc0 = self.timing["processor_s"]
        first = self._run_biased(
            audio, batch, glosses, replace(cfg, mode="ctc", alpha=0.0), language, ids=True
        )
        out = []
        for g, (r, ctc) in zip(glosses, first):
            if g is None:
                out.append([])
                continue
            fz = fuzzy_spots(g.norm_terms, r.transcript.text, cfg.fp_threshold, cfg.fp_top_k)
            out.append(merge_spots(ctc, fz, cfg.fp_score))
        # the first pass's generate and processor time count as first-pass time; its spotting stays in spot_s
        self.timing["generate_s"] = gen0
        self.timing["processor_s"] = proc0
        self.timing["first_pass_s"] += time.perf_counter() - t0
        return out

    def _run_biased(self, audio, batch, glosses, cfg: BiasConfig, language, ids: bool = False):
        clips = [prepare_clip(c.slice(audio)) for c in batch]
        mode = cfg.mode
        spots: list[list[tuple[int, float]]] = [[] for _ in batch]
        if mode == "two_pass":
            spots = self._first_pass(audio, batch, glosses, cfg, language)
        prompts = None
        if mode == "prompt":
            prompts = [g.prompt(cfg.prompt_max) if g else None for g in glosses]
            if all(p is None for p in prompts):
                prompts = None
        forced = language_name(language)
        inputs = self.processor.apply_transcription_request(audio=clips, language=forced, prompt=prompts)
        zero_feature_padding(inputs)
        # one encoder frame per audio placeholder, so the count per row is that clip's share of the states
        frames = (inputs["input_ids"] == self.model.config.audio_token_id).sum(-1).tolist()
        inputs = inputs.to(self.device, dtype=self.dtype)

        guards = (cfg.repeat_decay, cfg.eos_guard, cfg.abandon_decay)
        captured: list[torch.Tensor] = []
        processors = []
        if mode == "static":
            rows = [RowBias.static(g.trie, cfg.alpha) if g else None for g in glosses]
            processors.append(TrieBiasProcessor(rows, self.word_start, *guards))
        elif mode == "two_pass":
            rows = [
                RowBias.from_spots(g.trie, spots[k], cfg.alpha, cfg.tau) if g and spots[k] else None
                for k, g in enumerate(glosses)
            ]
            processors.append(TrieBiasProcessor(rows, self.word_start, *guards))
        elif mode == "ctc":

            def rows_from_prefill():
                out = []
                for k, (g, st) in enumerate(zip(glosses, split_packed(captured[0], frames))):
                    if g is None:
                        out.append(None)
                        continue
                    spots[k] = self.shortlist(st, g, cfg)
                    out.append(RowBias.from_spots(g.trie, spots[k], cfg.alpha, cfg.tau) if spots[k] else None)
                return out

            processors.append(TrieBiasProcessor(rows_from_prefill, self.word_start, *guards))

        hook = self.audio_tower.ln_post.register_forward_hook(lambda m, i, o: captured.append(o.detach()))
        t0 = time.perf_counter()
        try:
            from transformers import LogitsProcessorList

            max_new = int(max(c.duration for c in batch) * MAX_TOKENS_PER_SECOND) + MAX_TOKENS_OVERHEAD
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_new,
                do_sample=False,
                num_beams=1,
                logits_processor=LogitsProcessorList(processors) if processors else None,
            )
        finally:
            hook.remove()
        self.timing["generate_s"] += time.perf_counter() - t0
        self.timing["processor_s"] += sum(p.call_s for p in processors)
        if len(captured) != 1:
            raise RuntimeError(f"expected one encoder pass per generate(), saw {len(captured)}")

        gen = out[:, inputs["input_ids"].shape[1] :].tolist()
        results = []
        for k, (chunk, row) in enumerate(zip(batch, gen)):
            text_ids, lang = parse_generated(row, self._decode_special, forced)
            text = self.tokenizer.decode(text_ids, clean_up_tokenization_spaces=False).strip()
            tr = ChunkTranscript(chunk=chunk, text=text, language=lang, token_ids=text_ids)
            g = glosses[k]
            if ids:  # internal (first pass): keep entry ids
                results.append((BiasedChunk(tr), spots[k]))
            else:
                results.append(BiasedChunk(tr, [(g.terms[e], round(s, 3)) for e, s in spots[k]] if g else []))
        return results
