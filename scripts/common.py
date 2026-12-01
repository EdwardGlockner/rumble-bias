"""Shared by the eval scripts: where the data is, text normalisation, the configs and the result files.

A result file holds every clip once (`clips`: reference text, its word count and how many of its words are in
the list) and, for every config, one row per clip in the same order (`utts`: hypothesis, word errors, list
words written correctly, and the spotter's shortlist for the gated configs). The counts are enough to rebuild
every table without the word lists (scripts/summarise.py).
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from rumble_bias.metrics import BiasCounts

if TYPE_CHECKING:
    from rumble_bias.decoder import BiasConfig

# Datasets and built lists. Set RUMBLE_BIAS_DATA to move it.
DATA = Path(os.environ.get("RUMBLE_BIAS_DATA", "D:/datasets/rumble-bias"))
LANG = {"Dutch": "nl", "English": "en"}
WORD = re.compile(r"[^\W\d_](?:[\w'’\-]*\w)?")
# Every trie config runs with the three guards of rumble_bias.logits_processor.
GUARDS = {"repeat_decay": 0.0, "eos_guard": True, "abandon_decay": 0.5}
_NAME = re.compile(r"(static|ctc|ctc_flat|two_pass)_a([\d.]+)")


def config(name: str) -> BiasConfig:
    """ "none", "prompt" (first 100 entries), or a method and its bonus: "static_a2", "ctc_a4" (gate, bonus
    scaled by the spot score), "ctc_flat_a2" (gate, flat bonus), "two_pass_a2" (flat bonus)."""
    from rumble_bias.decoder import BiasConfig

    if name == "none":
        return BiasConfig("none")
    if name == "prompt":
        return BiasConfig("prompt", prompt_max=100)
    m = _NAME.fullmatch(name)
    if not m:
        raise ValueError(f"unknown config {name!r}")
    kind, alpha = m.group(1), float(m.group(2))
    tau = float("inf") if kind in ("ctc_flat", "two_pass") else 2.0
    return BiasConfig("ctc" if kind == "ctc_flat" else kind, alpha=alpha, tau=tau, **GUARDS)


def normalizer(lang: str):
    from whisper_normalizer.basic import BasicTextNormalizer
    from whisper_normalizer.english import EnglishTextNormalizer

    return EnglishTextNormalizer() if lang == "en" else BasicTextNormalizer()


def gold_words(text: str, top5k: set[str]) -> list[str]:
    """The rare words of a reference: outside the top 5k of the language, no digits, each once."""
    out, seen = [], set()
    for w in WORD.findall(text):
        lw = w.lower()
        if lw not in top5k and lw not in seen and not re.search(r"\d", w):
            seen.add(lw)
            out.append(w)
    return out


def load_model(batch_size: int):
    """(transcriber, encode): float32, on the GPU if there is one."""
    import torch

    from rumble_bias.decoder import BiasedTranscriber

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tr = BiasedTranscriber(device=device, dtype=torch.float32, batch_size=batch_size)
    tr.device_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    return tr, lambda s: tr.tokenizer.encode(s, add_special_tokens=False)


def join(pieces: list[np.ndarray]):
    """Clips laid end to end, and the chunk of each."""
    from rumblex.vad import SpeechChunk

    chunks, pos = [], 0
    for p in pieces:
        chunks.append(SpeechChunk(pos, pos + len(p)))
        pos += len(p)
    return np.concatenate(pieces), chunks


def clip(ref: str, words: set[str] | None = None, **ids) -> dict:
    row = {**ids, "ref": ref, "ref_words": len(ref.split())}
    if words is not None:
        row["list_words"] = sum(w in words for w in ref.split())
    return row


def utt(counts: BiasCounts, ref: str, hyp: str, words: set[str], spots=None) -> dict:
    """Add one clip to `counts` and return its row for the result file."""
    e, h = counts.errors, counts.b_hit
    counts.add(ref, hyp, words)
    row = {"hyp": hyp, "err": counts.errors - e, "hit": counts.b_hit - h}
    if spots:
        row["spots"] = spots
    return row


class Scorer:
    """One config's counts against one list per clip, and the rows saved for it."""

    def __init__(self, cfg: BiasConfig, norm, keep_spots: bool = True):
        self.cfg, self.norm, self.keep_spots = cfg, norm, keep_spots
        self.gated = cfg.mode in ("ctc", "two_pass")
        self.lst, self.rare, self.utts = BiasCounts(), BiasCounts(), []
        self.sl_hit = self.sl_tot = 0
        self.sl_size: list[int] = []

    def add(self, ref: str, hyp: str, words: set[str], spots, rare: set[str] | None = None) -> None:
        self.utts.append(utt(self.lst, ref, hyp, words, spots if self.keep_spots else None))
        if rare is not None:
            self.rare.add(ref, hyp, rare)
        if self.gated:
            short = {x for t, _ in spots for x in self.norm(t).split()}
            spoken = {w for w in ref.split() if w in words}
            self.sl_tot += len(spoken)
            self.sl_hit += len(spoken & short)
            self.sl_size.append(len(spots))

    def result(self, wall: float, audio_s: float, timing: dict) -> dict:
        n = max(len(self.utts), 1)
        res = {"config": self.cfg.__dict__, "list_words": self.lst.report()}
        if self.rare.utts:
            res["rare_words"] = self.rare.report()
        res.update(
            shortlist_list_recall=round(self.sl_hit / self.sl_tot, 4) if self.sl_tot else None,
            shortlist_mean=round(float(np.mean(self.sl_size)), 2) if self.sl_size else None,
            wall_s=round(wall, 1),
            rtf=round(wall / audio_s, 4),
            ms_per_clip={k.removesuffix("_s"): round(1000 * v / n, 1) for k, v in timing.items()},
            utts=self.utts,
        )
        return res


def line(res: dict) -> str:
    f = res["list_words"]
    rare = f" | rare recall {res['rare_words']['biased_recall']}" if "rare_words" in res else ""
    return (
        f"WER {f['wer']} U-WER {f['u_wer']} B-WER {f['b_wer']} | list recall {f['biased_recall']}{rare} | "
        f"FT/100 {f['false_triggers_per_100_utts']} | shortlist {res['shortlist_list_recall']} "
        f"({res['shortlist_mean']}/clip) | rtf {res['rtf']}"
    )


def open_run(path: Path, key: str = "configs") -> dict:
    """The result file so far (a run skips the configs it already holds), or an empty one."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {key: {}}


def save(path: Path, out: dict) -> None:
    """Indented JSON, but one line per clip row."""
    rows: list[str] = []

    def mark(o):
        if isinstance(o, dict):
            if "ref" in o or "hyp" in o:
                rows.append(json.dumps(o, ensure_ascii=False))
                return f"@row{len(rows) - 1}@"
            return {k: mark(v) for k, v in o.items()}
        return [mark(v) for v in o] if isinstance(o, list) else o

    text = json.dumps(mark(out), indent=1, ensure_ascii=False, default=str)
    text = re.sub(r'"@row(\d+)@"', lambda m: rows[int(m.group(1))], text)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
