"""The WER cost of a 10k list from another domain, where few of its words are spoken.

Each target set is decoded with the shared 10k list of a *different* set of the same language, built exactly as
in eval_constructed.py (`build_lists`, same seed):
- English: 150 LibriSpeech test-clean clips (audiobooks) with the Earnings-22 10k list (earnings calls);
- Dutch: 150 VoxPopuli nl test clips (parliament) with the FLEURS nl 10k list (Wikipedia sentences).
Some list words do occur in the targets (common rare words): the clips' `list_words` say how many.

Metrics (Whisper normalisation): WER and U-WER against the list, false triggers (list words in the hypothesis
that the reference doesn't have) per 100 clips, CTC shortlist size. "none" is the reference point.

GPU job: python scripts/eval_wrong_domain.py --seed 0
Output: results/wrong_domain_seed{seed}.json
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from common import LANG, Scorer, clip, config, gold_words, join, line, load_model, normalizer, open_run, save

# target name -> (list source set, language)
PAIRS = {"librispeech_clean": ("earnings22", "English"), "voxpopuli_nl": ("fleurs_nl", "Dutch")}
CONFIGS = "none,static_a2,static_a4,ctc_a2,ctc_a4"


def load_target(name: str, n: int, seed: int):
    if name == "librispeech_clean":
        from rumblex.bench import iter_librispeech, sample_ids

        return list(iter_librispeech("test_clean", ids=sample_ids("test_clean", n, seed=seed)))
    from eval_constructed import load_set

    return load_set(name, n, seed=seed)[0]


def source_list(source: str, n: int, seed: int) -> list[str]:
    """The shared 10k list of `source` as eval_constructed.py builds it (same clips, gold words and seed)."""
    from eval_constructed import build_lists, load_set
    from wordfreq import top_n_list

    utts, language = load_set(source, n, seed=seed)
    ranked = top_n_list(LANG[language], 200_000)
    top5k = set(ranked[:5000])
    golds = [gold_words(u.transcript, top5k) for u in utts]
    return build_lists(golds, ranked, seed)[1]["shared10k"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default="librispeech_clean,voxpopuli_nl")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", default=CONFIGS, help="comma-separated config names")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    from rumble_bias.decoder import Glossary

    tr, enc = load_model(a.batch_size)
    outp = Path(a.out or f"results/wrong_domain_seed{a.seed}.json")
    out = open_run(outp, "sets")
    out.update(device=tr.device_name, dtype="float32", batch_size=a.batch_size, seed=a.seed)

    for target in a.targets.split(","):
        source, language = PAIRS[target]
        norm = normalizer(LANG[language])
        words = source_list(source, a.n, a.seed)
        t0 = time.perf_counter()
        gloss = Glossary(words, enc)
        build_s = time.perf_counter() - t0
        bias = {x for w in words for x in norm(w).split()}
        utts = load_target(target, a.n, a.seed)
        refs = [norm(u.transcript) for u in utts]
        audio, chunks = join([u.audio for u in utts])
        res = out["sets"].setdefault(target, {})
        res.update(
            list_source=source, language=language, audio_s=round(len(audio) / 16000, 1), list_size=len(words),
            glossary_build_s=round(build_s, 1), clips=[clip(r, bias, id=u.id) for u, r in zip(utts, refs)],
        )  # fmt: skip
        res.setdefault("configs", {})
        for name in a.only.split(","):
            if name in res["configs"]:
                continue
            cfg = config(name)
            tr.timing = dict.fromkeys(tr.timing, 0.0)
            t1 = time.perf_counter()
            items = tr.transcribe_biased(
                audio, chunks, None if cfg.mode == "none" else gloss, cfg, language=language
            )
            wall = time.perf_counter() - t1
            sc = Scorer(cfg, norm)
            for r, it in zip(refs, items):
                sc.add(r, norm(it.transcript.text), bias, it.spots)
            res["configs"][name] = r = sc.result(wall, res["audio_s"], tr.timing)
            print(f"{target} ({source} list) {name}: {line(r)}", flush=True)
            save(outp, out)


if __name__ == "__main__":
    main()
