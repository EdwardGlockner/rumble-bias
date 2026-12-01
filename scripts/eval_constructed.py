"""Constructed lists: every method on 100-word per-utterance lists and a shared 10k list.

Samples: load_set(name, 150, seed), Earnings-22 and FLEURS nl. Bias words: each
utterance's rare reference words (outside wordfreq's top 5k) plus distractors (wordfreq ranks 5k..200k and
other utterances' rare words).

Glossaries:
- per-utterance lists of N=100 (gold + distractors; utterances without rare words get distractors only);
- one shared list of N=10,000 for the whole set.

Configs: none, prompt (per-utterance lists only: 100 terms fit in a prompt, 10k don't), static trie, CTC-gated
trie. Metrics after Whisper normalisation: WER, B-WER / U-WER (Le et al. 2021, biased = in the utterance's
list), recall of the rare words, false triggers, and decode time. Every config is scored against both lists
and against the gold rare words, so "none" can be compared with each biased config.

The saved gate runs at α1 to α3 were made before the abandoned-prefix guard existed, so they ran with the other
two guards only (their `config` says so). At α4 that guard changes the gated runs by at most 0.03 WER.

GPU job: python scripts/eval_constructed.py --seed 0
Output: results/constructed_seed{seed}.json
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from common import LANG, clip, config, gold_words, join, load_model, normalizer, open_run, save, utt

from rumble_bias.metrics import BiasCounts

VOXPOPULI = (
    "facebook/voxpopuli",
    "42f01879c780b4a2e90ec0b4f616c2ece526e4f1",
    "nl/test-00000-of-00001.parquet",
)
MAX_S = 30.0


def load_voxpopuli_nl(n: int, seed: int = 0):
    """VoxPopuli nl test (CC0), sampled like rumblex's load_eval_set: clips with an empty `raw_text` are skipped
    (15), and so are clips over 30 s (5), before sampling n of the remaining 1,117 with numpy's RNG(seed)."""
    import io

    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import hf_hub_download
    from rumblex.bench import Utterance

    repo, rev, path = VOXPOPULI
    t = pq.read_table(hf_hub_download(repo, path, repo_type="dataset", revision=rev),
                      columns=["audio_id", "raw_text", "audio"])  # fmt: skip
    rows = []
    for aid, text, au in zip(*(t.column(c).to_pylist() for c in ("audio_id", "raw_text", "audio"))):
        if text.strip() and sf.info(io.BytesIO(au["bytes"])).duration <= MAX_S:
            rows.append((aid, text, au["bytes"]))
    rng = np.random.default_rng(seed)
    pick = sorted(rng.choice(len(rows), size=min(n, len(rows)), replace=False).tolist())
    utts = []
    for k in pick:
        aid, text, data = rows[k]
        audio, sr = sf.read(io.BytesIO(data), dtype="float32")
        if sr != 16000:
            raise ValueError(f"{aid}: expected 16 kHz, got {sr}")
        utts.append(Utterance(aid, audio, text, []))
    return utts, "Dutch"


def load_set(name: str, n: int, seed: int = 0):
    """rumblex's eval sets, plus voxpopuli_nl."""
    if name == "voxpopuli_nl":
        return load_voxpopuli_nl(n, seed)
    from rumblex.bench import load_eval_set

    return load_eval_set(name, n, seed=seed)


def shared_name(n: int) -> str:
    return f"shared{n // 1000}k" if n % 1000 == 0 else f"shared{n}"


def build_lists(golds, ranked, seed: int, shared_sizes=(10_000,)):
    """Per-utterance lists of 100 and nested shared lists: every shared list is all gold words plus the first
    N - len(gold) distractors of one 10k draw, so smaller lists are subsets of the 10k list and the 10k list is
    the same whatever sizes are asked for (same RNG calls). Lists above 10k are the 10k list plus distractors from a
    second, independent draw (seed + 10000), so they contain the 10k list and leave it unchanged."""
    all_gold = list(dict.fromkeys(g.lower() for gs in golds for g in gs))
    gold_set = set(all_gold)
    pool = [w for w in ranked[5000:] if w.isalpha() and len(w) > 3 and w not in gold_set]
    rng = np.random.default_rng(seed)
    per_utt = []
    for gs in golds:
        own = {g.lower() for g in gs}
        cand = [w for w in all_gold if w not in own] + list(rng.choice(pool, size=100, replace=False))
        per_utt.append(gs + list(rng.choice(cand, size=max(100 - len(gs), 0), replace=False)))
    draw = list(rng.choice(pool, size=10_000 - len(all_gold), replace=False))
    big = max(shared_sizes, default=0)
    if big > 10_000:
        taken = set(draw)
        rest = [w for w in pool if w not in taken]
        if big - 10_000 > len(rest):
            raise ValueError(f"shared list of {big}: only {10_000 + len(rest)} words available")
        draw += list(np.random.default_rng(seed + 10_000).choice(rest, size=big - 10_000, replace=False))
    shared = {}
    for n in shared_sizes:
        if n < len(all_gold):
            raise ValueError(f"shared list of {n}: needs N >= {len(all_gold)}")
        shared[shared_name(n)] = all_gold + draw[: n - len(all_gold)]
    return per_utt, shared


def configs(methods: list[str], lists=("utt100", "shared10k")):
    """[(name, list, config)]: "none", then every method on every list ("utt100/static_a2"). The prompt only
    goes with the per-utterance lists."""
    out = [("none", "none", config("none"))]
    for g in lists:
        out += [(f"{g}/{m}", g, config(m)) for m in methods if m != "prompt" or g == "utt100"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="earnings22,fleurs_nl")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument(
        "--methods",
        default="prompt,static_a2,static_a4,ctc_a1,ctc_a2,ctc_a3,ctc_a4,ctc_a8",
        help="comma-separated, as in common.config",
    )
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    from wordfreq import top_n_list

    from rumble_bias.decoder import Glossary

    tr, enc = load_model(a.batch_size)
    outp = Path(a.out or f"results/constructed_seed{a.seed}.json")
    out = open_run(outp, "sets")
    out.update(device=tr.device_name, dtype="float32", batch_size=a.batch_size, n=a.n, seed=a.seed)
    cfgs = configs(a.methods.split(","))

    for name in a.sets.split(","):
        utts, language = load_set(name, a.n, seed=a.seed)
        lang = LANG[language]
        norm = normalizer(lang)
        ranked = top_n_list(lang, 200_000)
        top5k = set(ranked[:5000])
        golds = [gold_words(u.transcript, top5k) for u in utts]
        per_utt, shared = build_lists(golds, ranked, a.seed)
        t0 = time.perf_counter()
        lists = {"none": None, "utt100": [Glossary(w, enc) for w in per_utt]}
        build_s = {"utt100": round(time.perf_counter() - t0, 2)}
        t0 = time.perf_counter()
        lists["shared10k"] = Glossary(shared["shared10k"], enc)
        build_s["shared10k"] = round(time.perf_counter() - t0, 2)
        bias_utt = [{x for w in ws for x in norm(w).split()} for ws in per_utt]
        bias_shared = {x for w in shared["shared10k"] for x in norm(w).split()}
        gold_sets = [{x for w in gs for x in norm(w).split()} for gs in golds]

        audio, chunks = join([u.audio for u in utts])
        refs = [norm(u.transcript) for u in utts]
        res = out["sets"].setdefault(name, {})
        res.update(
            language=language, audio_s=round(len(audio) / 16000, 1), glossary_build_s=build_s,
            clips=[clip(r, id=u.id) for u, r in zip(utts, refs)],
        )  # fmt: skip
        res.setdefault("configs", {})
        for cname, gkind, cfg in cfgs:
            if cname in res["configs"]:
                continue
            tr.timing = dict.fromkeys(tr.timing, 0.0)
            t1 = time.perf_counter()
            items = tr.transcribe_biased(audio, chunks, lists[gkind], cfg, language=language)
            wall = time.perf_counter() - t1
            hyps = [norm(it.transcript.text) for it in items]
            vs_utt, vs_shared, gold, rows = BiasCounts(), BiasCounts(), BiasCounts(), []
            own_shared = gkind == "shared10k"
            for i, (r, h) in enumerate(zip(refs, hyps)):
                row_u = utt(vs_utt, r, h, bias_utt[i], items[i].spots)
                row_s = utt(vs_shared, r, h, bias_shared, items[i].spots)
                rows.append(row_s if own_shared else row_u)
                gold.add(r, h, gold_sets[i])
            shortlist_recall = None
            if cfg.mode in ("ctc", "two_pass"):
                hit = tot = 0
                for it, gs in zip(items, golds):
                    sl = {t.lower() for t, _ in it.spots}
                    tot += len(gs)
                    hit += sum(g.lower() in sl for g in gs)
                shortlist_recall = round(hit / max(tot, 1), 4)
            r = {
                "config": cfg.__dict__,
                "list_words": (vs_shared if own_shared else vs_utt).report(),
                "vs_utt100": vs_utt.report(),
                "vs_shared10k": vs_shared.report(),
                "gold_rare_words": gold.report(),
                "shortlist_gold_recall": shortlist_recall,
                "wall_s": round(wall, 1),
                "rtf": round(wall / res["audio_s"], 4),
                "ms_per_clip": {
                    k.removesuffix("_s"): round(1000 * v / len(utts), 1) for k, v in tr.timing.items()
                },
                "utts": rows,
            }
            res["configs"][cname] = r
            g, f = r["gold_rare_words"], r["list_words"]
            print(
                f"{name} {cname}: WER {f['wer']} U-WER {f['u_wer']} B-WER {f['b_wer']} | rare recall "
                f"{g['biased_recall']} | FT/100utt {f['false_triggers_per_100_utts']} | "
                f"shortlist {shortlist_recall} | rtf {r['rtf']}",
                flush=True,
            )
            save(outp, out)


if __name__ == "__main__":
    main()
