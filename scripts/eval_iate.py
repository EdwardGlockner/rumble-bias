"""VoxPopuli nl with real Dutch lists from IATE (built by scripts/build_iate_lists.py).

One fixed list for all clips, not built from the transcripts:
- iate_full (~102k words): every reliable rare single-word Dutch IATE term.
- iate_ep (~14k words): IATE terms in parliament-like domains plus EP member names.
Clips: all 1,117 VoxPopuli nl test clips. Metrics (Whisper basic normaliser), counted
against the list: WER, U-WER, B-WER, recall of the list words that are spoken, false triggers (list words in the
hypothesis that the reference doesn't have) per 100 clips; also recall of all rare words (outside the Dutch top
5k), listed or not.

Configs (forced Dutch, greedy): none, static α2, CTC gate α4, gate shortlist with flat α2, two-pass flat α2.

GPU job: python scripts/eval_iate.py --list iate_ep
Output: results/{list}.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from common import DATA, Scorer, clip, config, join, line, load_model, normalizer, open_run, save

LISTS = DATA / "iate/lists.json"
BLOCK = 128
CONFIGS = "none,static_a2,ctc_a4,ctc_flat_a2,two_pass_a2"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", default="iate_ep", choices=["iate_ep", "iate_full"])
    ap.add_argument("--n", type=int, default=2000, help="clips (all 1,117 by default)")
    ap.add_argument("--only", default=CONFIGS, help="comma-separated config names")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    from eval_constructed import load_set
    from wordfreq import top_n_list

    from rumble_bias.decoder import Glossary

    words = json.loads(LISTS.read_text(encoding="utf-8"))["lists"][a.list]
    utts, language = load_set("voxpopuli_nl", a.n, seed=0)

    tr, enc = load_model(a.batch_size)
    norm = normalizer("nl")
    top5k = set(top_n_list("nl", 5000))
    t0 = time.perf_counter()
    gloss = Glossary(words, enc)
    build_s = time.perf_counter() - t0
    bias = {x for w in words for x in norm(w).split()}
    refs = [norm(u.transcript) for u in utts]
    outp = Path(a.out or f"results/{a.list}.json")
    out = open_run(outp)
    out.update(
        device=tr.device_name, dtype="float32", batch_size=a.batch_size, list=a.list, list_size=len(words),
        glossary_build_s=round(build_s, 1), audio_s=round(sum(len(u.audio) for u in utts) / 16000, 1),
        clips=[clip(r, bias, id=u.id) for u, r in zip(utts, refs)],
    )  # fmt: skip

    for name in a.only.split(","):
        if name in out["configs"]:
            continue
        cfg = config(name)
        sc, wall = Scorer(cfg, norm), 0.0
        tr.timing = dict.fromkeys(tr.timing, 0.0)
        for s in range(0, len(utts), BLOCK):
            audio, chunks = join([u.audio for u in utts[s : s + BLOCK]])
            t1 = time.perf_counter()
            items = tr.transcribe_biased(
                audio, chunks, None if cfg.mode == "none" else gloss, cfg, language=language
            )
            wall += time.perf_counter() - t1
            for r, it in zip(refs[s : s + BLOCK], items):
                rare = {w for w in r.split() if w.isalpha() and len(w) > 2 and w not in top5k}
                sc.add(r, norm(it.transcript.text), bias, it.spots, rare)
        out["configs"][name] = res = sc.result(wall, out["audio_s"], tr.timing)
        print(f"{a.list} {name}: {line(res)}", flush=True)
        save(outp, out)


if __name__ == "__main__":
    main()
