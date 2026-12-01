"""Earnings-21 with real lists: ConEC's per-call lists, or Rev's own list.

`--list conec` (built by scripts/build_conec.py): each call is decoded with its own list, rare words from its
slides and press release plus its participants' names, about 300 words. Unlike in eval_constructed.py the list
isn't built from the reference: in the manifest's clips (12.1 h of the 38) it
misses 60% of the rare words, and 85% of its words are never said.

`--list rev_oracle`: the same clips with Rev's global Earnings-21 list (earnings21/bias_lists, Interspeech
2022): words and phrases from the Earnings-21 references, 1,013 entries, one list for all calls. Entries are
biased as whole phrases, but only their words outside the top 5k are scored as list words, so "co" or "zoom"
don't count. The file is all capitals; `--as-given` passes the entries in as they are, otherwise a Title Case
form of each is added. No prompt config (the list is far over 100 entries).

Clips: CLIPS_PER_CALL random clips per call (seeded) from the manifest: 857 clips, about 3.7 h (4 calls have
fewer than 20). One sample, not two seeds: a call has only about 65 usable clips, so seeds would overlap a lot.
Metrics (Whisper English normaliser), counted against the list: WER, U-WER, B-WER, recall of the list words
that are spoken, false triggers (list words in the hypothesis that the reference doesn't have) per 100 clips.
Also recall of all rare words (outside the top 5k), listed or not, to catch side effects.

Configs (forced English, greedy): none; prompt (first 100 list words); static α2, α4; CTC gate α4; gate
shortlist with flat α2; two-pass flat α2.

GPU job: python scripts/eval_earnings21.py [--list rev_oracle] [--as-given]
Output: results/earnings21_{list}[_as_given]_seed{seed}.json
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from common import DATA, Scorer, clip, config, join, line, load_model, normalizer, open_run, save

MANIFEST = DATA / "conec_e21/manifest.json"
REV_LIST = DATA / "rev_speech/earnings21/bias_lists/oracle_list.txt"
CLIPS_PER_CALL = 20
CONFIGS = "none,prompt,static_a2,static_a4,ctc_a4,ctc_flat_a2,two_pass_a2"


def sample_clips(man: dict, seed: int, k: int = CLIPS_PER_CALL) -> dict[str, list[dict]]:
    rng = np.random.default_rng(seed)
    out = {}
    for cid in sorted(man["calls"]):
        clips = man["calls"][cid]["clips"]
        idx = sorted(rng.choice(len(clips), size=min(k, len(clips)), replace=False).tolist())
        out[cid] = [{**clips[i], "id": f"{cid}/{i}"} for i in idx]
    return out


def rev_list(norm, top5k: set[str], as_given: bool = False):
    """(entries, scored words) of Rev's list. The trie's case variants of "GOLDMAN SACHS" are only that and
    the lowercase form, so unless `as_given` the form a transcript has ("Goldman Sachs") is added."""
    from rumble_bias.trie import Entry

    lines = REV_LIST.read_text(encoding="utf-8").splitlines()
    phrases = list(dict.fromkeys(ln.strip() for ln in lines if ln.strip()))
    words = {x for ph in phrases for x in norm(ph).split()}
    scored = {w for w in words if w.isalpha() and len(w) > 2 and w not in top5k}
    if as_given:
        return phrases, scored
    titled = [" ".join(w[:1] + w[1:].lower() for w in ph.split()) for ph in phrases]
    return [Entry(ph, (t,)) if ph.isupper() else ph for ph, t in zip(phrases, titled)], scored


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--calls", type=int, default=0, help="first N calls only (smoke test)")
    ap.add_argument("--only", default=CONFIGS, help="comma-separated config names")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--list", default="conec", choices=["conec", "rev_oracle"])
    ap.add_argument("--as-given", action="store_true", help="Rev's list without the Title Case forms")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    import json

    from rumblex.audio import load_audio
    from wordfreq import top_n_list

    from rumble_bias.decoder import Glossary

    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    picked = sample_clips(man, a.seed)
    if a.calls:
        picked = dict(list(picked.items())[: a.calls])
    conec = a.list == "conec"
    names = [n for n in a.only.split(",") if conec or n != "prompt"]

    tr, enc = load_model(a.batch_size)
    norm = normalizer("en")
    top5k = set(top_n_list("en", 5000))
    stem = a.list + ("_as_given" if a.as_given else "")
    outp = Path(a.out or f"results/earnings21_{stem}_seed{a.seed}.json")
    out = open_run(outp)
    out.update(
        device=tr.device_name, dtype="float32", batch_size=a.batch_size, seed=a.seed,
        clips_per_call=CLIPS_PER_CALL, calls=len(picked), list=stem,
        audio_s=round(sum(c["end"] - c["start"] for v in picked.values() for c in v), 1),
    )  # fmt: skip

    # per call: audio slices, glossary, normalised list words
    calls = {}
    t0 = time.perf_counter()
    shared = None
    if not conec:
        entries, scored = rev_list(norm, top5k, a.as_given)
        shared = (Glossary(entries, enc), scored)
        out.update(list_entries=len(entries), list_scored_words=len(scored))
    for cid, clips in picked.items():
        full = load_audio(man["calls"][cid]["mp3"])
        # copies, not views: a view keeps the whole call (about an hour of audio) in memory
        pieces = [full[int(c["start"] * 16000) : int(c["end"] * 16000)].copy() for c in clips]
        lst = man["calls"][cid]["list"]
        calls[cid] = {
            "audio": pieces, "gloss": shared[0] if shared else Glossary(lst, enc),
            "bias": shared[1] if shared else {x for w in lst for x in norm(w).split()},
            "refs": [norm(c["text"]) for c in clips], "ids": [c["id"] for c in clips],
        }  # fmt: skip
    out["prep_s"] = round(time.perf_counter() - t0, 1)
    out["clips"] = [clip(r, c["bias"], id=i) for c in calls.values() for i, r in zip(c["ids"], c["refs"])]

    for name in names:
        if name in out["configs"]:
            continue
        cfg = config(name)
        # ConEC's lists have no licence, so the shortlists (list entries) are not saved for them
        sc, wall = Scorer(cfg, norm, keep_spots=not conec), 0.0
        tr.timing = dict.fromkeys(tr.timing, 0.0)
        for c in calls.values():
            audio, chunks = join(c["audio"])
            t1 = time.perf_counter()
            items = tr.transcribe_biased(
                audio, chunks, None if cfg.mode == "none" else c["gloss"], cfg, language="English"
            )
            wall += time.perf_counter() - t1
            for r, it in zip(c["refs"], items):
                rare = {w for w in r.split() if w.isalpha() and w not in top5k}
                sc.add(r, norm(it.transcript.text), c["bias"], it.spots, rare)
        out["configs"][name] = res = sc.result(wall, out["audio_s"], tr.timing)
        print(f"{name}: {line(res)}", flush=True)
        save(outp, out)


if __name__ == "__main__":
    main()
