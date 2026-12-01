"""Earnings-21 clips with ConEC's real per-call biasing lists.

Sources (downloaded once, not redistributed):
- Earnings-21 audio: revdotcom/speech-datasets `earnings21/media/*.mp3` (sparse clone) in `rev_speech` in the data folder.
  The transcripts there are CC BY-SA 4.0.
- ConEC (Huang et al., LREC-COLING 2024): github.com/huangruizhe/ConEC in `conec` in the data folder. Per call:
  `contexts/{id}.txt` (word bag from the call's slides and press release, one "word count" per line) and
  `contexts/participant_names/{id}.names.txt` ("First Last - Role or firm"), plus word-timed reference
  transcripts in `transcripts/timestamps/{id}.nlp`. The repo has no licence file.

Clips: each call's transcript is cut only in a pause: between two timed words (about two thirds of the words
have timestamps) at least MIN_GAP apart. A cut is made there at a speaker change, at a sentence end once the clip
is MIN_S long, or when the clip would pass MAX_S otherwise. The clip edges sit inside the pause, up to PAD from
the words. Cutting between words with no pause loses or adds boundary words (CPU check on 16 clips: WER 12.7 with
tight word-edge cuts, mostly deletions; padding those cuts added insertions instead).

List per call (fixed, not built from what is said, so it holds words never spoken and misses some that are):
the ConEC context words outside wordfreq's English top 5k (alphabetic, len > 2), plus every word of the
participant names and firms that is outside the top 5k. "Rare words" of a clip are its
reference words outside the top 5k.

Writes `conec_e21/manifest.json` in the data folder and prints coverage stats.
Run: python scripts/build_conec.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from common import DATA as ROOT

CONEC = ROOT / "conec" / "earnings21"
REV = ROOT / "rev_speech" / "earnings21"
OUT = ROOT / "conec_e21"
MIN_S, MAX_S = 5.0, 20.0
MIN_GAP, PAD = 0.3, 0.2
_WORD = re.compile(r"[a-z][a-z'\-]*")


def read_nlp(path: Path) -> list[dict]:
    rows = [line.rstrip("\n").split("|") for line in path.read_text(encoding="utf-8").splitlines()][1:]
    out = []
    for r in rows:
        ts = float(r[2]) if r[2].strip() else None
        end = float(r[3]) if r[3].strip() else None
        out.append({"tok": r[0], "spk": r[1], "ts": ts, "end": end, "punct": r[4]})
    return out


def segment(rows: list[dict]) -> list[dict]:
    """Clips {start, end, text, speaker} cut only between two timed words."""
    clips, cur = [], []
    pre = PAD  # padding before the current clip's first word

    def close(post):
        if cur and cur[0]["ts"] is not None and cur[-1]["end"] is not None:
            text = " ".join(r["tok"] + r["punct"] for r in cur)
            start = max(cur[0]["ts"] - pre, 0.0)
            clips.append({"start": round(start, 3), "end": round(cur[-1]["end"] + post, 3), "text": text,
                          "speaker": cur[0]["spk"]})  # fmt: skip

    for i, r in enumerate(rows):
        if cur:
            prev = cur[-1]
            gap = r["ts"] - prev["end"] if prev["end"] is not None and r["ts"] is not None else None
            if gap is not None and gap >= MIN_GAP and cur[0]["ts"] is not None:
                dur = prev["end"] - cur[0]["ts"]
                nxt_known = next((x["end"] for x in rows[i:] if x["end"] is not None), None)
                too_long = nxt_known is not None and nxt_known - cur[0]["ts"] > MAX_S
                if r["spk"] != prev["spk"] or (dur >= MIN_S and prev["punct"] in ".?!") or too_long:
                    pad = min(PAD, gap / 2)
                    close(pad)
                    cur, pre = [], pad
            elif cur[0]["ts"] is None:  # a clip must start on a timed word
                cur, pre = [], PAD
        cur.append(r)
    close(PAD)
    return [c for c in clips if 1.0 <= c["end"] - c["start"] <= 30.0]


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def main() -> None:
    from wordfreq import top_n_list

    top5k = set(top_n_list("en", 5000))
    rare = lambda w: len(w) > 2 and w.isalpha() and w not in top5k
    calls = sorted(p.stem for p in (CONEC / "transcripts" / "timestamps").glob("*.nlp"))
    man = {
        "sources": {"conec_dir": str(CONEC), "rev_dir": str(REV)},
        "min_s": MIN_S,
        "max_s": MAX_S,
        "calls": {},
    }
    tot = {"clips": 0, "audio_s": 0.0, "rare": 0, "rare_in_list": 0, "list": 0, "list_spoken": 0}
    for cid in calls:
        mp3 = REV / "media" / f"{cid}.mp3"
        ctx = CONEC / "contexts" / f"{cid}.txt"
        names = CONEC / "contexts" / "participant_names" / f"{cid}.names.txt"
        if not (mp3.exists() and ctx.exists()):
            print(f"skip {cid}: mp3 {mp3.exists()} context {ctx.exists()}", file=sys.stderr)
            continue
        ctx_words = [
            ln.split()[0].lower() for ln in ctx.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        name_words = words(names.read_text(encoding="utf-8")) if names.exists() else []
        lst = list(dict.fromkeys(w for w in ctx_words + name_words if rare(w)))
        clips = segment(read_nlp(CONEC / "transcripts" / "timestamps" / f"{cid}.nlp"))
        lset = set(lst)
        spoken = set()
        for c in clips:
            c["rare"] = list(dict.fromkeys(w for w in words(c["text"]) if rare(w)))
            spoken |= set(c["rare"]) & lset
            tot["rare"] += len(c["rare"])
            tot["rare_in_list"] += sum(w in lset for w in c["rare"])
        tot["clips"] += len(clips)
        tot["audio_s"] += sum(c["end"] - c["start"] for c in clips)
        tot["list"] += len(lst)
        tot["list_spoken"] += len(spoken)
        man["calls"][cid] = {"mp3": str(mp3), "list": lst, "list_from_names": sum(w in set(name_words) for w in lst),
                             "list_spoken": sorted(spoken), "clips": clips}  # fmt: skip
        print(f"{cid}: {len(clips)} clips, list {len(lst)}, spoken {len(spoken)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    n = len(man["calls"])
    print(f"\n{n} calls, {tot['clips']} clips, {tot['audio_s'] / 3600:.1f} h")
    print(
        f"list: {tot['list'] / n:.0f} words per call on average, {tot['list_spoken'] / tot['list']:.1%} of them spoken"
    )
    print(
        f"rare words in clips: {tot['rare']}, {tot['rare_in_list'] / tot['rare']:.1%} of them in the call's list"
    )


if __name__ == "__main__":
    main()
