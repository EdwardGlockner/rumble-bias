"""The Eka medical set with a list of drug words: the Earnings-21 configs outside earnings calls.

Data: ekacare/eka-medical-asr-evaluation-dataset, English config (MIT), a local copy in EKA. 3,619 clips, 8.4 h,
Indian English, three styles (`recording_context`): narration_sentence (1,303 clips, 5.5 h: narrated medical
sentences), narration_entity (2,206 clips: one spoken term each), conversation (110 clips). One style per run.

List: one global list for all clips, built from the drug mentions of the whole English config
(`medical_entities`, type "drugs"), all three styles, so it also holds words the run's clips never say. The
mentions themselves are a poor list: spans of up to 15 words with doses and conditions in them ("tablet for
urinary tract infection"), and under the top-5k rule of eval_earnings21.py the commonest list words would be
"tablet", "medicines" and "diabetes". So an entry is one word of a drug mention that is alphabetic, over two
letters and outside the 50,000 most frequent English words (wordfreq), in the casing of its first mention. That
leaves drug names and drug classes, with some clinical words. The rule was set before any clip was decoded. The
list comes from annotations of the references, so it is a favourable list, like Rev's.

Metrics as in eval_earnings21.py (Whisper English normaliser): WER, U-WER, B-WER, recall of the spoken list
words, false triggers per 100 clips, recall of all rare words, gate shortlist recall. Clip ids are the dataset's
audio checksums; speakers are saved as numbers only (the dataset's speaker ids are partly e-mail addresses).

Configs (forced English, greedy): none, static α2, flat gate α2, two-pass α2. No α or cut was chosen on this
set.

GPU job: python scripts/eval_eka.py [--style narration_sentence]
Output:  results/eka_{style}.json
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from common import DATA, Scorer, clip, config, join, line, load_model, normalizer, open_run, save

EKA = DATA / "eka/en"
STYLES = ("narration_sentence", "narration_entity", "conversation")
CONFIGS = "none,static_a2,ctc_flat_a2,two_pass_a2"
GROUP = 16  # clips decoded and transcribed together
COMMON = 50_000  # list words lie outside this many most frequent English words


def load_rows(root: Path = EKA, audio: bool = False) -> list[dict]:
    import pyarrow.parquet as pq

    cols = ["md5_audio", "duration", "text", "speaker", "recording_context", "medical_entities"]
    rows = []
    for f in sorted(root.glob("test-*.parquet")):
        for r in pq.read_table(f, columns=cols + (["audio"] if audio else [])).to_pylist():
            r["entities"] = [(t, typ) for t, typ, _ in json.loads(r.pop("medical_entities") or "[]")]
            rows.append(r)
    return rows


def drug_list(rows: list[dict], norm, common: set[str]) -> tuple[list[str], set[str]]:
    """(entries, scored words): the words of the drug mentions that are alphabetic, over two letters and not in
    `common`. Entries keep the casing of their first mention; the scored words are their normalised forms."""
    entries, scored = [], set()
    for r in rows:
        for text, typ in r["entities"]:
            if typ != "drugs":
                continue
            for raw in text.split():
                raw = raw.strip(".,;:()[]\"'")
                w = norm(raw)
                if w.isalpha() and len(w) > 2 and w not in common and w not in scored and raw.isalpha():
                    scored.add(w)
                    entries.append(raw)
    return entries, scored


def decode(blob: bytes) -> np.ndarray:
    import soundfile as sf

    x, sr = sf.read(io.BytesIO(blob), dtype="float32")
    assert sr == 16000, f"sample rate {sr}"
    return x.mean(axis=1) if x.ndim > 1 else x


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--style", default="narration_sentence", choices=STYLES)
    ap.add_argument("--limit", type=int, default=0, help="first N clips of the style only (smoke test)")
    ap.add_argument("--only", default=CONFIGS, help="comma-separated config names")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    from wordfreq import top_n_list

    from rumble_bias.decoder import Glossary

    norm = normalizer("en")
    top5k = set(top_n_list("en", 5000))
    t0 = time.perf_counter()
    rows = load_rows(audio=True)
    entries, scored = drug_list(rows, norm, set(top_n_list("en", COMMON)))
    speakers = {s: i for i, s in enumerate(sorted({r["speaker"] or "" for r in rows}))}
    clips = [r for r in rows if r["recording_context"] == a.style]
    for r in rows:
        if r["recording_context"] != a.style:
            r["audio"] = None  # free the other styles' audio
    if a.limit:
        clips = clips[: a.limit]

    tr, enc = load_model(a.batch_size)
    gloss = Glossary(entries, enc)
    outp = Path(a.out or f"results/eka_{a.style}.json")
    out = open_run(outp)
    refs = [norm(r["text"]) for r in clips]
    out.update(
        device=tr.device_name, dtype="float32", batch_size=a.batch_size, style=a.style, list="eka_drugs",
        audio_s=round(sum(r["duration"] for r in clips), 1), list_entries=len(entries),
        list_scored_words=len(scored), prep_s=round(time.perf_counter() - t0, 1),
        clips=[clip(ref, scored, id=r["md5_audio"], spk=speakers[r["speaker"] or ""]) for r, ref in zip(clips, refs)],
    )  # fmt: skip
    print(f"{a.style}: {len(clips)} clips, {out['audio_s'] / 3600:.2f} h, list {len(entries)} entries, "
          f"{len(scored)} scored words", flush=True)  # fmt: skip

    for name in a.only.split(","):
        if name in out["configs"]:
            continue
        cfg = config(name)
        sc, wall = Scorer(cfg, norm), 0.0
        tr.timing = dict.fromkeys(tr.timing, 0.0)
        for g in range(0, len(clips), GROUP):
            audio, chunks = join([decode(r["audio"]) for r in clips[g : g + GROUP]])
            t1 = time.perf_counter()
            items = tr.transcribe_biased(
                audio, chunks, None if cfg.mode == "none" else gloss, cfg, language="English"
            )
            wall += time.perf_counter() - t1
            for ref, it in zip(refs[g : g + GROUP], items):
                rare = {w for w in ref.split() if w.isalpha() and w not in top5k}
                sc.add(ref, norm(it.transcript.text), scored, it.spots, rare)
        out["configs"][name] = res = sc.result(wall, out["audio_s"], tr.timing)
        print(f"{name}: {line(res)}", flush=True)
        save(outp, out)


if __name__ == "__main__":
    main()
