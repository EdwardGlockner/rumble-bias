"""PriMock57 (mock primary-care consultations, British English) with a list from the clinicians' notes.

Data: github.com/babylonhealth/primock57 (CC BY 4.0; Papadopoulos Korfiatis et al., ACL 2022), a local clone in
PRIMOCK. 57 consultations, doctor and patient on separate channels (114 wav files, 16 kHz), hand-timed
utterances in TextGrid files, and the note the clinician wrote for each consultation.

Clips: one per transcribed utterance, cut at the transcriber's times. Left out: utterances with an
unintelligible stretch (`<UNIN/>`, `<INAUDIBLE_SPEECH/>`: the reference is incomplete there) and those under
1 s or over 30 s. `<UNSURE>` text is kept. That gives 4,239 clips, 5.3 h.

List: one global list for all clips, built from the 57 consultation notes, not from the transcripts: every word
of a note that is alphabetic, over two letters and outside wordfreq's English top 5k (the rule of
build_conec.py), in the casing of its first mention. 684 words. Like ConEC's lists it is not built from
the reference: the notes are shorthand ("abx", "hx", "adls") with typing errors, so half the list is never said, and
it covers 62% of the rare words spoken. The rule was set before any clip was decoded.

Metrics as in eval_eka.py (Whisper English normaliser): WER, U-WER, B-WER, recall of the spoken list words,
false triggers per 100 clips, recall of all rare words, gate shortlist recall. Every clip is saved with its
recording, for bootstrap intervals over clips and over consultations.

Configs (forced English, greedy): none, static α2, flat gate α2, two-pass α2. No α or cut was chosen on this
set.

GPU job: python scripts/eval_primock.py
Output:  results/primock57.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from common import DATA, Scorer, clip, config, join, line, load_model, normalizer, open_run, save

PRIMOCK = DATA / "primock57"
CONFIGS = "none,static_a2,ctc_flat_a2,two_pass_a2"
GROUP = 16  # clips decoded and transcribed together
MIN_S, MAX_S = 1.0, 30.0
_INTERVAL = re.compile(r'xmin = ([\d.]+)\s+xmax = ([\d.]+)\s+text = "((?:[^"]|"")*)"')
_TAG = re.compile(r"<[^>]+>")
_SPLIT = re.compile(r"[\s/,;:()\[\]\-+.?!\"']+")


def load_clips(root: Path = PRIMOCK) -> list[dict]:
    """Clips {id, rec, start, end, text}: the transcribed utterances that are fully intelligible and 1-30 s."""
    clips = []
    for f in sorted((root / "transcripts").glob("*.TextGrid")):
        raw = f.read_bytes()
        txt = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8")
        n = 0
        for start, end, text in _INTERVAL.findall(txt):
            text = text.replace('""', '"').strip()
            if not text:
                continue
            n += 1
            start, end = float(start), float(end)
            if "<UNIN/>" in text or "<INAUDIBLE_SPEECH/>" in text or not MIN_S <= end - start <= MAX_S:
                continue
            text = " ".join(_TAG.sub(" ", text).split())
            clips.append({"id": f"{f.stem}/{n - 1}", "rec": f.stem, "start": start, "end": end, "text": text})
    return clips


def notes_list(root: Path, norm, common: set[str]) -> tuple[list[str], set[str]]:
    """(entries, scored words): the words of the consultation notes that are alphabetic, over two letters and not
    in `common`. Entries keep the casing of their first mention; the scored words are their normalised forms."""
    entries, scored = [], set()
    for p in sorted((root / "notes").glob("*.json")):
        for raw in _SPLIT.split(json.loads(p.read_text(encoding="utf-8"))["note"]):
            w = norm(raw)
            if raw.isalpha() and w.isalpha() and len(w) > 2 and w not in common and w not in scored:
                scored.add(w)
                entries.append(raw)
    return entries, scored


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--limit", type=int, default=0, help="first N clips of the first two recordings (smoke test)"
    )
    ap.add_argument("--only", default=CONFIGS, help="comma-separated config names")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--out", default="results/primock57.json")
    a = ap.parse_args()

    import soundfile as sf
    from wordfreq import top_n_list

    from rumble_bias.decoder import Glossary

    norm = normalizer("en")
    top5k = set(top_n_list("en", 5000))
    t0 = time.perf_counter()
    clips = load_clips()
    entries, scored = notes_list(PRIMOCK, norm, top5k)
    if a.limit:
        recs = sorted({c["rec"] for c in clips})[:2]
        clips = [c for r in recs for c in [x for x in clips if x["rec"] == r][: a.limit]]
    by_rec: dict[str, list[dict]] = {}
    for c in clips:
        c["ref"] = norm(c["text"])
        by_rec.setdefault(c["rec"], []).append(c)

    tr, enc = load_model(a.batch_size)
    gloss = Glossary(entries, enc)
    outp = Path(a.out)
    out = open_run(outp)
    out.update(
        device=tr.device_name, dtype="float32", batch_size=a.batch_size, list="primock_notes",
        recordings=len(by_rec), audio_s=round(sum(c["end"] - c["start"] for c in clips), 1),
        list_entries=len(entries), list_scored_words=len(scored), prep_s=round(time.perf_counter() - t0, 1),
        clips=[clip(c["ref"], scored, id=c["id"], rec=c["rec"]) for rc in by_rec.values() for c in rc],
    )  # fmt: skip
    print(f"{len(clips)} clips in {len(by_rec)} recordings, {out['audio_s'] / 3600:.2f} h, list {len(entries)} "
          f"entries, {len(scored)} scored words", flush=True)  # fmt: skip

    for name in a.only.split(","):
        if name in out["configs"]:
            continue
        cfg = config(name)
        sc, wall = Scorer(cfg, norm), 0.0
        tr.timing = dict.fromkeys(tr.timing, 0.0)
        for rec, rc in by_rec.items():
            full, sr = sf.read(PRIMOCK / "audio" / f"{rec}.wav", dtype="float32")
            assert sr == 16000, f"{rec}: sample rate {sr}"
            if full.ndim > 1:
                full = full.mean(axis=1)
            for g in range(0, len(rc), GROUP):
                part = rc[g : g + GROUP]
                audio, chunks = join([full[int(c["start"] * sr) : int(c["end"] * sr)] for c in part])
                t1 = time.perf_counter()
                items = tr.transcribe_biased(
                    audio, chunks, None if cfg.mode == "none" else gloss, cfg, language="English"
                )
                wall += time.perf_counter() - t1
                for c, it in zip(part, items):
                    rare = {w for w in c["ref"].split() if w.isalpha() and w not in top5k}
                    sc.add(c["ref"], norm(it.transcript.text), scored, it.spots, rare)
        out["configs"][name] = res = sc.result(wall, out["audio_s"], tr.timing)
        print(f"{name}: {line(res)}", flush=True)
        save(outp, out)


if __name__ == "__main__":
    main()
