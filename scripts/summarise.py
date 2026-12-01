"""Tables from the saved runs in results/. Needs nothing but the repo.

    python scripts/summarise.py constructed | wrong_domain | earnings21 | iate | eka | primock57

The runs store per-clip counts (see scripts/common.py), so no word list is needed. Changes against no biasing
come with a paired bootstrap 95% interval over clips (2,000 resamples). "decode s" is the wall time of the whole run;
the GPUs were shared with other jobs, so it is rough.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

RESULTS = Path("results")


def read(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def per_clip(run: dict, name: str) -> np.ndarray:
    """One row per clip: word errors, reference words, list words written, list words spoken."""
    rows = [
        (u["err"], c["ref_words"], u.get("hit", 0), c.get("list_words", 0))
        for c, u in zip(run["clips"], run["configs"][name]["utts"])
    ]
    return np.array(rows, dtype=np.float64)


def rates(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return 100 * t[..., 0] / t[..., 1], 100 * t[..., 2] / np.maximum(t[..., 3], 1)


def delta(a: np.ndarray, b: np.ndarray, groups: np.ndarray | None = None, n: int = 2000) -> tuple[str, str]:
    """Change in WER and list recall from a to b. Clips are resampled, or whole groups when given."""
    if groups is not None:
        ids = np.unique(groups)
        ra = np.stack([a[groups == g].sum(0) for g in ids])
        rb = np.stack([b[groups == g].sum(0) for g in ids])
    else:
        ra, rb = a, b
    idx = np.random.default_rng(0).integers(0, len(ra), size=(n, len(ra)))
    (wa, la), (wb, lb) = rates(ra[idx].sum(1)), rates(rb[idx].sum(1))
    w, r = np.percentile(wb - wa, [2.5, 97.5]), np.percentile(lb - la, [2.5, 97.5])
    (w0, l0), (w1, l1) = rates(a.sum(0)), rates(b.sum(0))
    return f"{w1 - w0:+.2f} [{w[0]:+.2f}, {w[1]:+.2f}]", f"{l1 - l0:+.1f} [{r[0]:+.1f}, {r[1]:+.1f}]"


def table(run: dict, groups: np.ndarray | None = None, by: str = "") -> None:
    cfgs = run["configs"]
    base = per_clip(run, "none")
    head = (
        "| method | WER | list recall | false triggers / 100 clips | shortlist recall | ΔWER | Δlist recall |"
    )
    if groups is not None:
        head += f" ΔWER, by {by} | Δlist recall, by {by} |"
    head += " decode s |"
    print("\n" + head + "\n|" + "---|" * (head.count("|") - 1))
    for name, c in cfgs.items():
        lw, sl = c["list_words"], c["shortlist_list_recall"]
        b = per_clip(run, name)
        assert round(100 * b[:, 0].sum() / b[:, 1].sum(), 2) == lw["wer"], name
        row = (
            f"| {name.replace('_a', ' α')} | {lw['wer']:.2f} | {lw['biased_recall']:.1f}"
            f" | {lw['false_triggers_per_100_utts']:.1f} | {'–' if sl is None else f'{sl:.2f}'}"
        )
        if name == "none":
            print(row + " | – | – |" + (" – | – |" if groups is not None else "") + f" {c['wall_s']:.0f} |")
            continue
        row += " | " + " | ".join(delta(base, b)) + " |"
        if groups is not None:
            row += " " + " | ".join(x.split(" ", 1)[1] for x in delta(base, b, groups)) + " |"
        print(row + f" {c['wall_s']:.0f} |")


def size(run: dict) -> str:
    said = sum(c.get("list_words", 0) for c in run["clips"])
    return f"{len(run['clips'])} clips, {run['audio_s'] / 3600:.2f} h, {said} list words spoken"


def load_constructed() -> dict:
    """(set, list, method, alpha) -> one dict of metrics per seed."""
    rows = {}
    for s in (0, 1):
        for ds, d in read(f"constructed_seed{s}")["sets"].items():
            for name, c in d["configs"].items():
                m = re.match(r"(?:(utt100|shared10k)/)?(none|prompt|static|ctc)(?:_a([\d.]+))?$", name)
                f = c["list_words"]
                rows.setdefault((ds, m.group(1) or "none", m.group(2), float(m.group(3) or 0)), []).append(
                    {"wer": f["wer"], "recall": c["gold_rare_words"]["biased_recall"],
                     "ft": f["false_triggers_per_100_utts"]}
                )  # fmt: skip
    return rows


def constructed() -> None:
    rows = load_constructed()
    print(
        "| set | list | method | WER s0 / s1 | rare-word recall s0 / s1 | false triggers / 100 clips s0 / s1 |"
    )
    print("|---|---|---|---|---|---|")
    for ds in ("earnings22", "fleurs_nl"):
        for lst in ("none", "utt100", "shared10k"):
            for (d, li, method, alpha), v in rows.items():
                if (d, li) != (ds, lst):
                    continue
                name = method + (f" α{alpha:g}" if alpha else "")
                cols = [
                    " / ".join(f"{x[k]:.{p}f}" for x in v) for k, p in (("wer", 2), ("recall", 1), ("ft", 1))
                ]
                print(f"| {ds} | {'–' if lst == 'none' else lst} | {name} | " + " | ".join(cols) + " |")


def wrong_domain() -> None:
    runs = [read(f"wrong_domain_seed{s}") for s in (0, 1)]
    for name, st in runs[0]["sets"].items():
        sts = [r["sets"][name] for r in runs]
        print(f"\n{name} clips, {st['list_source']} 10k list, {len(st['clips'])} clips per seed\n")
        print(
            "| method | WER s0 / s1 | false triggers / 100 clips s0 / s1 | ΔWER, both seeds |\n|---|---|---|---|"
        )
        base = np.concatenate([per_clip(x, "none") for x in sts])
        for cfg in st["configs"]:
            lw = [x["configs"][cfg]["list_words"] for x in sts]
            b = np.concatenate([per_clip(x, cfg) for x in sts])
            d = "–" if cfg == "none" else delta(base, b)[0]
            print(
                f"| {cfg.replace('_a', ' α')} | {lw[0]['wer']:.2f} / {lw[1]['wer']:.2f} | "
                f"{lw[0]['false_triggers_per_100_utts']:.2f} / {lw[1]['false_triggers_per_100_utts']:.2f} | {d} |"
            )


def earnings21() -> None:
    for title, name in (
        ("ConEC per-call lists", "earnings21_conec_seed0"),
        ("Rev list, entries as given (all capitals)", "earnings21_rev_oracle_as_given_seed0"),
        ("Rev list, Title Case forms added", "earnings21_rev_oracle_seed0"),
    ):
        run = read(name)
        print(f"\n{title}: {size(run)}")
        table(run)


def iate() -> None:
    for lst in ("iate_ep", "iate_full"):
        run = read(lst)
        print(f"\n{lst}: {size(run)}, {run['list_size']} list words")
        table(run)


def eka() -> None:
    run = read("eka_narration_sentence")
    spk = np.array([c["spk"] for c in run["clips"]])
    print(f"{size(run)}; {len(np.unique(spk))} speakers, {run['list_entries']} list entries")
    table(run, spk, "speaker")


def primock57() -> None:
    run = read("primock57")
    names = [c["rec"].rsplit("_", 1)[0] for c in run["clips"]]
    con = np.array([sorted(set(names)).index(x) for x in names])
    print(f"{size(run)}; {len(set(names))} consultations, {run['list_entries']} list entries")
    table(run, con, "consultation")


def main() -> None:
    sets = {f.__name__: f for f in (constructed, wrong_domain, earnings21, iate, eka, primock57)}
    ap = argparse.ArgumentParser()
    ap.add_argument("set", choices=sets)
    sets[ap.parse_args().set]()


if __name__ == "__main__":
    main()
