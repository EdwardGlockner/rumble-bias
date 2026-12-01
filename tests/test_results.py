"""The result-file format: what the eval scripts write, and that the committed files agree with themselves."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from common import Scorer, clip, config, save
from summarise import per_clip

FILES = sorted((ROOT / "results").glob("*.json"))


def test_scorer_rows_round_trip_through_a_file(tmp_path):
    words = {"pfizer", "moderna"}
    refs = ["we bought pfizer", "moderna fell"]
    hyps = ["we bought fizer", "moderna fell today"]
    sc = Scorer(config("ctc_flat_a2"), str.lower)
    sc.add(refs[0], hyps[0], words, [("Moderna", -1.0)])
    sc.add(refs[1], hyps[1], words, [("Moderna", -0.5), ("Pfizer", -3.0)])
    run = {"clips": [clip(r, words, id=i) for i, r in enumerate(refs)], "configs": {}}
    run["configs"]["ctc_flat_a2"] = res = sc.result(2.0, 10.0, {"generate_s": 1.0})
    assert res["list_words"]["wer"] == 40.0 and res["list_words"]["biased_recall"] == 50.0
    assert (
        res["shortlist_list_recall"] == 0.5 and res["shortlist_mean"] == 1.5
    )  # moderna was offered, pfizer not
    assert res["rtf"] == 0.2 and res["ms_per_clip"] == {"generate": 500.0}

    save(tmp_path / "run.json", run)
    text = (tmp_path / "run.json").read_text(encoding="utf-8")
    back = json.loads(text)
    assert back["clips"][0] == {"id": 0, "ref": "we bought pfizer", "ref_words": 3, "list_words": 1}
    assert back["configs"]["ctc_flat_a2"]["utts"][0] == {
        "hyp": "we bought fizer", "err": 1, "hit": 0, "spots": [["Moderna", -1.0]]
    }  # fmt: skip
    assert sum(ln.lstrip().startswith('{"') for ln in text.splitlines()) == 4  # one line per clip row
    assert per_clip(back, "ctc_flat_a2").tolist() == [[1, 3, 0, 1], [1, 2, 1, 1]]


def test_spots_can_be_left_out():
    sc = Scorer(config("ctc_a4"), str.lower, keep_spots=False)
    sc.add("moderna fell", "moderna fell", {"moderna"}, [("Moderna", 0.0)])
    assert sc.utts == [{"hyp": "moderna fell", "err": 0, "hit": 1}]
    assert sc.result(1.0, 1.0, {})["shortlist_list_recall"] == 1.0


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_saved_counts_add_up_to_the_saved_totals(path):
    run = json.loads(path.read_text(encoding="utf-8"))
    for st in run["sets"].values() if "sets" in run else [run]:
        for name, c in st["configs"].items():
            assert len(c["utts"]) == len(st["clips"]), name
            lw, t = c["list_words"], per_clip(st, name).sum(0)
            assert lw["ref_words"] == t[1] and lw["wer"] == round(100 * t[0] / t[1], 2), name
            if "list_words" in st["clips"][0]:
                assert lw["biased_ref_words"] == t[3] and lw["biased_recall"] == round(
                    100 * t[2] / t[3], 2
                ), name


def test_no_conec_list_entries_are_saved():
    run = json.loads((ROOT / "results" / "earnings21_conec_seed0.json").read_text(encoding="utf-8"))
    assert not any("spots" in u for c in run["configs"].values() for u in c["utts"])
