"""List building for scripts/eval_constructed.py: nested shared lists, and the 10k list unchanged by the other sizes."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from eval_constructed import build_lists, configs, shared_name

RANKED = [f"w{i:06d}x" for i in range(200_000)]  # fake frequency list: all alphabetic-ish, len > 3
RANKED = ["".join(chr(97 + int(c)) for c in w[1:7]) + "word" for w in RANKED]
GOLDS = [["Alpha", "beta"], [], ["gamma"], ["alpha", "delta"]]


def original_lists(golds, ranked, seed):
    """The first version of the list code, before list sizes were added."""
    all_gold = list(dict.fromkeys(g.lower() for gs in golds for g in gs))
    gold_set = set(all_gold)
    pool = [w for w in ranked[5000:] if w.isalpha() and len(w) > 3 and w not in gold_set]
    rng = np.random.default_rng(seed)
    per_utt = []
    for gs in golds:
        own = {g.lower() for g in gs}
        cand = [w for w in all_gold if w not in own] + list(rng.choice(pool, size=100, replace=False))
        per_utt.append(gs + list(rng.choice(cand, size=max(100 - len(gs), 0), replace=False)))
    shared = all_gold + list(rng.choice(pool, size=10_000 - len(all_gold), replace=False))
    return per_utt, shared


def test_shared10k_and_per_utt_match_original():
    for seed in (0, 1):
        old_utt, old_shared = original_lists(GOLDS, RANKED, seed)
        per_utt, shared = build_lists(GOLDS, RANKED, seed, (1000, 5000, 10_000))
        assert per_utt == old_utt
        assert shared["shared10k"] == old_shared


def test_smaller_lists_are_nested_and_hold_all_gold():
    _, shared = build_lists(GOLDS, RANKED, 0, (1000, 5000, 10_000))
    assert [len(shared[k]) for k in ("shared1k", "shared5k", "shared10k")] == [1000, 5000, 10_000]
    assert shared["shared1k"] == shared["shared5k"][:1000] == shared["shared10k"][:1000]
    assert {"alpha", "beta", "gamma", "delta"} <= set(shared["shared1k"])


def test_size_limits_and_names():
    with pytest.raises(ValueError):
        build_lists(GOLDS, RANKED, 0, (3,))
    assert (
        shared_name(1000) == "shared1k"
        and shared_name(10_000) == "shared10k"
        and shared_name(500) == "shared500"
    )


def test_lists_above_10k_contain_10k_unchanged():
    _, shared = build_lists(GOLDS, RANKED, 0, (10_000, 50_000))
    _, ref = build_lists(GOLDS, RANKED, 0, (10_000,))
    assert shared["shared10k"] == ref["shared10k"]
    big = shared["shared50k"]
    assert len(big) == len(set(big)) == 50_000 and big[:10_000] == ref["shared10k"]


def test_configs_put_the_prompt_on_the_short_lists_only():
    cfgs = {n: c for n, _, c in configs(["prompt", "static_a2", "ctc_flat_a2"])}
    assert list(cfgs) == [
        "none", "utt100/prompt", "utt100/static_a2", "utt100/ctc_flat_a2", "shared10k/static_a2",
        "shared10k/ctc_flat_a2",
    ]  # fmt: skip
    c = cfgs["shared10k/ctc_flat_a2"]
    assert c.mode == "ctc" and c.alpha == 2.0 and c.tau == float("inf")
    assert (c.repeat_decay, c.eos_guard, c.abandon_decay) == (0.0, True, 0.5)
    assert cfgs["utt100/static_a2"].mode == "static" and cfgs["utt100/prompt"].prompt_max == 100
