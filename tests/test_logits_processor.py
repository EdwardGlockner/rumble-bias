import numpy as np
import torch

from rumble_bias.logits_processor import ASR_TEXT_ID, RowBias, TrieBiasProcessor
from rumble_bias.trie import ROOT, TokenTrie

V = 100_000
WS = np.zeros(V, dtype=bool)
WS[[10, 20, 30]] = True  # word-start ("Ġ...") tokens; 11, 12, 21 are word-internal


def toy_trie() -> TokenTrie:
    t = TokenTrie()
    t.insert([10, 11, 12], 0)  # " ab c" e.g. ĠPar ken s
    t.insert([20, 21], 1)
    t.insert([11, 12], 2)  # a bare form: only allowed at the start of the text
    t.freeze()
    return t


def step(proc, ids):
    scores = torch.zeros(len(ids), V)
    return proc(torch.tensor(ids), scores)


def test_static_bias_follows_trie():
    proc = TrieBiasProcessor([RowBias.static(toy_trie(), 2.0)], WS)
    prompt = [1, 2, ASR_TEXT_ID]
    s = step(proc, [prompt])[0]
    # start of text: all root children (spaced and bare)
    assert s[10] == 2 and s[20] == 2 and s[11] == 2 and s[12] == 0
    s = step(proc, [prompt + [10]])[0]
    assert s[11] == 2  # continue the entry
    assert s[10] == 2 and s[20] == 2  # a new word may start an entry
    assert s[21] == 0
    s = step(proc, [prompt + [10, 11]])[0]
    assert s[12] == 2 and s[11] == 0  # bare form not allowed mid-text
    s = step(proc, [prompt + [10, 11, 12]])[0]
    assert s[12] == 0 and s[10] == 2  # entry done: only new word starts


def test_no_bias_before_asr_text_and_mismatch_resets():
    proc = TrieBiasProcessor([RowBias.static(toy_trie(), 1.5)], WS)
    s = step(proc, [[1, 2]])[0]
    assert s.abs().sum() == 0  # unforced language: still in "language X"
    s = step(proc, [[1, 2, 7]])[0]
    assert s.abs().sum() == 0
    s = step(proc, [[1, 2, 7, ASR_TEXT_ID]])[0]
    assert s[11] == 1.5  # text start
    step(proc, [[1, 2, 7, ASR_TEXT_ID, 20]])
    s = step(proc, [[1, 2, 7, ASR_TEXT_ID, 20, 5]])[0]  # 5 breaks the match
    assert s[21] == 0 and s[10] == 1.5


def test_ctc_gated_rows_and_lazy_setup():
    t = toy_trie()
    calls = []

    def rows():
        calls.append(1)
        # entry 0 spotted at score 0, entry 1 at -2; entry 2 not shortlisted; second row unbiased
        return [RowBias.from_spots(t, [(0, 0.0), (1, -2.0)], alpha=4.0, tau=2.0), None]

    proc = TrieBiasProcessor(rows, WS)
    prompt = [1, ASR_TEXT_ID]
    s = step(proc, [prompt, prompt])
    assert calls == [1]
    assert abs(s[0, 10] - 4.0) < 1e-5 and abs(s[0, 20] - 4.0 * np.exp(-1)) < 1e-5
    assert s[0, 11] == 0  # entry 2 isn't in the shortlist
    assert s[1].abs().sum() == 0
    s = step(proc, [prompt + [10], prompt + [10]])
    assert calls == [1] and abs(s[0, 11] - 4.0) < 1e-5


def test_from_spots_node_bonus_is_max_below():
    t = TokenTrie()
    t.insert([10, 11], 0)
    t.insert([10, 12], 1)
    rb = RowBias.from_spots(t, [(0, -4.0), (1, 0.0)], alpha=1.0, tau=1.0)
    n10 = rb.trie.child(ROOT, 10)
    assert abs(rb.bonus[n10] - 1.0) < 1e-6  # shared prefix takes the better entry
    assert abs(rb.bonus[rb.trie.child(n10, 11)] - np.exp(-4.0)) < 1e-6


def test_repeat_decay_stops_reboosting_an_emitted_entry():
    t = TokenTrie()
    t.insert([10, 11], 0)
    t.insert([10, 12], 1)  # shares the first token with entry 0
    t.insert([20], 2)
    t.freeze()
    proc = TrieBiasProcessor([RowBias.static(t, 3.0)], WS, repeat_decay=0.0)
    prompt = [1, ASR_TEXT_ID]
    step(proc, [prompt])
    step(proc, [prompt + [10]])
    s = step(proc, [prompt + [10, 11]])[0]  # entry 0 done
    assert s[10] == 3  # entry 1 still lives under the shared first token
    s = step(proc, [prompt + [10, 11, 10]])[0]
    assert s[11] == 0 and s[12] == 3
    s = step(proc, [prompt + [10, 11, 10, 12]])[0]  # entry 1 done too
    assert s[10] == 0 and s[20] == 3


def test_repeat_decay_partial_and_gated_gains():
    t = toy_trie()
    rows = [RowBias.from_spots(t, [(0, 0.0), (1, -2.0)], alpha=4.0, tau=2.0)]
    proc = TrieBiasProcessor(rows, WS, repeat_decay=0.5)
    prompt = [1, ASR_TEXT_ID]
    step(proc, [prompt])
    step(proc, [prompt + [20]])
    s = step(proc, [prompt + [20, 21]])[0]  # entry 1 done: its gain halves, entry 0 untouched
    assert abs(s[20] - 2.0 * np.exp(-1)) < 1e-5 and abs(s[10] - 4.0) < 1e-5
    assert rows[0].bonus[rows[0].trie.child(ROOT, 20)] == np.float32(4.0 * np.exp(-1))  # row bias not mutated


def test_abandon_decay_penalises_the_dead_prefix_only():
    t = TokenTrie()
    t.insert([10, 11, 12], 0)  # e.g. " op" "ge" "wekt"
    t.insert([10, 13], 1)  # another entry under the same first piece
    t.insert([20], 2)
    t.freeze()
    proc = TrieBiasProcessor([RowBias.static(t, 8.0)], WS, abandon_decay=0.5)
    prompt = [1, ASR_TEXT_ID]
    step(proc, [prompt])
    s = step(proc, [prompt + [10]])[0]
    assert s[11] == 8 and s[13] == 8
    s = step(proc, [prompt + [10, 30]])[0]  # " op" then an unrelated word: the match died at node " op"
    assert s[10] == 4 and s[20] == 8
    s = step(proc, [prompt + [10, 30, 10]])[0]  # restart from the root: deeper nodes keep their bonus
    assert s[11] == 8 and s[13] == 8
    s = step(proc, [prompt + [10, 30, 10, 10]])[0]  # " op op": dies again, halves again
    assert s[10] == 2


def test_abandon_decay_ignores_completed_matches():
    t = TokenTrie()
    t.insert([20], 0)
    t.insert([10, 11], 1)
    t.freeze()
    proc = TrieBiasProcessor([RowBias.static(t, 3.0)], WS, abandon_decay=0.0)
    prompt = [1, ASR_TEXT_ID]
    step(proc, [prompt])
    step(proc, [prompt + [20]])
    s = step(proc, [prompt + [20, 30]])[0]  # entry 0 ended at a terminal node: not abandoned
    assert s[20] == 3 and s[10] == 3


def test_eos_guard_skips_rows_that_want_to_stop():
    proc = TrieBiasProcessor([RowBias.static(toy_trie(), 5.0)] * 2, WS, eos_guard=True)
    prompt = [1, ASR_TEXT_ID]
    scores = torch.zeros(2, V)
    scores[0, 99564] = 10.0  # row 0: <|im_end|> is the argmax
    s = proc(torch.tensor([prompt, prompt]), scores)
    assert s[0, 10] == 0 and s[1, 10] == 5


def test_abandon_penalty_survives_a_completion_recompute():
    t = TokenTrie()
    t.insert([10, 11, 12], 0)  # " op" "ge" "wekt"
    t.insert([10, 13], 1)  # " op" "x": completes, which recomputes the bonuses on its path
    t.freeze()
    proc = TrieBiasProcessor([RowBias.static(t, 8.0)], WS, repeat_decay=0.5, abandon_decay=0.5)
    prompt = [1, ASR_TEXT_ID]
    step(proc, [prompt])
    step(proc, [prompt + [10]])
    s = step(proc, [prompt + [10, 30]])[0]  # " op" abandoned: halved
    assert s[10] == 4
    step(proc, [prompt + [10, 30, 10]])
    s = step(proc, [prompt + [10, 30, 10, 13]])[0]  # entry 1 done: " op" = 0.5 (abandon) * max(8, 8 * 0.5)
    assert s[10] == 4


def test_decays_dont_leak_between_rows_sharing_a_bias():
    rb = RowBias.static(toy_trie(), 4.0)
    proc = TrieBiasProcessor([rb, rb], WS, repeat_decay=0.0, abandon_decay=0.0)
    p = [1, ASR_TEXT_ID]
    step(proc, [p, p])
    step(proc, [p + [20], p + [5]])
    s = step(proc, [p + [20, 21], p + [5, 5]])  # row 0 emits entry 1
    assert s[0, 20] == 0 and s[1, 20] == 4
    step(proc, [p + [20, 21, 10], p + [5, 5, 5]])
    s = step(proc, [p + [20, 21, 10, 30], p + [5, 5, 5, 5]])  # row 0 abandons " ab"
    assert s[0, 10] == 0 and s[1, 10] == 4
    assert rb.bonus[rb.trie.child(ROOT, 10)] == 4  # the shared RowBias is never mutated


def test_eos_guard_is_per_step_and_state_keeps_tracking():
    proc = TrieBiasProcessor([RowBias.static(toy_trie(), 5.0)], WS, eos_guard=True)
    p = [1, ASR_TEXT_ID]
    step(proc, [p])
    scores = torch.zeros(1, V)
    scores[0, 99564] = 10.0
    s = proc(torch.tensor([p + [10]]), scores)[0]  # guarded step: no bias at all
    assert s[11] == 0 and s[10] == 0
    s = step(proc, [p + [10, 11]])[0]  # the match still advanced during the guarded step
    assert s[12] == 5


def test_two_matches_one_dies_one_continues():
    t = TokenTrie()
    t.insert([10, 20, 31], 0)  # a two-word entry: " ab" " cd" " x"
    t.insert([20, 21], 1)  # " cd" "e": starts inside entry 0
    t.freeze()
    proc = TrieBiasProcessor([RowBias.static(t, 2.0)], WS, abandon_decay=0.5)
    p = [1, ASR_TEXT_ID]
    step(proc, [p])
    step(proc, [p + [10]])
    s = step(proc, [p + [10, 20]])[0]  # two live matches: entry 0 at " ab cd", entry 1 at " cd"
    assert s[31] == 2 and s[21] == 2
    s = step(proc, [p + [10, 20, 21]])[0]  # entry 0 dies, entry 1 completes
    assert s[10] == 1  # only the dead prefix of entry 0 is halved
    assert s[20] == 2  # entry 1's own path is untouched


def test_processor_records_call_time():
    proc = TrieBiasProcessor([RowBias.static(toy_trie(), 1.0)], WS)
    step(proc, [[1, ASR_TEXT_ID]])
    assert proc.call_s > 0 and proc.steps == 1


def test_from_spots_infinite_tau_is_flat():
    """tau = inf: every shortlisted entry gets the full alpha, whatever its spot score (ctc_flat configs)."""
    t = toy_trie()
    rb = RowBias.from_spots(t, [(0, -5.0), (1, -0.5)], alpha=2.0, tau=float("inf"))
    assert rb.entry_gain(0) == rb.entry_gain(1) == 2.0
    assert rb.entry_gain(2) == 0.0  # not shortlisted
    assert np.all(rb.bonus[1:] == 2.0)
