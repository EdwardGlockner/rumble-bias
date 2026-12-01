import itertools

import numpy as np
import torch

from rumble_bias.ctc_spotter import BLANK, CTCSpotter, Emissions, emissions_from_states
from rumble_bias.trie import TokenTrie


def brute_force(rt: np.ndarray, rb: np.ndarray, path: list[int]) -> float:
    """max over segments s..e and alignments of `path` that start on its first token at s and end on its last
    token at e, of the summed relative log-probs. rt: [T, V] token columns, rb: [T] blank."""
    T, best = rt.shape[0], -np.inf
    for s, e in itertools.combinations_with_replacement(range(T), 2):
        seg = range(s, e + 1)
        # dp over extended states without leading/trailing blank: 2k = token k, 2k+1 = blank after token k
        L = len(path)
        dp = np.full(2 * L, -np.inf)
        for i, t in enumerate(seg):
            new = np.full(2 * L, -np.inf)
            for st in range(2 * L):
                k = st // 2
                if st % 2 == 0:  # token k
                    prevs = [dp[st]]
                    if k > 0:
                        prevs.append(dp[st - 1])  # blank after k-1
                        if path[k] != path[k - 1]:
                            prevs.append(dp[st - 2])
                    elif i == 0:
                        prevs.append(0.0)
                    new[st] = max(prevs) + rt[t, path[k]]
                else:
                    new[st] = max(dp[st], dp[st - 1]) + rb[t]
            dp = new
        best = max(best, dp[2 * L - 2])
    return best


def random_emissions(T: int, V: int, seed: int) -> tuple[Emissions, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(T, V + 1)) * 2
    logits[:, V] += 1.5  # blank-heavy, like the real head
    lp = logits - np.log(np.exp(logits).sum(1, keepdims=True))
    best = lp.max(1)
    em = Emissions(torch.tensor(lp[:, :V]), torch.tensor(lp[:, V]), torch.tensor(best))
    return em, lp[:, :V] - best[:, None], lp[:, V] - best


def test_matches_brute_force_on_random_emissions():
    V = 5
    paths = [[0, 1, 2], [0, 1], [3], [2, 2], [4, 0, 4, 1], [1, 1, 1]]
    trie = TokenTrie()
    for i, p in enumerate(paths):
        trie.insert(p, i)
    sp = CTCSpotter(trie)
    assert sp.token_ids.tolist() == [0, 1, 2, 3, 4]  # columns map 1:1 here
    for seed in range(5):
        em, rt, rb = random_emissions(9, V, seed)
        score, per_tok, start, end = sp.score_entries(em)
        for i, p in enumerate(paths):
            ref = brute_force(rt, rb, p)
            if np.isfinite(ref):
                assert abs(score[i] - ref) < 1e-4, (seed, p, score[i], ref)
                assert abs(per_tok[i] - ref / len(p)) < 1e-4
                assert 0 <= start[i] <= end[i] < 9
            else:
                assert score[i] < -1e8


def test_present_keyword_scores_zero_absent_negative():
    # Greedy path: blank, 7, blank, 8, 9, blank. Token ids are sparse to test column mapping.
    V = 12
    T = 6
    lp = np.full((T, V + 1), -8.0)
    lp[:, V] = -0.01
    for t, k in [(1, 7), (3, 8), (4, 9)]:
        lp[t, k], lp[t, V] = -0.01, -8.0
    trie = TokenTrie()
    trie.insert([7, 8, 9], 0)
    trie.insert([7, 9], 1)
    trie.insert([3, 4], 2)
    trie.insert([8], 3)
    sp = CTCSpotter(trie)
    em = Emissions(torch.tensor(lp[:, sp.token_ids]), torch.tensor(lp[:, V]), torch.tensor(lp.max(1)))
    spots = {s.entry: s for s in sp.spot(em)}
    assert abs(spots[0].score) < 1e-5 and (spots[0].start, spots[0].end) == (1, 4)
    assert abs(spots[3].score) < 1e-5 and spots[3].start == spots[3].end == 3
    assert spots[1].score < -7  # must cover frame 3 with 7/9/blank instead of 8
    assert spots[2].score < -15
    assert [s.entry for s in sp.spot(em, top_k=2)] == [0, 3]
    assert [s.entry for s in sp.spot(em, min_score=-1.0)] == [0, 3]


def test_emissions_from_states_normalised_over_all_classes():
    torch.manual_seed(0)
    W = torch.randn(BLANK + 1, 8) * 0.1
    b = torch.zeros(BLANK + 1)
    h = torch.randn(5, 8)
    em = emissions_from_states(h, W, b, np.array([3, 10, 500]), chunk=2)
    full = torch.log_softmax(h @ W.T + b, dim=-1)
    assert torch.allclose(em.tokens, full[:, [3, 10, 500]], atol=1e-5)
    assert torch.allclose(em.blank, full[:, BLANK], atol=1e-5)
    assert torch.allclose(em.best, full.max(-1).values, atol=1e-5)


def test_beam_search_exact_above_beam():
    rng = np.random.default_rng(1)
    V = 6
    trie = TokenTrie()
    for e in range(300):
        trie.insert(rng.integers(0, V, size=rng.integers(1, 6)).tolist(), e)
    sp = CTCSpotter(trie)
    for seed in range(4):
        em, _, _ = random_emissions(30, V, seed)
        dense, dpt, dst, den = sp.score_entries(em)
        for beam in (3.0, 8.0, 1e6):
            pr, ppt, pst, pen = sp.score_entries(em, beam=beam)
            inside = dense >= -beam
            assert inside.any()
            np.testing.assert_allclose(pr[inside], dense[inside], atol=1e-4)
            np.testing.assert_allclose(ppt[inside], dpt[inside], atol=1e-4)
            assert (pst[inside] == dst[inside]).all() and (pen[inside] == den[inside]).all()
            assert (pr[~inside] < -1e8).all()
