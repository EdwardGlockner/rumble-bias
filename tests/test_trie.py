import numpy as np
import pytest

from rumble_bias.trie import Entry, TokenTrie, case_forms, parse_entry


def toy_encode(text: str) -> list[int]:
    """Deterministic fake tokenizer: one id per character, a leading space shifts the first id by 1000."""
    ids = [ord(c) for c in text.lstrip(" ")]
    if text.startswith(" ") and ids:
        ids[0] += 1000
    return ids


def test_insert_walk_and_shared_prefix():
    t = TokenTrie()
    a = t.insert([5, 6, 7], 0)
    b = t.insert([5, 6, 8], 1)
    assert t.num_nodes == 5  # root, 5, 6, 7, 8
    assert t.walk([5, 6, 7]) == a and t.walk([5, 6, 8]) == b
    assert t.walk([5, 9]) == -1
    assert t.child(t.walk([5]), 6) == t.walk([5, 6])
    assert t.terminal == {a: [0], b: [1]}
    toks, nodes = t.children(t.walk([5, 6]))
    assert toks.tolist() == [7, 8] and nodes.tolist() == [a, b]


def test_two_entries_same_path_share_terminal():
    t = TokenTrie()
    n1 = t.insert([1, 2], 0)
    n2 = t.insert([1, 2], 1)
    assert n1 == n2 and t.terminal[n1] == [0, 1]


def test_freeze_csr_matches_children():
    rng = np.random.default_rng(0)
    t = TokenTrie()
    for e in range(200):
        t.insert(rng.integers(0, 6, size=rng.integers(1, 5)).tolist(), e)
    f = t.freeze()
    for node in range(t.num_nodes):
        toks, kids = t.children(node)
        assert all(t.child(node, int(k)) == int(c) for k, c in zip(toks, kids))
        assert len(toks) == int((f["parent"][1:] == node).sum())
        assert all(f["parent"][c] == node and f["depth"][c] == f["depth"][node] + 1 for c in kids)


def test_empty_path_rejected():
    with pytest.raises(ValueError):
        TokenTrie().insert([], 0)


def test_case_forms_and_parse():
    assert case_forms("ASML") == ["ASML", "asml"]
    assert case_forms("pipeline", ("as_given", "title")) == ["pipeline", "Pipeline"]
    assert parse_entry(" Nvidia | Nvidia's ") == Entry("Nvidia", ("Nvidia's",))


def test_from_glossary_expands_forms():
    t = TokenTrie.from_glossary(["ab | abs"], toy_encode, cases=("as_given", "upper"))
    # forms: ab, abs; cases: ab/AB, abs/ABS; each spaced + bare -> 8 distinct paths
    assert t.stats()["paths"] == 8
    assert t.walk(toy_encode(" ABS")) in t.terminal
    assert t.walk(toy_encode("ab")) in t.terminal
    no_bare = TokenTrie.from_glossary(["ab"], toy_encode, cases=("as_given",), bare=False)
    assert no_bare.stats()["paths"] == 1


def test_from_glossary_suffixes():
    t = TokenTrie.from_glossary(
        [Entry("huis")], toy_encode, cases=("as_given",), bare=False, suffixes=("en",)
    )
    assert t.walk(toy_encode(" huisen")) in t.terminal


def test_real_tokenizer_paths():
    tr = pytest.importorskip("transformers")
    try:
        tok = tr.AutoTokenizer.from_pretrained("Reson8/Rumble-2-Flash")
    except OSError:
        pytest.skip("tokenizer not available offline")
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    t = TokenTrie.from_glossary(["ziekenhuisopname | ziekenhuisopnames", "paracetamol"], enc)
    for text in [" ziekenhuisopname", "Ziekenhuisopnames", " PARACETAMOL", "paracetamol"]:
        node = t.walk(enc(text))
        assert node in t.terminal, text
    assert t.terminal[t.walk(enc(" paracetamol"))] == [1]
    # " ziekenhuisopname" and " ziekenhuisopnames" share their first 5 tokens, so their nodes do too
    a, b = enc(" ziekenhuisopname"), enc(" ziekenhuisopnames")
    assert t.walk(a[:5]) == t.walk(b[:5]) != -1
