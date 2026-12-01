from rumble_bias.firstpass import candidates, fuzzy_spots, merge_spots, norm_term


def test_candidates_words_and_pairs():
    c = candidates("Het orkaan seizoen, begint!")
    assert c[:4] == ["het", "orkaan", "seizoen", "begint"]
    assert "orkaanseizoen" in c and "orkaan seizoen" in c


def test_fuzzy_spots_catches_near_spellings_only():
    terms = [norm_term(t) for t in ["Solanki", "orkaanseizoen", "paracetamol", "spraak"]]
    hits = dict(fuzzy_spots(terms, "Mr. Solanky said the orkaan seizoen sprpraak", threshold=85))
    assert set(hits) == {0, 1, 3}  # paracetamol isn't there
    assert hits[1] == 100.0  # split compound joined back
    assert fuzzy_spots(terms, "", threshold=85) == []


def test_fuzzy_spots_top_k_and_threshold():
    terms = ["abcdef", "abcdeg", "abcdxx"]
    assert [e for e, _ in fuzzy_spots(terms, "abcdef", threshold=80, top_k=1)] == [0]
    assert {e for e, _ in fuzzy_spots(terms, "abcdef", threshold=80, top_k=5)} == {0, 1}


def test_merge_spots_union_keeps_better_score():
    m = dict(merge_spots([(3, -4.0), (5, 0.0)], [(3, 90.0), (7, 88.0)], fuzzy_score=-1.0))
    assert m == {3: -1.0, 5: 0.0, 7: -1.0}
