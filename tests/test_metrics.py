from rumble_bias.metrics import BiasCounts, align


def test_align_marks_substitutions_insertions_and_deletions():
    assert align(["a", "b", "c"], ["a", "x", "c", "d"]) == [("a", "a"), ("b", "x"), ("c", "c"), (None, "d")]
    assert align(["a", "b"], ["b"]) == [("a", None), ("b", "b")]
    assert align([], ["a"]) == [(None, "a")]


def test_wer_splits_into_list_words_and_the_rest():
    c = BiasCounts()
    c.add("we use Nvidia chips", "we use in video chips", ["nvidia", "qualcomm"])
    c.add("Qualcomm reported", "qualcomm reported nvidia", ["nvidia", "qualcomm"])
    r = c.report()
    assert r["utterances"] == 2 and r["ref_words"] == 6
    # errors: clip 1 a substitution and an insertion, clip 2 an insertion
    assert r["wer"] == 50.0
    assert r["biased_ref_words"] == 2 and r["biased_recall"] == 50.0
    assert r["b_wer"] == 100.0  # the substituted "nvidia" and the inserted one, over 2 list words
    assert r["u_wer"] == 25.0  # the inserted "video" over 4 other words
    assert r["false_triggers"] == 1 and r["false_triggers_per_100_utts"] == 50.0


def test_an_inserted_list_word_is_a_false_trigger_and_a_list_error():
    c = BiasCounts()
    c.add("the results were good", "the pfizer results were good", {"pfizer"})
    assert (c.errors, c.b_err, c.u_err, c.false_trigger, c.b_ref) == (1, 1, 0, 1, 0)
    assert c.report()["b_wer"] is None and c.report()["biased_recall"] is None  # no list word was spoken


def test_a_list_word_written_for_another_word_is_a_false_trigger():
    c = BiasCounts()
    c.add("he took a tablet", "he took a pfizer", {"pfizer"})
    assert (c.false_trigger, c.b_err, c.u_err) == (1, 0, 1)  # the error belongs to the word that was spoken


def test_recall_counts_a_list_word_only_where_it_was_spoken():
    c = BiasCounts()
    c.add("pfizer and moderna", "pfizer and madonna", {"pfizer", "moderna"})
    assert (c.b_ref, c.b_hit, c.b_err, c.false_trigger) == (2, 1, 1, 0)
    c.add("moderna", "", {"moderna"})  # a deleted list word
    assert (c.b_ref, c.b_hit, c.b_err, c.errors) == (3, 1, 2, 2)


def test_words_are_compared_case_folded():
    c = BiasCounts()
    c.add("Pfizer Rose", "pfizer rose", {"PFIZER"})
    assert (c.errors, c.b_hit) == (0, 1)
