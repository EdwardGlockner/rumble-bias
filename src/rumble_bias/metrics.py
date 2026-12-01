"""WER and biased-word metrics.

Following Le et al. 2021 ("Contextualized streaming end-to-end speech recognition with trie-based deep biasing
and shallow fusion"): reference words are split into *biased* words (in the utterance's bias list) and
*unbiased* words; B-WER and U-WER are the WER restricted to each, from one word alignment of the whole
utterance. Insertions count towards B-WER if the inserted hypothesis word is in the bias list, else U-WER.

Also: entity recall (share of biased reference words that appear in the hypothesis at an aligned position)
and false triggers (hypothesis words from the bias list that are not in the reference at that position).

Text is normalised before scoring by the caller (e.g. whisper-normalizer); here, words are compared as given,
case-folded.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field


def align(ref: Sequence[str], hyp: Sequence[str]) -> list[tuple[str | None, str | None]]:
    """Levenshtein word alignment: (ref word or None, hyp word or None) pairs, in order."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]), d[i - 1][j] + 1, d[i][j - 1] + 1)
    out = []
    i, j = n, m
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            out.append((ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            out.append((ref[i - 1], None))
            i -= 1
        else:
            out.append((None, hyp[j - 1]))
            j -= 1
    return out[::-1]


@dataclass
class BiasCounts:
    ref_words: int = 0
    errors: int = 0
    b_ref: int = 0
    b_err: int = 0
    u_ref: int = 0
    u_err: int = 0
    b_hit: int = 0  # biased ref word correctly recognised
    false_trigger: int = 0  # hyp word from the bias list where the reference has something else / nothing
    utts: int = 0
    examples: list = field(default_factory=list)

    def add(self, ref: str, hyp: str, bias: Iterable[str]) -> None:
        bias = {b.lower() for b in bias}
        r, h = ref.lower().split(), hyp.lower().split()
        self.utts += 1
        for rw, hw in align(r, h):
            err = rw != hw
            self.errors += err
            if rw is not None:
                self.ref_words += 1
                if rw in bias:
                    self.b_ref += 1
                    self.b_err += err
                    self.b_hit += not err
                else:
                    self.u_ref += 1
                    self.u_err += err
            else:  # insertion
                if hw in bias:
                    self.b_err += 1
                else:
                    self.u_err += 1
            if hw is not None and hw in bias and err:
                self.false_trigger += 1

    def report(self) -> dict:
        def pct(a, b):
            return round(100 * a / b, 2) if b else None

        return {
            "utterances": self.utts,
            "ref_words": self.ref_words,
            "wer": pct(self.errors, self.ref_words),
            "b_wer": pct(self.b_err, self.b_ref),
            "u_wer": pct(self.u_err, self.u_ref),
            "biased_ref_words": self.b_ref,
            "biased_recall": pct(self.b_hit, self.b_ref),
            "false_triggers": self.false_trigger,
            "false_triggers_per_100_utts": pct(self.false_trigger, self.utts),
        }
