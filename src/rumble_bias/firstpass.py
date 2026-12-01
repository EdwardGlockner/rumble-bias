"""First-pass shortlist: glossary entries spelled close to something in an unbiased transcript.

Used by the "two_pass" decoder mode. The CTC gate misses words its head doesn't hear; the decoder
often still writes something close (*sprpraak* for *spraak*, *Solanky* for *Solanki*). Matching the glossary
against the first-pass text with a normalised Levenshtein ratio catches those.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from itertools import pairwise

import numpy as np

_WORD = re.compile(r"[\w']+")


def norm_words(text: str) -> list[str]:
    """Lowercase words, punctuation dropped (apostrophes kept)."""
    return _WORD.findall(text.lower())


def norm_term(term: str) -> str:
    return " ".join(norm_words(term))


def candidates(text: str) -> list[str]:
    """Words of `text`, plus adjacent pairs joined with and without a space (split compounds, two-word terms)."""
    w = norm_words(text)
    pairs = [x for a, b in pairwise(w) for x in (a + b, f"{a} {b}")]
    return list(dict.fromkeys(w + pairs))


def fuzzy_spots(
    terms: Sequence[str], text: str, threshold: float = 85.0, top_k: int = 20
) -> list[tuple[int, float]]:
    """(entry id, ratio 0-100) for the `top_k` normalised `terms` closest to a candidate of `text`, ratio >= threshold."""
    from rapidfuzz import fuzz, process

    cands = candidates(text)
    if not cands or not terms:
        return []
    best = process.cdist(terms, cands, scorer=fuzz.ratio, workers=1).max(axis=1)
    order = np.argsort(-best, kind="stable")[:top_k]
    return [(int(i), float(best[i])) for i in order if best[i] >= threshold]


def merge_spots(
    ctc: Sequence[tuple[int, float]], fuzzy: Sequence[tuple[int, float]], fuzzy_score: float = 0.0
) -> list[tuple[int, float]]:
    """Union of a CTC shortlist and fuzzy matches. Fuzzy-only entries get `fuzzy_score`; an entry in both keeps the
    better score. CTC order first, then new fuzzy entries."""
    out = dict(ctc)
    for e, _ in fuzzy:
        out[e] = max(out.get(e, fuzzy_score), fuzzy_score)
    return list(out.items())
