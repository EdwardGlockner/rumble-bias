"""Token prefix tree over a hotword glossary, in Rumble-2-Flash's decoder token ids.

The decoder and the CTC head share one vocabulary (99,630 tokens; the CTC head adds blank = 99,630), so one
trie serves both CTC spotting and decoder logit biasing.

One glossary entry needs several independent token paths:
a leading space can re-split the whole word, case changes the split, and inflected forms are usually not
"base + suffix tokens". So each entry is expanded into surface forms ({variants} x {case} x {space, bare}) and
each form's *canonical* tokenization is inserted as its own path. Paths share trie nodes only where the
tokenizer happens to agree.

Lookup: one dict access per step (`child(node, token)`), keyed by `node << TOKEN_BITS | token`.
`freeze()` adds flat numpy arrays (parent, token, depth, children in CSR form) for vectorised use.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

TOKEN_BITS = 17  # 2**17 = 131,072 > 99,631 classes
ROOT = 0

CASES = ("as_given", "lower", "title", "upper")


def case_forms(w: str, cases: Sequence[str] = CASES) -> list[str]:
    """Case variants of `w`, deduplicated, in the order of `cases`."""
    make = {
        "as_given": lambda s: s,
        "lower": str.lower,
        "title": lambda s: s[:1].upper() + s[1:],
        "upper": str.upper,
    }
    out: list[str] = []
    for c in cases:
        v = make[c](w)
        if v not in out:
            out.append(v)
    return out


@dataclass
class Entry:
    """One glossary entry: the term as the user wrote it, plus optional explicit variants (plural, inflection)."""

    term: str
    variants: tuple[str, ...] = ()
    weight: float = 1.0

    @property
    def forms(self) -> list[str]:
        return [self.term, *[v for v in self.variants if v != self.term]]


def parse_entry(line: str) -> Entry:
    """'paracetamol | paracetamols' -> Entry('paracetamol', ('paracetamols',))."""
    parts = [p.strip() for p in line.split("|") if p.strip()]
    return Entry(parts[0], tuple(parts[1:]))


@dataclass
class TokenTrie:
    """Prefix tree of token-id paths. Node 0 is the root (empty prefix)."""

    _edges: dict[int, int] = field(default_factory=dict)  # node << TOKEN_BITS | token -> child
    parent: list[int] = field(default_factory=lambda: [-1])
    token: list[int] = field(default_factory=lambda: [-1])
    depth: list[int] = field(default_factory=lambda: [0])
    terminal: dict[int, list[int]] = field(default_factory=dict)  # node -> entry ids ending there
    entries: list[Entry] = field(default_factory=list)
    paths: list[list[tuple[int, ...]]] = field(default_factory=list)  # entry id -> its token paths
    frozen: dict[str, np.ndarray] | None = None

    # ------------------------------------------------------------------ building

    @property
    def num_nodes(self) -> int:
        return len(self.parent)

    def child(self, node: int, tok: int) -> int:
        """Child of `node` along `tok`, or -1."""
        return self._edges.get((node << TOKEN_BITS) | tok, -1)

    def insert(self, path: Sequence[int], entry_id: int) -> int:
        """Add one token path ending in `entry_id`; returns its terminal node."""
        if not path:
            raise ValueError("empty token path")
        node = ROOT
        for t in path:
            key = (node << TOKEN_BITS) | int(t)
            nxt = self._edges.get(key)
            if nxt is None:
                nxt = len(self.parent)
                self._edges[key] = nxt
                self.parent.append(node)
                self.token.append(int(t))
                self.depth.append(self.depth[node] + 1)
            node = nxt
        ids = self.terminal.setdefault(node, [])
        if entry_id not in ids:
            ids.append(entry_id)
            while len(self.paths) <= entry_id:
                self.paths.append([])
            self.paths[entry_id].append(tuple(int(t) for t in path))
        self.frozen = None
        return node

    def walk(self, path: Iterable[int]) -> int:
        """Node reached by following `path` from the root, or -1."""
        node = ROOT
        for t in path:
            node = self.child(node, int(t))
            if node < 0:
                return -1
        return node

    def children(self, node: int) -> tuple[np.ndarray, np.ndarray]:
        """(tokens, child nodes) of `node`. Needs `freeze()`."""
        f = self.freeze()
        a, b = f["child_ptr"][node], f["child_ptr"][node + 1]
        return f["child_tok"][a:b], f["child_node"][a:b]

    def freeze(self) -> dict[str, np.ndarray]:
        """Flat arrays for vectorised use (recomputed after any insert)."""
        if self.frozen is not None:
            return self.frozen
        n = self.num_nodes
        parent = np.asarray(self.parent, dtype=np.int64)
        token = np.asarray(self.token, dtype=np.int64)
        order = np.lexsort((token[1:], parent[1:])) + 1  # non-root nodes grouped by parent
        counts = np.bincount(parent[1:], minlength=n)
        ptr = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(counts, out=ptr[1:])
        is_term = np.zeros(n, dtype=bool)
        is_term[list(self.terminal)] = True
        self.frozen = {
            "parent": parent,
            "token": token,
            "depth": np.asarray(self.depth, dtype=np.int64),
            "child_ptr": ptr,
            "child_tok": token[order],
            "child_node": order,
            "is_terminal": is_term,
        }
        return self.frozen

    # ------------------------------------------------------------------ glossary

    @classmethod
    def from_glossary(
        cls,
        entries: Sequence[Entry | str],
        encode: Callable[[str], list[int]],
        *,
        cases: Sequence[str] = CASES,
        bare: bool = True,
        suffixes: Sequence[str] = (),
    ) -> TokenTrie:
        """Build from glossary entries. `encode(text)` must be the decoder tokenizer without special tokens.

        Each entry form (term + explicit variants + term+suffix for each of `suffixes`) is expanded to its case
        variants, each with a leading space and, if `bare`, without one (start of transcript, after a bracket).
        The canonical `encode(text)` path of each is inserted.
        """
        trie = cls()
        for e in entries:
            entry = parse_entry(e) if isinstance(e, str) else e
            eid = len(trie.entries)
            trie.entries.append(entry)
            while len(trie.paths) <= eid:
                trie.paths.append([])
            seen: set[tuple[int, ...]] = set()
            forms = entry.forms + [entry.term + s for s in suffixes]
            for form in forms:
                for f in case_forms(form, cases):
                    for text in (" " + f, f) if bare else (" " + f,):
                        path = tuple(encode(text))
                        if path and path not in seen:
                            seen.add(path)
                            trie.insert(path, eid)
        trie.freeze()
        return trie

    def stats(self) -> dict:
        n_paths = sum(len(p) for p in self.paths)
        return {
            "entries": len(self.entries),
            "paths": n_paths,
            "nodes": self.num_nodes,
            "paths_per_entry": n_paths / max(len(self.entries), 1),
            "max_depth": max(self.depth),
            "distinct_tokens": len(set(self.token[1:])),
        }
