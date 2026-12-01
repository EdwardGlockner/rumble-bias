"""Trie logit biasing for Rumble-2-Flash's decoder, optionally gated by the CTC spotter.

Each batch row gets a `RowBias`: a token trie and a bonus per trie node. At every decoding step the processor
adds, for each token, the largest bonus of a trie edge that the token would follow from the row's current
trie states:

- the root, i.e. starting an entry: only tokens that begin a word (leading space), or any first token at the
  very start of the transcript (the "bare" paths);
- every partial match still alive (an entry whose first tokens were just generated).

After a token is generated, partial matches that can't continue are dropped. A match that reaches a terminal
node and continues no further is done, so a bias never outlives its entry ("reset on completion").

Three guards against runaway biasing:
- repeat decay: once a row has emitted an entry (a match reached one of its terminal nodes), that entry's gain
  is multiplied by `repeat_decay` (0 = never boost it again in this row), and the bonuses of the nodes on its
  paths are recomputed from the entries still below them;
- abandon decay: when a partial match dies before reaching a terminal node (its first pieces were emitted but
  the entry didn't follow), the bonuses on that prefix's nodes are multiplied by `abandon_decay`. Only the
  prefix is penalised, not every entry below it: on a large trie most common word starts are someone's prefix.
  This stops loops like "op op op ..." when a word's first piece ("op" of "opgewekt") is a word by itself;
- EOS guard: a row whose unbiased argmax is a special token (end of sequence, mostly) gets no bias at that
  step, so a bonus can't keep a finished transcript going.

Decoding is greedy (num_beams = 1), so a bonus only changes which token wins at that step; nothing has to be
taken back when a partial match fails, as it would in beam search.

Bonuses:
- static: alpha for every node of the full glossary trie (the "static AR trie" baseline);
- CTC-gated (`RowBias.from_spots`): only the spotter's shortlist for that utterance is in the trie, and each
  node's bonus is alpha * exp(s / tau), s being the best spot score of the entries below the node (s <= 0).

Rows only start biasing once they are in the text part of the output: after `<asr_text>`, which is in the
prompt when the language is forced and generated otherwise.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from rumblex.transcriber import (  # <asr_text>; ids from the second up are special
    ASR_TEXT_ID,
    FIRST_SPECIAL_ID,
)
from transformers import LogitsProcessor

from rumble_bias.trie import ROOT, TokenTrie


def word_start_mask(tokenizer, size: int) -> np.ndarray:
    """True for token ids whose piece starts with the byte-level space marker (Ġ)."""
    mask = np.zeros(size, dtype=bool)
    for piece, i in tokenizer.get_vocab().items():
        if i < size and piece.startswith("Ġ"):
            mask[i] = True
    return mask


@dataclass
class RowBias:
    """One utterance's biasing trie and per-node bonus (index = trie node; root unused)."""

    trie: TokenTrie
    bonus: np.ndarray
    gain: float | dict[int, float] = 0.0  # per-entry gain: one value for all (static) or entry -> gain

    def entry_gain(self, e: int) -> float:
        return self.gain if isinstance(self.gain, float) else self.gain.get(e, 0.0)

    @classmethod
    def static(cls, trie: TokenTrie, alpha: float) -> RowBias:
        b = np.full(trie.num_nodes, alpha, dtype=np.float32)
        b[ROOT] = 0.0
        return cls(trie, b, float(alpha))

    @classmethod
    def from_spots(
        cls, trie: TokenTrie, spots: Sequence[tuple[int, float]], alpha: float, tau: float = 2.0
    ) -> RowBias:
        """Sub-trie of the shortlisted entries `(entry id, spot score)` of `trie`, with gated bonuses."""
        sub = TokenTrie()
        best: dict[int, float] = {}
        gain: dict[int, float] = {}
        for e, s in spots:
            g = alpha * float(np.exp(min(s, 0.0) / tau))
            gain[e] = max(gain.get(e, 0.0), g)
            for path in trie.paths[e]:
                sub.insert(path, e)
                node = ROOT
                for t in path:
                    node = sub.child(node, t)
                    best[node] = max(best.get(node, 0.0), g)
        sub.entries = trie.entries
        sub.freeze()
        b = np.zeros(sub.num_nodes, dtype=np.float32)
        for n, g in best.items():
            b[n] = g
        return cls(sub, b, gain)


class _RowState:
    __slots__ = (
        "active",
        "at_start",
        "below",
        "bias",
        "bonus",
        "device",
        "in_text",
        "mult",
        "node_mult",
        "root_all",
        "root_ws",
        "word_start",
    )

    def __init__(self, bias: RowBias | None, word_start: np.ndarray, device):
        self.bias = bias
        self.in_text = False
        self.at_start = False
        self.active: list[int] = []
        self.root_all = self.root_ws = None
        self.word_start, self.device = word_start, device
        self.bonus = bias.bonus if bias is not None else None  # copied on first change
        self.mult: dict[int, float] = {}  # entry -> gain multiplier after repeats
        self.node_mult: dict[int, float] = {}  # node -> bonus multiplier after abandoned matches
        self.below: dict[int, list[int]] = {}  # node -> entries ending in its subtree (lazy)
        if bias is not None:
            self._root_edges()

    def _root_edges(self) -> None:
        toks, kids = self.bias.trie.children(ROOT)
        ws = self.word_start[toks] if len(toks) else np.zeros(0, dtype=bool)
        self.root_all = _edge_tensors(toks, self.bonus[kids], self.device)
        self.root_ws = _edge_tensors(toks[ws], self.bonus[kids[ws]], self.device)

    def _entries_below(self, node: int) -> list[int]:
        if node not in self.below:
            trie, out, stack = self.bias.trie, [], [node]
            while stack:
                n = stack.pop()
                out.extend(trie.terminal.get(n, ()))
                stack.extend(trie.children(n)[1].tolist())
            self.below[node] = out
        return self.below[node]

    def _own_bonus(self) -> None:
        if self.bonus is self.bias.bonus:
            self.bonus = self.bonus.copy()

    def abandoned(self, nodes: list[int], decay: float) -> None:
        """Partial matches that died at `nodes`: scale the bonus of every node on their prefixes by `decay`."""
        self._own_bonus()
        parent = self.bias.trie.parent
        seen = set()
        for n in nodes:
            while n > ROOT and n not in seen:
                seen.add(n)
                self.node_mult[n] = self.node_mult.get(n, 1.0) * decay
                self.bonus[n] *= decay
                n = parent[n]
        self._root_edges()

    def completed(self, entries: list[int], decay: float) -> None:
        """Entries just emitted: scale their gain by `decay` and recompute the bonuses on their paths."""
        self._own_bonus()
        trie = self.bias.trie
        for e in entries:
            self.mult[e] = self.mult.get(e, 1.0) * decay
        nodes = set()
        for e in entries:
            for path in trie.paths[e]:
                node = ROOT
                for t in path:
                    node = trie.child(node, t)
                    if node < 0:
                        break
                    nodes.add(node)
        for n in nodes:
            self.bonus[n] = self.node_mult.get(n, 1.0) * max(
                (self.bias.entry_gain(x) * self.mult.get(x, 1.0) for x in self._entries_below(n)), default=0.0
            )
        self._root_edges()


def _edge_tensors(toks: np.ndarray, bon: np.ndarray, device) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.as_tensor(np.asarray(toks, dtype=np.int64), device=device),
        torch.as_tensor(np.asarray(bon, dtype=np.float32), device=device),
    )


class TrieBiasProcessor(LogitsProcessor):
    """HF LogitsProcessor (callable on (input_ids, scores)). `rows` is a list of RowBias|None per batch row,
    or a zero-argument callable returning it, called at the first decoding step. The callable form lets the
    CTC spotter run on encoder states that the prefill has just computed, without a second encoder pass.
    Greedy decoding only: row i of every call has to continue row i of the call before."""

    def __init__(
        self,
        rows: Sequence[RowBias | None] | Callable[[], Sequence[RowBias | None]],
        word_start: np.ndarray,
        repeat_decay: float = 1.0,
        eos_guard: bool = False,
        abandon_decay: float = 1.0,
    ):
        self._rows = rows
        self.word_start = word_start
        self.repeat_decay = repeat_decay
        self.abandon_decay = abandon_decay
        self.eos_guard = eos_guard
        self.state: list[_RowState] | None = None
        self.start_len = 0
        self.steps = 0
        self.setup_s = 0.0
        self.call_s = 0.0  # host time in __call__, setup and CTC spotting included

    def _init(self, input_ids: torch.Tensor) -> None:
        t0 = time.perf_counter()
        rows = list(self._rows() if callable(self._rows) else self._rows)
        if len(rows) != input_ids.shape[0]:
            raise ValueError(f"{len(rows)} row biases for a batch of {input_ids.shape[0]}")
        self.state = [_RowState(r, self.word_start, input_ids.device) for r in rows]
        self.start_len = input_ids.shape[1]
        for st, ids in zip(self.state, input_ids.tolist()):
            if ASR_TEXT_ID in ids:  # forced language: the prompt already ends in `language X<asr_text>`
                st.in_text = st.at_start = True
        self.setup_s = time.perf_counter() - t0

    def _advance(self, st: _RowState, tok: int) -> None:
        if not st.in_text:
            if tok == ASR_TEXT_ID:
                st.in_text = st.at_start = True
            return
        trie = st.bias.trie
        nxt, dead = [], []
        for n in st.active:
            c = trie.child(n, tok)
            if c >= 0:
                nxt.append(c)
            elif n not in trie.terminal:
                dead.append(n)
        if st.at_start or (tok < len(self.word_start) and self.word_start[tok]):
            c = trie.child(ROOT, tok)
            if c >= 0 and c not in nxt:
                nxt.append(c)
        if dead and self.abandon_decay != 1.0:
            st.abandoned(dead, self.abandon_decay)
        st.active = nxt
        st.at_start = False
        if self.repeat_decay != 1.0:
            done = [e for n in nxt for e in trie.terminal.get(n, ())]
            if done:
                st.completed(done, self.repeat_decay)

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        t0 = time.perf_counter()
        try:
            return self._call(input_ids, scores)
        finally:
            self.call_s += time.perf_counter() - t0

    def _call(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        if self.state is None:
            self._init(input_ids)
        else:
            for st, tok in zip(self.state, input_ids[:, -1].tolist()):
                if st.bias is not None:
                    self._advance(st, tok)
        self.steps += 1
        V = scores.shape[-1]
        top = scores.argmax(-1).tolist() if self.eos_guard else None
        for b, st in enumerate(self.state):
            if st.bias is None or not st.in_text:
                continue
            if top is not None and top[b] >= FIRST_SPECIAL_ID:
                continue
            parts = [st.root_all if st.at_start else st.root_ws]
            for n in st.active:
                toks, kids = st.bias.trie.children(n)
                if len(toks):
                    parts.append(_edge_tensors(toks, st.bonus[kids], scores.device))
            toks = torch.cat([p[0] for p in parts])
            if not len(toks):
                continue
            bon = torch.cat([p[1] for p in parts]).to(scores.dtype)
            add = torch.zeros(V, device=scores.device, dtype=scores.dtype)
            add.scatter_reduce_(0, toks, bon, reduce="amax")
            scores[b] += add
        return scores
