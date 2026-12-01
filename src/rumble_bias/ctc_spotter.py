"""Score every glossary entry against one utterance's CTC posteriors in a single pass over the frames.

The score of a token path w on frames s..e is the best CTC alignment of w there (no leading/trailing blank,
blanks allowed between tokens, a repeated token needs a blank in between), measured *relative to the best class
of each frame*:

    score(w) = max_{s<=e} max_{alignment a of w on s..e}  sum_{t=s..e} [ log p_t(a_t) - max_c log p_t(c) ]

It is <= 0. 0 means the keyword path explains its frames as well as the unconstrained best path (greedy CTC).
Frames outside s..e cost nothing, so the start and end are free. This is a log likelihood ratio between "the
keyword is here" and "free decoding", which makes scores comparable across utterances without a separate
filler model.

All trie nodes are scored at once with token passing: each node holds the best score of an alignment that has
emitted its prefix and is now in the node's token (L) or in a blank after it (B). The root acts as a source of
score 0 at every frame, which is what makes the start free. Cost: O(frames x nodes), vectorised (torch).

Emissions come from the checkpoint's CTC head (Linear 896 -> 99,631, blank = 99,630) applied to the encoder
states that generate() already computed (see rumblex.aligner.CTCHead); only the trie's tokens, the blank and
the per-frame maximum are kept.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from rumble_bias.trie import TOKEN_BITS, TokenTrie

BLANK = 99_630  # the head's last class; the classes before it are the decoder's vocabulary
NEG = -1e9  # finite "minus infinity", so max/argmax stay well defined


@dataclass
class Emissions:
    """CTC log-probs (normalised over all 99,631 classes) restricted to what the spotter needs."""

    tokens: torch.Tensor  # [T, U] log p of the trie's distinct tokens
    blank: torch.Tensor  # [T]
    best: torch.Tensor  # [T] max over all classes
    logz: torch.Tensor | None = None  # [T] log normaliser of the head's logits, to add token columns later

    @property
    def frames(self) -> int:
        return int(self.blank.shape[0])


@torch.inference_mode()
def emissions_from_states(
    states: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, token_ids: np.ndarray, chunk: int = 512
) -> Emissions:
    """Run the CTC head on encoder states [T, 896] and keep the given token columns, blank and the frame max."""
    dev = weight.device
    idx = torch.as_tensor(token_ids, device=dev, dtype=torch.long)
    toks, blank, best, logz = [], [], [], []
    h = states.to(dev, weight.dtype)
    for i in range(0, h.shape[0], chunk):
        logits = torch.nn.functional.linear(h[i : i + chunk], weight, bias)
        z = torch.logsumexp(logits, dim=-1)
        toks.append(logits[:, idx] - z[:, None])
        blank.append(logits[:, BLANK] - z)
        best.append(logits.max(-1).values - z)
        logz.append(z)
    if not toks:
        e = torch.zeros(0, device=dev)
        return Emissions(torch.zeros(0, len(idx), device=dev), e, e)
    return Emissions(torch.cat(toks), torch.cat(blank), torch.cat(best), torch.cat(logz))


@dataclass
class Spot:
    entry: int
    term: str
    score: float  # log ratio vs free decoding, <= 0
    per_token: float  # score / number of tokens in the best path
    start: int  # first frame of the best alignment
    end: int  # last frame


class CTCSpotter:
    """Scores all entries of a TokenTrie against CTC emissions."""

    def __init__(self, trie: TokenTrie, device: str | torch.device = "cpu"):
        f = trie.freeze()
        self.trie = trie
        self.device = torch.device(device)
        self.token_ids = np.unique(f["token"][1:])  # columns to keep from the CTC head
        col = np.searchsorted(self.token_ids, f["token"][1:])
        d = self.device
        self.n = trie.num_nodes
        self.col = torch.as_tensor(np.concatenate([[0], col]), device=d)  # root's column is unused
        self.parent = torch.as_tensor(np.maximum(f["parent"], 0), device=d)
        same = np.zeros(self.n, dtype=bool)
        same[1:] = f["token"][1:] == f["token"][f["parent"][1:]]
        self.diff_from_parent = torch.as_tensor(~same, device=d)
        self.depth = torch.as_tensor(f["depth"], device=d)
        pairs = [(node, e) for node, es in trie.terminal.items() for e in es]
        self.term_node = torch.as_tensor([p[0] for p in pairs], device=d, dtype=torch.long)
        self.term_entry = torch.as_tensor([p[1] for p in pairs], device=d, dtype=torch.long)
        self.n_entries = max(len(trie.entries), max((p[1] for p in pairs), default=-1) + 1)
        # numpy copies for the pruned (sparse) search
        self.np_token = f["token"]
        self.np_col = np.concatenate([[0], col])
        keys = np.asarray([k for k in trie._edges], dtype=np.int64)
        kids = np.asarray([trie._edges[k] for k in keys.tolist()], dtype=np.int64)
        order = np.argsort(keys)
        self.edge_keys, self.edge_child = keys[order], kids[order]

    def node_scores_beam(self, em: Emissions, beam: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Same as `node_scores`, but only hypotheses scoring >= -beam are kept.

        Every step adds a log ratio <= 0, so a prefix below -beam can't end above -beam: the result is exact
        for every node whose true score is >= -beam; the rest report NEG. With a peaky CTC head only a few
        tokens per frame pass the beam, so the active set stays small for beam ~10. A wide beam on a large
        glossary can blow up (beam 20 x 10k entries ran out of hand).
        """
        rt = (em.tokens - em.best[:, None]).float().cpu().numpy()
        rb = (em.blank - em.best).float().cpu().numpy()
        n = self.n
        best = np.full(n, NEG)
        bs = np.zeros(n, dtype=np.int64)
        be = np.zeros(n, dtype=np.int64)
        an = np.zeros(0, dtype=np.int64)  # active nodes, sorted, unique
        aL = aB = np.zeros(0)
        aSL = aSB = np.zeros(0, dtype=np.int64)
        tok, col, ek, ec = self.np_token, self.np_col, self.edge_keys, self.edge_child
        for t in range(rt.shape[0]):
            r = rt[t]
            kc = np.nonzero(r >= -beam)[0]
            ktok, kr = self.token_ids[kc], r[kc]
            # stay in the node's token / move to (or stay in) the blank after it
            sL = aL + r[col[an]]
            use_b = aB >= aL
            nB = np.where(use_b, aB, aL) + rb[t]
            nSB = np.where(use_b, aSB, aSL)
            # advance to a child along a token that passed the beam; the root is a free source at frame t
            srcN = np.concatenate([[0], an])
            srcB = np.concatenate([[0.0], aB])
            srcSB = np.concatenate([[t], aSB])
            srcL = np.concatenate([[NEG], aL])
            srcSL = np.concatenate([[0], aSL])
            if len(kc):
                keys = ((srcN[:, None] << TOKEN_BITS) | ktok[None, :]).ravel()
                pos = np.minimum(np.searchsorted(ek, keys), len(ek) - 1)
                hit = np.nonzero(ek[pos] == keys)[0]
                pi, ki = np.divmod(hit, len(kc))
                child = ec[pos[hit]]
                lfrom = np.where(tok[srcN[pi]] != ktok[ki], srcL[pi], NEG)
                ub = srcB[pi] >= lfrom
                tl = np.where(ub, srcB[pi], lfrom) + kr[ki]
                tsl = np.where(ub, srcSB[pi], srcSL[pi])
            else:
                child, tl, tsl = np.zeros(0, np.int64), np.zeros(0), np.zeros(0, np.int64)
            nodes = np.concatenate([an, child])
            L = np.concatenate([sL, tl])
            SL = np.concatenate([aSL, tsl])
            o = np.lexsort((-L, nodes))
            nodes, L, SL = nodes[o], L[o], SL[o]
            first = np.ones(len(nodes), dtype=bool)
            first[1:] = nodes[1:] != nodes[:-1]
            U, L, SL = nodes[first], L[first], SL[first]
            i = np.minimum(np.searchsorted(an, U), max(len(an) - 1, 0))
            found = (an[i] == U) if len(an) else np.zeros(len(U), dtype=bool)
            B = np.where(found, nB[i] if len(an) else NEG, NEG)
            SB = np.where(found, nSB[i] if len(an) else 0, 0)
            L = np.where(L >= -beam, L, NEG)
            B = np.where(B >= -beam, B, NEG)
            better = L > best[U]
            best[U[better]] = L[better]
            bs[U[better]] = SL[better]
            be[U[better]] = t
            keep = (L > NEG / 2) | (B > NEG / 2)
            an, aL, aSL, aB, aSB = U[keep], L[keep], SL[keep], B[keep], SB[keep]
        return best, bs, be

    @torch.inference_mode()
    def node_scores(self, em: Emissions) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Best score of each node's prefix ending on a token frame: (score [N], start [N], end [N])."""
        d, n = self.device, self.n
        rt = (em.tokens.to(d) - em.best.to(d)[:, None]).float()  # [T, U], <= 0
        rb = (em.blank.to(d) - em.best.to(d)).float()  # [T]
        L = torch.full((n,), NEG, device=d)
        B = torch.full((n,), NEG, device=d)
        SL = torch.zeros(n, dtype=torch.long, device=d)
        SB = torch.zeros(n, dtype=torch.long, device=d)
        best = torch.full((n,), NEG, device=d)
        bs = torch.zeros(n, dtype=torch.long, device=d)
        be = torch.zeros(n, dtype=torch.long, device=d)
        par, diff = self.parent, self.diff_from_parent
        neg = torch.tensor(NEG, device=d)
        for t in range(em.frames):
            # The root is a free source: "keyword starts at frame t" costs nothing before t.
            B[0], SB[0], L[0] = 0.0, t, NEG
            from_b, from_l = B[par], torch.where(diff, L[par], neg)
            cand = torch.stack([L, from_b, from_l])
            arg = cand.argmax(0)
            prev = cand.gather(0, arg[None])[0]
            start = torch.stack([SL, SB[par], SL[par]]).gather(0, arg[None])[0]
            new_l = prev + rt[t, self.col]
            stay_b = B >= L
            new_b = torch.where(stay_b, B, L) + rb[t]
            SB = torch.where(stay_b, SB, SL)
            L, B, SL = new_l, new_b, start
            L[0] = NEG
            better = L > best
            best = torch.where(better, L, best)
            bs = torch.where(better, SL, bs)
            be = torch.where(better, torch.full_like(be, t), be)
        return best, bs, be

    @torch.inference_mode()
    def score_entries(
        self, em: Emissions, beam: float | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Per entry: (score, per-token score, start frame, end frame), best over the entry's paths.
        With `beam`, the pruned search is used (exact for entries scoring >= -beam, NEG for the rest)."""
        if beam is None:
            best, bs, be = self.node_scores(em)
        else:
            arrs = self.node_scores_beam(em, beam)
            best, bs, be = (torch.as_tensor(a, device=self.device) for a in arrs)
            best = best.float()
        n_e = self.n_entries
        s = best[self.term_node]
        per_tok = s / self.depth[self.term_node]
        out = torch.full((n_e,), NEG, device=self.device)
        out.scatter_reduce_(0, self.term_entry, s, reduce="amax")
        # Locate the winning terminal per entry for its frames and per-token score.
        win = s >= out[self.term_entry]
        idx = torch.full((n_e,), -1, dtype=torch.long, device=self.device)
        idx.scatter_(0, self.term_entry[win], torch.nonzero(win)[:, 0])
        ok = idx >= 0
        pt = torch.full((n_e,), NEG, device=self.device)
        st = torch.zeros(n_e, dtype=torch.long, device=self.device)
        en = torch.zeros(n_e, dtype=torch.long, device=self.device)
        pt[ok] = per_tok[idx[ok]]
        st[ok] = bs[self.term_node[idx[ok]]]
        en[ok] = be[self.term_node[idx[ok]]]
        return out.cpu().numpy(), pt.cpu().numpy(), st.cpu().numpy(), en.cpu().numpy()

    def spot(
        self,
        em: Emissions,
        top_k: int | None = None,
        min_score: float | None = None,
        beam: float | None = None,
    ) -> list[Spot]:
        """Entries sorted best first by score, optionally cut to the top K and/or a threshold. With a `beam`,
        scores below -beam are lost."""
        score, pt, st, en = self.score_entries(em, beam)
        keep = score > NEG / 2
        if min_score is not None:
            keep &= score >= min_score
        order = np.argsort(-score, kind="stable")
        order = order[keep[order]]
        out = []
        for e in order[: top_k or len(order)]:
            term = self.trie.entries[e].term if e < len(self.trie.entries) else str(e)
            out.append(Spot(int(e), term, float(score[e]), float(pt[e]), int(st[e]), int(en[e])))
        return out
