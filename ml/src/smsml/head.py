"""The linear head (score_v3) and the on-device personalization objective, mirrored by spamcore.

Personalization is MAP logistic regression anchored to the base weights, with each mark measured against the cutoff
of the tab its label puts the message in:
    minimize  Σ_i c_i · logloss(z_i − t_i, y_i)  +  ½ Σ_g λ_g ‖w_g − w_base,g‖²   subject to  |w_sender| ≤ sender_cap
where t_i is the logit of the Balanced Spam cutoff for a spam mark and of the Possible-spam cutoff for a not-spam mark
(Targets). A spam mark therefore pushes its message toward a clear Spam score: plain logistic loss is nearly
satisfied at p = 0.95, which still leaves the message in the Inbox. The parameters are the embedding block, the
content metadata, the hashed n-gram weights and the sender × content (SND) weights that occur in the examples (each
sparse block's "active set"), and one weight per sender identity among the examples. The base head has no sender
weights, so each starts at 0; it moves only with its own sender's marks (up for spam, down for not spam) and takes
only what their wording doesn't explain. The cap keeps it to a nudge: one sender can send both promos and messages the
user needs, so a sender can tip a borderline message but never decide one. The bias and the sender-type features stay
frozen. The problem is strictly convex, so any converged solver (scipy's L-BFGS-B here; in Kotlin, a hand-written
L-BFGS with an active set for the cap) reaches the same optimum.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.optimize import minimize

from . import bundle
from .decide import Thresholds
from .features import N_META, SENDER_SLICE, sparse_cosine
from .hashing import BUCKETS

EMBED_DIM = 384


@dataclass(frozen=True)
class Head:
    bias: float
    w_embed: np.ndarray
    mu_embed: np.ndarray
    w_meta: np.ndarray
    mu_meta: np.ndarray
    w_hash: np.ndarray
    w_snd: np.ndarray
    idf: np.ndarray
    fb_bias: float
    fb_scale: float
    w_meta_fb: np.ndarray
    # Learned weight per sender identity (SPEC sid); only personalization sets them, so the base-head file has none.
    w_sender: dict[str, float] = field(default_factory=dict)

    def to_blocks(self) -> dict[str, np.ndarray]:
        if self.w_sender:
            raise ValueError("a base head has no sender weights")
        f32 = lambda a: np.asarray(a, dtype=np.float32)  # noqa: E731
        return {
            "bias": np.asarray([self.bias], dtype=np.float64),
            "w_embed": f32(self.w_embed),
            "mu_embed": f32(self.mu_embed),
            "w_meta": f32(self.w_meta),
            "mu_meta": f32(self.mu_meta),
            "w_hash": f32(self.w_hash),
            "w_snd": f32(self.w_snd),
            "idf": f32(self.idf),
            "fb_bias": np.asarray([self.fb_bias], dtype=np.float64),
            "fb_scale": np.asarray([self.fb_scale], dtype=np.float64),
            "w_meta_fb": f32(self.w_meta_fb),
        }

    @staticmethod
    def from_blocks(b: dict[str, np.ndarray]) -> "Head":
        return Head(
            bias=float(b["bias"][0]), w_embed=b["w_embed"], mu_embed=b["mu_embed"], w_meta=b["w_meta"],
            mu_meta=b["mu_meta"], w_hash=b["w_hash"], w_snd=b["w_snd"], idf=b["idf"], fb_bias=float(b["fb_bias"][0]),
            fb_scale=float(b["fb_scale"][0]), w_meta_fb=b["w_meta_fb"],
        )

    def save(self, path) -> None:
        bundle.write(path, self.to_blocks())

    @staticmethod
    def load(path) -> "Head":
        return Head.from_blocks(bundle.read(path))

    def z(self, emb: np.ndarray | None, meta: np.ndarray, idx: np.ndarray, val: np.ndarray, snd_idx: np.ndarray,
          snd_val: np.ndarray, sid: str | None = None) -> float:
        """score_v3 logit, accumulated in double in SPEC order. A missing embedding contributes 0 (its mean)."""
        z = self.bias
        if emb is not None:
            z += float(np.dot(self.w_embed.astype(np.float64), emb.astype(np.float64) - self.mu_embed.astype(np.float64)))
        z += float(np.dot(self.w_meta.astype(np.float64), meta.astype(np.float64) - self.mu_meta.astype(np.float64)))
        z += float(np.dot(self.w_hash[idx].astype(np.float64), val.astype(np.float64)))
        z += self.snd_term(snd_idx, snd_val)
        z += self.sender_term(sid)
        return z

    def z_fallback(self, meta: np.ndarray, idx: np.ndarray, val: np.ndarray, snd_idx: np.ndarray,
                   snd_val: np.ndarray, sid: str | None = None) -> float:
        z = self.fb_bias + self.fb_scale * float(np.dot(self.w_hash[idx].astype(np.float64), val.astype(np.float64)))
        z += float(np.dot(self.w_meta_fb.astype(np.float64), meta.astype(np.float64) - self.mu_meta.astype(np.float64)))
        z += self.snd_term(snd_idx, snd_val)  # unscaled: the same SND and sender terms as the full head
        z += self.sender_term(sid)
        return z

    def snd_term(self, snd_idx: np.ndarray, snd_val: np.ndarray) -> float:
        return float(np.dot(self.w_snd[snd_idx].astype(np.float64), snd_val.astype(np.float64)))

    def sender_term(self, sid: str | None) -> float:
        return self.w_sender.get(sid, 0.0) if sid is not None else 0.0


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def logit(p: float) -> float:
    return float(np.log(p / (1.0 - p)))


@dataclass(frozen=True)
class Targets:
    """The logit each mark is trained against: the Balanced Spam cutoff's for spam, the Possible-spam cutoff's for not
    spam."""
    spam: float
    ham: float

    @staticmethod
    def of(thresholds: Thresholds) -> "Targets":
        return Targets(spam=logit(thresholds.balanced), ham=logit(thresholds.warn))


@dataclass(frozen=True)
class Example:
    emb: np.ndarray | None
    meta: np.ndarray
    idx: np.ndarray
    val: np.ndarray
    snd_idx: np.ndarray
    snd_val: np.ndarray
    label: int
    key: int = 0
    sid: str | None = None  # the sender's identity (SPEC sid)
    # Simulation only (s08's inbox replay): added to the base head's logit, to train against out-of-fold scores.
    offset: float = 0.0


FROZEN = 1e5  # a block whose prior is at least this stays at its base weights


@dataclass(frozen=True)
class Priors:
    embed: float = 1.0
    meta: float = 4.0
    hash: float = 0.5
    snd: float = 0.5
    sender: float = 1.0


@dataclass(frozen=True)
class Weighting:
    spam: float = 1.0
    ham: float = 1.0
    cluster_cap: float = 2.0
    cluster_cos: float = 0.8


def example_weights(examples: list[Example], w: Weighting) -> np.ndarray:
    """Base weight per example, then cap each near-duplicate cluster's total weight (scaled proportionally).

    Examples are all of the user's marks, oldest-first. Clusters use leader
    clustering in list order: an example joins the first earlier cluster (same label) whose leader has sparse cosine
    ≥ cluster_cos with it, otherwise it starts a new cluster. Mirrored exactly by spamcore's ExampleWeighting.
    """
    n = len(examples)
    base = np.array([w.spam if e.label == 1 else w.ham for e in examples], dtype=np.float64)
    leaders: list[int] = []
    cluster_of = np.full(n, -1, dtype=np.int64)
    for i in range(n):
        e = examples[i]
        for c, lead in enumerate(leaders):
            le = examples[lead]
            if le.label == e.label and sparse_cosine(le.idx, le.val, e.idx, e.val) >= w.cluster_cos:
                cluster_of[i] = c
                break
        else:
            cluster_of[i] = len(leaders)
            leaders.append(i)
    totals = np.zeros(len(leaders), dtype=np.float64)
    for i in range(n):
        totals[cluster_of[i]] += base[i]
    out = base.copy()
    for i in range(n):
        if totals[cluster_of[i]] > w.cluster_cap:
            out[i] = base[i] * (w.cluster_cap / totals[cluster_of[i]])
    return out


def personalize(base: Head, examples: list[Example], weights: np.ndarray, priors: Priors, targets: Targets,
                sender_cap: float, tol: float = 1e-10, max_iter: int = 500) -> Head:
    """Exact MAP optimum over the active sets (scipy L-BFGS-B), used as the reference for the Kotlin trainer.

    Parameters, in order: the embedding block, the metadata, the hashed n-gram weights of the examples' feature
    vectors, the SND weights of their SND vectors and the weights of their senders (sorted by sid, each bounded by
    ±sender_cap; none when the sender prior is frozen). The two sparse blocks are separate even where they share a
    bucket index.
    """
    use = [i for i in range(len(examples)) if weights[i] > 0]
    if not use:
        return base
    active = np.unique(np.concatenate([examples[i].idx for i in use]).astype(np.int64))
    snd_active = np.unique(np.concatenate([examples[i].snd_idx for i in use]).astype(np.int64))
    senders = [] if priors.sender >= FROZEN else sorted({examples[i].sid for i in use if examples[i].sid is not None})
    pos = {int(k): j for j, k in enumerate(active)}
    snd_pos = {int(k): j for j, k in enumerate(snd_active)}
    sender_pos = {s: j for j, s in enumerate(senders)}
    d_e, d_m, d_h, d_s = EMBED_DIM, N_META, len(active), len(snd_active)
    o_h, o_s, o_b = d_e + d_m, d_e + d_m + d_h, d_e + d_m + d_h + d_s
    w0 = np.concatenate([
        base.w_embed.astype(np.float64), base.w_meta.astype(np.float64), base.w_hash[active].astype(np.float64),
        base.w_snd[snd_active].astype(np.float64), np.array([base.sender_term(s) for s in senders], dtype=np.float64),
    ])
    lam = np.empty_like(w0)
    lam[:d_e] = priors.embed
    lam[d_e:o_h] = priors.meta
    lam[o_h:o_s] = priors.hash
    lam[o_s:o_b] = priors.snd
    lam[o_b:] = priors.sender
    frozen = np.zeros_like(w0, dtype=bool)
    frozen[d_e + SENDER_SLICE.start:d_e + SENDER_SLICE.stop] = True
    frozen[:d_e] |= priors.embed >= FROZEN
    frozen[d_e:o_h] |= priors.meta >= FROZEN
    frozen[o_h:o_s] |= priors.hash >= FROZEN
    frozen[o_s:o_b] |= priors.snd >= FROZEN
    mu_e = base.mu_embed.astype(np.float64)
    mu_m = base.mu_meta.astype(np.float64)
    rows_e = np.stack([
        (examples[i].emb.astype(np.float64) - mu_e) if examples[i].emb is not None else np.zeros(d_e) for i in use
    ])
    rows_m = np.stack([examples[i].meta.astype(np.float64) - mu_m for i in use])
    hash_rows = [(np.array([pos[int(k)] for k in examples[i].idx], dtype=np.int64),
                  examples[i].val.astype(np.float64)) for i in use]
    snd_rows = [(np.array([snd_pos[int(k)] for k in examples[i].snd_idx], dtype=np.int64),
                 examples[i].snd_val.astype(np.float64)) for i in use]
    # Each example's sender weight, or none (-1).
    b_col = np.array([sender_pos.get(examples[i].sid, -1) for i in use], dtype=np.int64)
    has_b = b_col >= 0
    y = np.array([examples[i].label for i in use], dtype=np.float64)
    c = np.array([weights[i] for i in use], dtype=np.float64)
    t = np.where(y == 1.0, targets.spam, targets.ham)
    offset = np.array([examples[i].offset for i in use], dtype=np.float64)

    def f(theta: np.ndarray):
        we, wm, wh, ws, wb = theta[:d_e], theta[d_e:o_h], theta[o_h:o_s], theta[o_s:o_b], theta[o_b:]
        zb = np.zeros(len(use))
        zb[has_b] = wb[b_col[has_b]]
        # Each logit relative to its mark's target
        z = base.bias + offset - t + rows_e @ we + rows_m @ wm + np.array([wh[p] @ v for p, v in hash_rows]) \
            + np.array([ws[p] @ v for p, v in snd_rows]) + zb
        # logloss = log(1 + e^z) - y z, computed stably
        loss = float(np.sum(c * (np.logaddexp(0.0, z) - y * z)))
        diff = theta - w0
        loss += 0.5 * float(np.sum(lam * diff * diff))
        r = c * (sigmoid(z) - y)
        g = np.empty_like(theta)
        g[:d_e] = rows_e.T @ r
        g[d_e:o_h] = rows_m.T @ r
        gh = np.zeros(d_h)
        for (p, v), ri in zip(hash_rows, r):
            np.add.at(gh, p, ri * v)
        g[o_h:o_s] = gh
        gs = np.zeros(d_s)
        for (p, v), ri in zip(snd_rows, r):
            np.add.at(gs, p, ri * v)
        g[o_s:o_b] = gs
        gb = np.zeros(len(senders))
        np.add.at(gb, b_col[has_b], r[has_b])
        g[o_b:] = gb
        g += lam * diff
        g[frozen] = 0.0
        return loss, g

    bounds = [(None, None)] * o_b + [(-sender_cap, sender_cap)] * len(senders)
    res = minimize(f, w0.copy(), jac=True, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": max_iter, "gtol": tol, "ftol": 1e-15})
    theta = res.x
    w_hash = base.w_hash.copy()
    w_hash[active] = theta[o_h:o_s].astype(np.float32)
    w_snd = base.w_snd.copy()
    w_snd[snd_active] = theta[o_s:o_b].astype(np.float32)
    w_sender = dict(base.w_sender)
    w_sender.update({s: float(np.float32(theta[o_b + j])) for s, j in sender_pos.items()})
    return replace(
        base,
        w_embed=theta[:d_e].astype(np.float32),
        w_meta=theta[d_e:o_h].astype(np.float32),
        w_hash=w_hash,
        w_snd=w_snd,
        w_sender=w_sender,
    )


def empty_head(idf: np.ndarray | None = None) -> Head:
    z = lambda n: np.zeros(n, dtype=np.float32)  # noqa: E731
    return Head(0.0, z(EMBED_DIM), z(EMBED_DIM), z(N_META), z(N_META), z(BUCKETS), z(BUCKETS),
                idf if idf is not None else np.ones(BUCKETS, dtype=np.float32), 0.0, 1.0, z(N_META))
