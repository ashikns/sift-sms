from dataclasses import replace

import numpy as np
import pytest

from smsml.features import N_META, SENDER_SLICE
from smsml.head import (EMBED_DIM, FROZEN, Example, Head, Priors, Targets, Weighting, empty_head, example_weights,
                        personalize)

EMPTY_IDX = np.zeros(0, dtype=np.int32)
EMPTY_VAL = np.zeros(0, dtype=np.float32)
# Cutoff logits like the shipped bundle's: Balanced Spam ≈ 4, Possible spam ≈ 0.
TARGETS = Targets(spam=4.0, ham=0.0)
CAP = 1.5  # the sender weight's bound, as shipped


def small_head(seed: int = 3) -> Head:
    rng = np.random.default_rng(seed)
    head = empty_head()
    w_hash = head.w_hash.copy()
    w_hash[[5, 9, 40]] = [0.5, -1.0, 2.0]
    w_snd = head.w_snd.copy()
    w_snd[[5, 7, 300]] = [1.5, -0.25, 3.0]
    return replace(head, bias=-0.5, w_embed=rng.normal(0, 0.5, EMBED_DIM).astype(np.float32),
                   w_meta=rng.normal(0, 0.5, N_META).astype(np.float32), mu_meta=np.full(N_META, 0.1, np.float32),
                   w_hash=w_hash, w_snd=w_snd, fb_bias=-1.0, fb_scale=2.0,
                   w_meta_fb=np.full(N_META, 0.2, np.float32))


def test_z_adds_the_snd_term_and_the_fallback_adds_it_unscaled():
    head = small_head()
    rng = np.random.default_rng(1)
    emb = rng.normal(0, 1, EMBED_DIM).astype(np.float32)
    meta = rng.uniform(0, 1, N_META).astype(np.float32)
    idx, val = np.array([5, 9], np.int32), np.array([0.6, 0.8], np.float32)
    s_idx, s_val = np.array([5, 300], np.int32), np.array([0.6, -0.8], np.float32)
    snd = 1.5 * float(np.float32(0.6)) + 3.0 * float(np.float32(-0.8))
    assert head.z(emb, meta, idx, val, s_idx, s_val) == pytest.approx(head.z(emb, meta, idx, val, EMPTY_IDX, EMPTY_VAL) + snd)
    assert head.z_fallback(meta, idx, val, s_idx, s_val) == pytest.approx(
        head.z_fallback(meta, idx, val, EMPTY_IDX, EMPTY_VAL) + snd)
    # The same bucket index means different weights in the two sparse vectors.
    assert head.z(None, meta, s_idx, s_val, EMPTY_IDX, EMPTY_VAL) != head.z(None, meta, EMPTY_IDX, EMPTY_VAL, s_idx, s_val)


def test_z_adds_the_sender_weight_and_the_fallback_adds_it_unscaled():
    head = replace(small_head(), w_sender={"ICICIT": 0.75})
    rng = np.random.default_rng(7)
    emb = rng.normal(0, 1, EMBED_DIM).astype(np.float32)
    meta = rng.uniform(0, 1, N_META).astype(np.float32)
    idx, val = np.array([5, 9], np.int32), np.array([0.6, 0.8], np.float32)
    for z in (lambda sid: head.z(emb, meta, idx, val, EMPTY_IDX, EMPTY_VAL, sid),
              lambda sid: head.z_fallback(meta, idx, val, EMPTY_IDX, EMPTY_VAL, sid)):
        assert z("ICICIT") == pytest.approx(z(None) + 0.75)
        assert z("HDFCBK") == z(None)


def test_head_round_trips_w_snd(tmp_path):
    head = small_head()
    head.save(tmp_path / "head.bin")
    back = Head.load(tmp_path / "head.bin")
    assert np.array_equal(back.w_snd, head.w_snd) and np.array_equal(back.w_hash, head.w_hash)
    with pytest.raises(ValueError):  # sender weights are personal: the base-head file has none
        replace(head, w_sender={"ICICIT": 0.5}).save(tmp_path / "personal.bin")


def example(rng, label, snd_idx, snd_val, key, hash_idx=None):
    hash_idx = np.array([5, 9, 40] if hash_idx is None else hash_idx, np.int32)
    v = rng.uniform(0.2, 1.0, hash_idx.size)
    emb = rng.normal(0, 1, EMBED_DIM)
    return Example((emb / np.linalg.norm(emb)).astype(np.float32), rng.uniform(0, 1, N_META).astype(np.float32),
                   hash_idx, (v / np.linalg.norm(v)).astype(np.float32), np.asarray(snd_idx, np.int32),
                   np.asarray(snd_val, np.float32), label, key=key)


def test_personalize_learns_the_snd_block_only_where_examples_have_a_sender():
    head = small_head()
    rng = np.random.default_rng(2)
    examples = [example(rng, 0, [5, 300], [0.6, 0.8], 1), example(rng, 1, [], [], 2), example(rng, 0, [7], [1.0], 3)]
    weights = example_weights(examples, Weighting(cluster_cos=2.0))
    out = personalize(head, examples, weights, Priors(embed=FROZEN, meta=FROZEN, hash=1.0, snd=0.25), TARGETS, CAP)
    changed = np.flatnonzero(out.w_snd != head.w_snd)
    assert set(changed.tolist()) <= {5, 7, 300} and changed.size > 0
    assert out.w_snd[300] < head.w_snd[300]  # a ham example pulls its SND weights down
    assert np.array_equal(out.w_embed, head.w_embed) and np.array_equal(out.w_meta, head.w_meta)
    z0 = [head.z(e.emb, e.meta, e.idx, e.val, e.snd_idx, e.snd_val) for e in examples]
    z1 = [out.z(e.emb, e.meta, e.idx, e.val, e.snd_idx, e.snd_val) for e in examples]
    assert z1[0] < z0[0] and z1[2] < z0[2]


def test_snd_and_hash_blocks_are_separate_with_their_own_priors():
    head = replace(empty_head(), bias=0.0)
    rng = np.random.default_rng(4)
    # One example whose n-gram and SND vectors are the same single bucket: at the optimum λ·Δw equals the same
    # gradient for both blocks, so the steps are inversely proportional to the priors.
    e = example(rng, 1, [123], [1.0], 1, hash_idx=[123])
    out = personalize(head, [e], np.ones(1), Priors(embed=FROZEN, meta=FROZEN, hash=1.0, snd=4.0), TARGETS, CAP)
    dh, ds = float(out.w_hash[123]), float(out.w_snd[123])
    assert dh > 0 and ds > 0
    assert dh * 1.0 == pytest.approx(ds * 4.0, rel=1e-5)


def test_frozen_snd_prior_pins_the_block_and_sender_types_never_move():
    head = small_head()
    rng = np.random.default_rng(5)
    examples = [example(rng, i % 2, [5, 7, 300], [0.5, 0.5, 0.7071], i) for i in range(6)]
    weights = example_weights(examples, Weighting(cluster_cos=2.0))
    out = personalize(head, examples, weights, Priors(snd=FROZEN), TARGETS, CAP)
    assert np.array_equal(out.w_snd, head.w_snd)
    assert np.array_equal(out.w_meta[SENDER_SLICE], head.w_meta[SENDER_SLICE])
    assert not np.array_equal(out.w_hash, head.w_hash)


def test_each_mark_is_trained_against_its_cutoff():
    # A message the base model already scores at p ≈ 0.95 is nearly right for plain logistic loss (target 0), so a spam
    # mark leaves it below a cutoff of 4; trained against that cutoff, the same mark carries it past.
    head = replace(empty_head(), bias=3.0)
    rng = np.random.default_rng(6)
    priors = Priors(embed=FROZEN, meta=FROZEN, hash=0.5, snd=0.5)

    def z_after(e: Example, targets: Targets) -> float:
        out = personalize(head, [e], np.ones(1), priors, targets, CAP)
        return out.z(e.emb, e.meta, e.idx, e.val, e.snd_idx, e.snd_val)

    spam = example(rng, 1, [42], [1.0], 1, hash_idx=[42])
    assert z_after(spam, Targets(spam=0.0, ham=0.0)) < 4.0 < z_after(spam, TARGETS)
    # A not-spam mark is measured against the ham target: a lower one pushes its message further down.
    ham = example(rng, 0, [42], [1.0], 2, hash_idx=[42])
    assert z_after(ham, Targets(spam=4.0, ham=-2.0)) < z_after(ham, TARGETS)


def from_sender(rng, label, sid, hash_idx, key):
    return replace(example(rng, label, [], [], key, hash_idx=hash_idx), sid=sid)


def test_each_sender_learns_one_weight_from_its_own_marks_in_both_directions():
    head = replace(empty_head(), bias=0.0)
    rng = np.random.default_rng(8)
    priors = Priors(embed=FROZEN, meta=FROZEN, hash=1.0, snd=0.25, sender=8.0)  # strong enough to stay under the cap
    examples = [from_sender(rng, 1, "PROMOX", [11], 1), from_sender(rng, 1, "PROMOX", [12], 2),
                from_sender(rng, 0, "BANKX", [13], 3), from_sender(rng, 1, None, [14], 4)]
    out = personalize(head, examples, np.ones(4), priors, TARGETS, CAP)
    assert set(out.w_sender) == {"PROMOX", "BANKX"}  # a mark without a sender adds none
    assert 0 < out.w_sender["PROMOX"] < CAP and -CAP < out.w_sender["BANKX"] < 0
    # The weight is the sender's alone: any message from it moves by exactly that much, other senders' don't move.
    other = from_sender(rng, 0, None, [99], 9)
    z = lambda h, sid: h.z(other.emb, other.meta, other.idx, other.val, EMPTY_IDX, EMPTY_VAL, sid)  # noqa: E731
    assert z(out, "PROMOX") - z(out, None) == pytest.approx(out.w_sender["PROMOX"])
    assert z(out, "SOMEONE") == z(out, None) == z(head, None)
    # A not-spam mark on another of its messages pulls the sender's weight back.
    mixed = personalize(head, examples + [from_sender(rng, 0, "PROMOX", [15], 5)], np.ones(5), priors, TARGETS, CAP)
    assert mixed.w_sender["PROMOX"] < out.w_sender["PROMOX"]


def test_the_cap_bounds_a_sender_however_many_marks_it_has():
    head = replace(empty_head(), bias=-3.0)
    rng = np.random.default_rng(9)
    priors = Priors(embed=FROZEN, meta=FROZEN, hash=1.0, snd=0.25, sender=0.1)
    examples = [from_sender(rng, 1, "PROMOX", [100 + i], i) for i in range(30)]
    capped = personalize(head, examples, np.ones(30), priors, TARGETS, CAP)
    assert capped.w_sender["PROMOX"] == pytest.approx(CAP)
    assert personalize(head, examples, np.ones(30), priors, TARGETS, 100.0).w_sender["PROMOX"] > CAP + 0.5
    # The wording takes what the capped sender can't: each mark still moves toward its cutoff.
    assert all(capped.w_hash[100 + i] > 0 for i in range(30))


def test_a_frozen_sender_prior_learns_no_sender_weights():
    head = replace(empty_head(), bias=0.0)
    rng = np.random.default_rng(10)
    examples = [from_sender(rng, i % 2, "PROMOX", [20 + i], i) for i in range(4)]
    out = personalize(head, examples, np.ones(4), Priors(embed=FROZEN, meta=FROZEN, hash=1.0, snd=0.25, sender=FROZEN),
                      TARGETS, CAP)
    assert out.w_sender == {}


def test_an_offset_moves_the_logit_a_mark_is_trained_from():
    # An out-of-fold replay trains against its own base logits: an offset acts like a different base bias.
    head = replace(empty_head(), bias=1.0)
    rng = np.random.default_rng(11)
    priors = Priors(embed=FROZEN, meta=FROZEN, hash=0.5, snd=0.5)
    e = from_sender(rng, 1, "PROMOX", [42], 1)
    shifted = personalize(head, [replace(e, offset=2.0)], np.ones(1), priors, TARGETS, CAP)
    biased = personalize(replace(head, bias=3.0), [e], np.ones(1), priors, TARGETS, CAP)
    assert shifted.w_hash[42] == pytest.approx(biased.w_hash[42], rel=1e-6)
    assert shifted.w_sender["PROMOX"] == pytest.approx(biased.w_sender["PROMOX"], rel=1e-6)
    assert 0 < shifted.w_hash[42] < personalize(head, [e], np.ones(1), priors, TARGETS, CAP).w_hash[42]
