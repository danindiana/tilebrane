"""Task-generator audits: no leakage, fresh bindings, interface invariance, oracle sanity."""
import numpy as np
import torch

from src.tasks import AmbigCfg, AssocCfg, ambig_algorithmic, ambig_batch, assoc_batch, mixing_matrix
from src.seeds import FIXTURE


def test_mixing_matrix_orthogonal_and_fixed():
    Q = mixing_matrix(32)
    np.testing.assert_allclose(Q @ Q.T, np.eye(32), atol=1e-12)
    np.testing.assert_array_equal(Q, mixing_matrix(32))


def test_assoc_query_step_has_no_label():
    tc = AssocCfg()
    x, y, meta = assoc_batch(tc, 64, np.random.default_rng(FIXTURE[0]))
    assert torch.all(x[:, -1, tc.dk : tc.dk + tc.K] == 0)  # answer is not in the query
    assert torch.all(x[:, tc.P :, tc.dk:] == 0)  # distractors carry no label either
    # fresh bindings: labels differ across episodes
    assert len({tuple(r) for r in meta["labels"]}) > 50


def test_ambig_clue_steps_carry_no_label_and_are_individually_ambiguous():
    tc = AmbigCfg(rows=3, cols=4, delay=3)
    x, y, meta = ambig_batch(tc, 128, np.random.default_rng(FIXTURE[1]))
    lab = slice(tc.da + tc.db, tc.da + tc.db + tc.K)
    assert torch.all(x[:, meta["tA"] :, lab] == 0)
    assert torch.all(x[:, meta["tA"], tc.da :] == 0)  # clue A has no b-part
    assert torch.all(x[:, meta["tB"], : tc.da] == 0)  # clue B has no a-part
    # each a-row appears `cols` times among stored items
    assert np.bincount(meta["item_a"]).tolist() == [4, 4, 4]


def test_ambig_oracles():
    tc = AmbigCfg(rows=4, cols=4, delay=2)
    x, y, meta = ambig_batch(tc, 512, np.random.default_rng(FIXTURE[2]))
    pred = ambig_algorithmic(tc, x, meta)
    assert (pred["intersection"] == y.numpy()).mean() == 1.0
    assert (pred["nearest_neighbor"] == y.numpy()).mean() == 1.0
    # forgetting clue A leaves ~1/rows item accuracy (+ label coincidences)
    assert (pred["clue_B_only"] == y.numpy()).mean() < 0.5


def test_transformed_interface_is_rotation():
    tc = AmbigCfg(interface="transformed")
    ts = AmbigCfg(interface="structured")
    xt, yt, _ = ambig_batch(tc, 8, np.random.default_rng(FIXTURE[3]))
    xs, ys, _ = ambig_batch(ts, 8, np.random.default_rng(FIXTURE[3]))
    torch.testing.assert_close(xt, xs @ torch.tensor(mixing_matrix(tc.D).T, dtype=xs.dtype))
    assert torch.equal(yt, ys)
