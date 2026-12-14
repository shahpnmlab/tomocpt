"""Gate 11d: hard negatives of the shape-embedding loss (``train.embedding.hard_negative_pool``)."""

import torch

from gate11 import g11_helpers as H
from gate11.test_g11b_model import POINTS, _model, chunks  # noqa: F401  (fixture)
from tomocpt.training import embedding_targets as T


def test_centroids_skip_negatives_and_absent_classes():
    e = torch.tensor([[2.0, 0], [0, 1], [0, 3], [5, 5]])
    c, cls = T.species_centroids(e, torch.tensor([3, 1, 1, -1]), 5)
    assert cls.tolist() == [1, 3]
    assert torch.allclose(c, torch.tensor([[0.0, 1], [1, 0]]))


def test_similarity_ignores_the_species_of_a_touching_object():
    centroids, classes = torch.eye(2), torch.tensor([0, 2])
    points = torch.tensor([[0, 10, 10, 10, 2, 10.0]])  # species 2, radius 5: 1.2 radii = 6 voxels
    z = torch.tensor([[0.1, 1.0]]).repeat(3, 1)
    pos = torch.tensor([[0, 10, 10, 15.0], [0, 10, 10, 17.0], [1, 10, 10, 15.0]])  # near, far, other sample
    s = T.species_similarity(z, pos, points, centroids, classes)
    u = torch.nn.functional.normalize(z[:1], dim=1)[0]
    assert torch.allclose(s, torch.stack([u[0], u[1], u[1]]))


def test_subset_takes_the_hardest_half_per_kind():
    kind = torch.tensor([T.RING] * 10 + [T.BACKGROUND] * 10 + [T.STRUCTURE])
    score = torch.arange(21).float()
    keep = T.hard_negative_subset(kind, score, {T.RING: 4, T.BACKGROUND: 3, T.STRUCTURE: 5}).tolist()
    assert keep == [9, 8, 0, 1, 19, 18, 10, 20]
    assert len(set(keep)) == len(keep)


def _losses(m, b, use_bank=True):
    g = torch.Generator().manual_seed(0)
    emb = torch.randn(2, 64, 32, 32, 32, generator=g).requires_grad_(True)
    logits = torch.zeros(2, 1, 64, 64, 64)
    return m.embedding_losses(emb, logits, b, torch.Generator().manual_seed(1), use_bank=use_bank), emb


def test_model_mines_only_with_a_filled_bank(tmp_path, chunks):  # noqa: F811
    b = H.batch(POINTS)
    plain, hard = (_model(tmp_path, chunks[1], hard_negative_pool=p) for p in (1, 8))
    assert float(_losses(plain, b)[0]["loss"]) == float(_losses(hard, b)[0]["loss"])  # empty bank: random
    seen = _losses(plain, b)[0]
    for m in (plain, hard):  # the species as this batch's anchors show them
        m.after_step(seen, 0)
    a, (h, emb) = _losses(plain, b)[0], _losses(hard, b)
    assert "neg_sim_used" not in a and float(h["neg_sim_used"]) > float(h["neg_sim_random"])
    assert float(h["supcon"]) > float(a["supcon"])
    h["loss"].backward()
    assert torch.isfinite(emb.grad).all() and float(emb.grad.abs().sum()) > 0
    # validation never mines, so its loss compares between settings
    assert float(_losses(plain, b, False)[0]["loss"]) == float(_losses(hard, b, False)[0]["loss"])


def test_default_is_random():
    from tomocpt.defaultConfigs.embedding_config import EmbeddingPretrainConfig
    assert EmbeddingPretrainConfig().hard_negative_pool == 1
