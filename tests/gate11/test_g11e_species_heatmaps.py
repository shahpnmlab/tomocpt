"""Gate 11e: per-species heatmaps in the shape-embedding pre-training (``train.embedding.species_heatmap_weight``)."""

import numpy as np
import pytest
import torch

from gate11 import g11_helpers as H
from gate11.test_g11b_model import POINTS, _model, chunks  # noqa: F401  (fixture)
from utils.tiny import applied_main_config


def test_default_is_off_and_adds_no_channel(tmp_path, chunks):  # noqa: F811
    from tomocpt.defaultConfigs.embedding_config import EmbeddingPretrainConfig

    assert EmbeddingPretrainConfig().species_heatmap_weight == 0.0
    m = _model(tmp_path, chunks[1])
    assert m.model.out.conv.conv.out_channels == 1
    assert "species" not in m.compute(H.batch(POINTS), torch.Generator().manual_seed(0))


def test_every_parameter_gets_a_gradient(tmp_path, chunks):  # noqa: F811
    m = _model(tmp_path, chunks[1], species_heatmap_weight=1.0)
    assert m.model.out.conv.conv.out_channels == 1 + H.C
    out = m.compute(H.batch(POINTS), torch.Generator().manual_seed(0))
    assert torch.isfinite(out["species"]) and float(out["species"]) > 0
    out["loss"].backward()
    assert not [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
    g = m.model.out.conv.conv.weight.grad.flatten(1).abs().sum(1)
    trained = [1 + c for c in range(H.C) if c != H.HELDOUT and c != H.C - 1]
    assert all(float(g[i]) > 0 for i in [0] + trained)
    # held-out species and the filament never enter the softmax
    assert float(g[1 + H.HELDOUT]) == 0 and float(g[H.C]) == 0


def test_no_gradient_inside_held_out_objects(tmp_path, chunks):  # noqa: F811
    m = _model(tmp_path, chunks[1], species_heatmap_weight=1.0)
    pts = np.array([[0, 32, 32, 32, H.HELDOUT, 24], [0, 12, 12, 12, 1, 12], [1, 30, 30, 30, 2, 16]], np.float32)
    b = H.batch(pts)
    logits = torch.randn(2, 1 + H.C, 64, 64, 64, generator=torch.Generator().manual_seed(0)).requires_grad_(True)
    usable = m._usable(b)
    excluded = ~b["class_available"].bool() | m.heldout
    loss = m.species_loss(logits[:, 1:], b["points"], b["segments"], usable, excluded, b["class_d_vox"])
    loss.backward()
    ax = torch.arange(64).float() - 32
    r = torch.stack(torch.meshgrid(ax, ax, ax, indexing="ij")).norm(dim=0)
    g = logits.grad[0, 1:].abs().sum(0)
    assert float(g[r < 10].max()) == 0 and float(g[r > 14].sum()) > 0
    assert float(logits.grad[:, 0].abs().sum()) == 0


def test_a_perfect_prediction_has_a_low_loss(tmp_path, chunks):  # noqa: F811
    """The species channels learn the species: logits that give the rendered target score better than flat ones."""
    from tomocpt.labels.render_torch import render_targets_torch
    from tomocpt.training.multiclass_loss import renormalise_targets

    m = _model(tmp_path, chunks[1], species_heatmap_weight=1.0)
    pts = np.array([[0, 20, 20, 20, 1, 12], [0, 44, 44, 44, 2, 16], [1, 30, 30, 30, 0, 8]], np.float32)
    b = H.batch(pts)
    p = torch.as_tensor(pts)
    y = renormalise_targets(render_targets_torch(torch.cat([p[:, 1:5], p[:, 5:6]], 1), (64,) * 3, H.C,
                                                 batch_index=p[:, 0].long(), batch_size=2))
    bg = (1 - y.sum(1, keepdim=True)).clamp_min(1e-6)
    good = torch.log(y.clamp_min(1e-6) / bg)
    usable, excluded = m._usable(b), ~b["class_available"].bool() | m.heldout
    args = (b["points"], b["segments"], usable, excluded, b["class_d_vox"])
    assert float(m.species_loss(good, *args)) < 0.1 * float(m.species_loss(torch.zeros_like(good), *args))


@pytest.fixture(scope="module")
def trained(chunks, tmp_path_factory):  # noqa: F811
    from tomocpt.training.run import train

    tmp = tmp_path_factory.mktemp("run_e")
    cfg = H.config(tmp, chunks[1])
    cfg.train.chunks_dir = cfg.shared.chunks_dir = chunks[0] / "chunks"
    cfg.train.training_data_dir = tmp
    cfg.train.embedding.species_heatmap_weight = 1.0
    with applied_main_config(cfg) as g:
        torch.manual_seed(0)
        train(g.train)
    ckpts = sorted((tmp / "model").rglob("*.ckpt"))
    assert len(ckpts) == 1
    return tmp, ckpts[0]


def test_transfer_takes_the_objectness_channel(tmp_path, chunks, trained):  # noqa: F811
    from tomocpt.configManager.configManager import clear_cli_snapshot, set_cli_snapshot
    from tomocpt.training.helpers import _create_model

    cfg = H.config(tmp_path, chunks[1], mode="picking")
    cfg.train.fine_tune_from = trained[1]
    with applied_main_config(cfg) as g:
        set_cli_snapshot(g)
        try:
            model, _, _ = _create_model(g.train)
        finally:
            clear_cli_snapshot()
    src = torch.load(trained[1], map_location="cpu", weights_only=False)["state_dict"]
    assert src["model.out.conv.conv.weight"].shape[0] == 1 + H.C
    own = model.state_dict()
    for k in ("model.out.conv.conv.weight", "model.out.conv.conv.bias"):
        assert own[k].shape[0] == H.C and all(torch.equal(own[k][c], src[k][0]) for c in range(H.C))
