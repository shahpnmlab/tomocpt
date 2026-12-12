import copy
import math

import numpy as np
import pytest
import torch

from gate11 import g11_helpers as H
from utils.tiny import applied_main_config


@pytest.fixture(scope="module")
def chunks(tmp_path_factory):
    root = tmp_path_factory.mktemp("g11b")
    return root, H.write_layout(root / "chunks")


def _model(tmp_path, held, **embedding):
    from tomocpt.networks.embeddingModel import EmbeddingPretrainModel

    cfg = H.config(tmp_path, held)
    for k, v in embedding.items():
        setattr(cfg.train.embedding, k, v)
    with applied_main_config(cfg):
        torch.manual_seed(0)
        return EmbeddingPretrainModel(lr=1e-3)


POINTS = [[0, 30, 30, 30, 1, 12], [0, 12, 50, 50, 2, 16], [1, 32, 20, 40, 1, 12], [1, 50, 50, 20, 2, 16],
          [0, 50, 14, 14, H.HELDOUT, 12], [1, 14, 48, 48, 0, 8], [0, 34, 10, 50, 0, 8]]


# ------------------------------------------------------------------ C10, C13: supcon
def test_G11_C10_supcon_defaults_unchanged_and_C13_weights():
    import torch.nn.functional as F

    from tomocpt.training.discriminative import supcon_loss

    g = torch.Generator().manual_seed(0)
    e, be = torch.randn(14, 8, generator=g), torch.randn(9, 8, generator=g)
    lab = torch.tensor([0, 0, 1, 1, 1, 2, 3, 3] + [-1] * 6)
    bl = torch.tensor([0, 1, 2, 2, 3, 3, 0, 1, 4])

    def ref(w, per_class):
        z, a = F.normalize(e, dim=1), F.normalize(torch.cat([e, be]), dim=1)
        al = torch.cat([lab, bl])
        ww = torch.cat([w, torch.ones(9)])
        out = {}
        for i in range(8):
            s = torch.exp(z[i] @ a.T / 0.1) * ww
            s[i] = 0
            pos = [j for j in range(len(al)) if j != i and al[j] == lab[i]]
            if pos:
                out.setdefault(int(lab[i]), []).append(
                    -np.mean([math.log(math.exp(float(z[i] @ a[j]) / 0.1) / float(s.sum())) for j in pos]))
        return np.mean([np.mean(v) for v in out.values()]) if per_class else np.mean(sum(out.values(), []))

    one = torch.ones(14)
    assert float(supcon_loss(e, lab, be, bl)) == pytest.approx(ref(one, False), abs=1e-4)
    assert torch.equal(supcon_loss(e, lab, be, bl), supcon_loss(e, lab, be, bl, weights=None, per_class=False))
    w = one.clone()
    w[10] = 2.0
    w[11] = 0.0
    assert float(supcon_loss(e, lab, be, bl, weights=w)) == pytest.approx(ref(w, False), abs=1e-4)
    assert float(supcon_loss(e, lab, be, bl, weights=w, per_class=True)) == pytest.approx(ref(w, True), abs=1e-4)
    keep = [i for i in range(14) if i != 11] + [10]
    assert float(supcon_loss(e, lab, be, bl, weights=w)) == pytest.approx(float(supcon_loss(e[keep], lab[keep], be, bl)), abs=1e-4)


def test_G11_C10_default_mode():
    from tomocpt.mainConfig import MainConfig

    cfg = MainConfig()
    assert cfg.train.mode == "picking" and cfg.train.embedding.heldout_species is None


# ------------------------------------------------------------------ C11: DDP
@pytest.mark.parametrize("points", [POINTS, np.zeros((0, 6))])
def test_G11_C11_every_parameter_gets_a_gradient(tmp_path, chunks, points):
    m = _model(tmp_path, chunks[1])
    b = H.batch(points)
    loss = m.compute(b, torch.Generator().manual_seed(0))["loss"]
    assert torch.isfinite(loss)
    loss.backward()
    missing = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing
    if len(points):
        assert float(m.model.swinViT.patch_embed.proj.weight.grad.abs().sum()) > 0
        assert float(m.contrastive_head.proj.weight.grad.abs().sum()) > 0
        assert float(m.model.out.conv.conv.weight.grad.abs().sum()) > 0


# ------------------------------------------------------------------ C12: held-out objects
def test_G11_C12_no_gradient_inside_held_out_objects(tmp_path, chunks):
    m = _model(tmp_path, chunks[1], ring_negatives=10 ** 6, background_negatives=10 ** 6)
    assert m.heldout.tolist() == [i == H.HELDOUT for i in range(H.C)]
    pts = np.array([[0, 32, 32, 32, H.HELDOUT, 24], [0, 12, 12, 12, 1, 12], [0, 52, 50, 12, 1, 12], [1, 30, 30, 30, 2, 16],
                    [1, 12, 52, 52, 2, 16]], np.float32)
    b = H.batch(pts)
    g = torch.Generator().manual_seed(0)
    emb = torch.randn(2, 64, 32, 32, 32, generator=g).requires_grad_(True)
    logits = torch.randn(2, 1, 64, 64, 64, generator=g).requires_grad_(True)
    out = m.embedding_losses(emb, logits, b, torch.Generator().manual_seed(1))
    assert out["n_anchors"] == 4
    out["loss"].backward()

    def radius(size, stride):
        ax = stride * torch.arange(size) + (stride - 1) / 2
        return torch.stack(torch.meshgrid(ax, ax, ax, indexing="ij")).sub(32).float().norm(dim=0)

    ge = emb.grad[0].abs().sum(0)
    assert float(ge[radius(32, 2) < 11].max()) == 0 and float(ge[radius(32, 2) > 16].sum()) > 0
    gl = logits.grad[0, 0].abs()
    assert float(gl[radius(64, 1) < 10].max()) == 0 and float(gl[radius(64, 1) > 14].min()) >= 0 and float(gl.sum()) > 0


def test_G11_C12_held_out_is_not_a_proxy_class(tmp_path, chunks):
    m = _model(tmp_path, chunks[1])
    out = m.compute(H.batch(POINTS), torch.Generator().manual_seed(0))
    out["proxy"].backward()
    g = m.prototype_classifier.prototypes.grad.abs().sum(1)
    assert len(g) == 6  # five particle species (the filament is none) and the unused background row
    assert float(g[H.HELDOUT]) == 0 and float(g[-1]) == 0
    assert all(float(g[c]) > 0 for c in range(5) if c != H.HELDOUT)


# ------------------------------------------------------------------ C14: refusals
def test_G11_C14_wrong_setups_are_refused(tmp_path, chunks):
    from tomocpt.networks.embeddingModel import EmbeddingPretrainModel
    from tomocpt.training.helpers import resolve_fourier_augmentation, resolve_sampling

    for change in (lambda c: setattr(c.train, "data_pipeline_version", 1),
                   lambda c: setattr(c.train.network, "scale_conditioning", False)):
        cfg = H.config(tmp_path, chunks[1])
        change(cfg)
        with applied_main_config(cfg), pytest.raises(ValueError):
            EmbeddingPretrainModel(lr=1e-3)
    cfg = H.config(tmp_path, chunks[1])
    assert resolve_sampling(cfg.train) == "on_the_fly" and resolve_fourier_augmentation(cfg.train)
    cfg = H.config(tmp_path, tmp_path / "missing.json")
    with applied_main_config(cfg), pytest.raises(FileNotFoundError):
        EmbeddingPretrainModel(lr=1e-3)


# ------------------------------------------------------------------ C15, C16: end to end
@pytest.fixture(scope="module")
def trained(chunks, tmp_path_factory):
    """One epoch of ``train()`` on a copy-free picking store."""
    from tomocpt.training.run import train

    tmp = tmp_path_factory.mktemp("run")
    cfg = H.config(tmp, chunks[1])
    cfg.train.chunks_dir = cfg.shared.chunks_dir = chunks[0] / "chunks"
    cfg.train.training_data_dir = tmp
    with applied_main_config(cfg) as g:
        torch.manual_seed(0)
        train(g.train)
    ckpts = sorted((tmp / "model").rglob("*.ckpt"))
    assert len(ckpts) == 1
    return tmp, ckpts[0]


def test_G11_C16_checkpoint_reloads_without_the_json(tmp_path, chunks, trained):
    from tomocpt.networks.embeddingModel import EmbeddingPretrainModel

    ck = torch.load(trained[1], map_location="cpu", weights_only=False)
    assert ck["hyper_parameters"]["config"].train.mode == "embedding"
    ck["hyper_parameters"]["config"].train.embedding.heldout_species = "/gone.json"
    p = tmp_path / "moved.ckpt"
    torch.save(ck, p)
    with applied_main_config(None):
        m = EmbeddingPretrainModel.load_from_checkpoint(str(p), map_location="cpu")
    assert m.heldout.tolist() == [i == H.HELDOUT for i in range(H.C)]


def test_G11_C16_resume(tmp_path, chunks, trained):
    from tomocpt.training.run import train

    cfg = H.config(tmp_path, chunks[1])
    cfg.train.chunks_dir = cfg.shared.chunks_dir = chunks[0] / "chunks"
    cfg.train.resume_from = trained[1]
    cfg.train.n_epochs = 2
    from tomocpt.configManager.configManager import clear_cli_snapshot, set_cli_snapshot
    with applied_main_config(cfg) as g:
        set_cli_snapshot(g)
        try:
            train(g.train)
        finally:
            clear_cli_snapshot()
    ck = torch.load(sorted((tmp_path / "model").rglob("*.ckpt"))[-1], map_location="cpu", weights_only=False)
    assert ck["epoch"] == 1


@pytest.mark.parametrize("contrastive", [False, True])
def test_G11_C15_transfer_into_the_picker(tmp_path, chunks, trained, contrastive):
    from tomocpt.configManager.configManager import clear_cli_snapshot, set_cli_snapshot
    from tomocpt.networks.pickingModel import BasePickingModel
    from tomocpt.training.helpers import _create_model

    cfg = H.config(tmp_path, chunks[1], mode="picking")
    cfg.train.fine_tune_from = trained[1]
    cfg.train.discriminative.contrastive_weight = 0.1 if contrastive else 0.0
    with applied_main_config(cfg) as g:
        set_cli_snapshot(g)
        try:
            model, resume, _ = _create_model(g.train)
        finally:
            clear_cli_snapshot()
    assert type(model) is BasePickingModel and resume is None and model.hparams.config.train.mode == "picking"
    src = torch.load(trained[1], map_location="cpu", weights_only=False)["state_dict"]
    own = model.state_dict()
    for k, v in src.items():
        if k.startswith("model.out."):
            assert own[k].shape[0] == H.C and all(torch.equal(own[k][c], v[0]) for c in range(H.C))
        elif k.startswith("model."):
            assert torch.equal(own[k], v), k
        elif k.startswith("contrastive_head.") and contrastive:
            assert torch.equal(own[k], v), k
    assert not any(k.startswith(("heldout", "prototype_classifier")) for k in own)
    if contrastive:
        assert int(model.contrastive_bank.count.sum()) == 0
    mults = {g.get("lr_mult") for g in model._get_model_parameters_for_optimizer()}
    assert mults == {0.01, 0.1, 1.0}


def test_G11_C14_embedding_mode_refuses_a_foreign_source(tmp_path, chunks):
    from tomocpt.training.helpers import _create_model
    from utils.legacy import legacy_checkpoint

    cfg = H.config(tmp_path, chunks[1])
    cfg.train.fine_tune_from = str(legacy_checkpoint())
    with applied_main_config(cfg) as g, pytest.raises(ValueError):
        _create_model(g.train)


def test_G11_knn_uses_other_tomograms_only():
    from tomocpt.networks.embeddingModel import embedding_health, grouped_knn

    g = torch.Generator().manual_seed(0)
    a, b = torch.eye(8)[:2]
    e = torch.cat([a + 0.01 * torch.randn(12, 8, generator=g), b + 0.01 * torch.randn(12, 8, generator=g)])
    tomo = torch.arange(24) % 2
    lab = torch.tensor([0] * 12 + [1] * 12)
    assert grouped_knn(e, lab, tomo) == {0: 1.0, 1: 1.0}
    # the label changes between tomograms: perfect inside a tomogram, always wrong across
    assert grouped_knn(e, (lab + tomo) % 2, tomo) == {0: 0.0, 1: 0.0}
    h = embedding_health(e)
    assert 1.0 < h["rank"] < 2.5 and 0.3 < h["cos"] < 0.6
    assert embedding_health(a.repeat(10, 1))["cos"] == pytest.approx(1.0)
