"""Whitened features of the embedding probe, and the interpolating upsampling into ``decoder2`` (plan 5.9)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from gate11 import g11_helpers as H
from utils.tiny import applied_main_config

ep = pytest.importorskip("benchmarks.embed_probe")
E = 12


def _map(seed, shape=(16, 24, 24)):
    mix = torch.randn(E, E, generator=torch.Generator().manual_seed(99))
    x = mix @ torch.randn(E, int(np.prod(shape)), generator=torch.Generator().manual_seed(seed)) + 0.5
    return F.normalize(x, dim=0).view(E, *shape).half()


class Guard(dict):
    allowed = None

    def __getitem__(self, k):
        assert self.allowed is None or k in self.allowed, f"{k} was read"
        return super().__getitem__(k)


def _probe():
    species = [ep.Species(1, "small", 80.0), ep.Species(2, "big", 160.0)]
    names = ["r0", "r1", "cal", "test"]
    rng = np.random.default_rng(0)
    runs = {n: ep.Run(n, None, {c: rng.uniform(4, 28, (25, 3)) for c in (1, 2)}) for n in names}
    p = ep.Probe(species, runs, [SimpleNamespace(apix_work=10.0, assigned=[0, 1])], "cpu", 0, [1, 20], draws=2)
    p.cache = Guard({n: [ep.LevelMap(10.0, np.ones(3), np.zeros(3), {"head": _map(i), "dec2": _map(i + 50)})]
                     for i, n in enumerate(names)})
    p.centres = {b: {n: {c: ep.sample_at(p.cache[n][0].maps[b], pts, "cpu").numpy() for c, pts in runs[n].coords.items()}
                     for n in names} for b in ("head", "dec2")}
    return p


def test_whitening_scales_every_direction():
    p, refs = _probe(), ["r0", "r1"]
    c, w = p.centring("head_c", 0, refs), p.centring("head_w", 0, refs)
    x = torch.cat([c.map(p.cache[r][0].maps["head"].float()).flatten(1) for r in refs], 1)
    lam, v = torch.linalg.eigh(torch.cov(x.double(), correction=0))
    want = v @ torch.diag((lam + ep.SHRINK * lam.mean()).rsqrt()) @ v.T
    assert torch.allclose(w.white.double(), want, rtol=1e-3, atol=1e-3)
    m = p.cache["test"][0].maps["head"].float()
    got = w.map(m.clone())
    assert torch.allclose(got, F.normalize(torch.einsum("ab,bdhw->adhw", w.white, c.map(m.clone())), dim=0), atol=1e-5)
    assert torch.allclose(got[:, 3, 4, 5], w.rows(m[:, 3, 4, 5][None])[0], atol=1e-5)  # maps and single embeddings agree


def test_whitening_reads_the_reference_runs_only():
    p = _probe()
    p.cache.allowed = {"r0", "r1"}
    a = p.centring("head_w", 0, ["r0", "r1"])
    with pytest.raises(AssertionError):
        p.centring("head_w", 0, ["cal"])
    p.cache.allowed = None
    assert not torch.allclose(a.white, p.centring("head_w", 0, ["r0", "cal"]).white)  # kept apart per set of runs


def test_every_feature_runs_and_is_deterministic():
    splits = [(["r0", "r1"], ["cal"], ["test"])]
    a, b = _probe(), _probe()
    assert a.features() == list(ep.FEATURES) and set(ep.DEFAULT_FEATURES.split(",")) <= set(ep.FEATURES)
    for f in ep.FEATURES:
        assert a.picking(f, splits) == b.picking(f, splits)
    assert a.organisation("head_w", [(["r0", "r1", "cal"], ["test"])])["levels"]


def _nets():
    from tomocpt.networks.swinunetr import ScaleConditionedSwinUNETR

    kw = dict(img_size=(64, 64, 64), in_channels=1, out_channels=1, feature_size=12, use_v2=True, use_checkpoint=False)
    out = []
    for extra in ({}, {"decoder2_upsampling": "transposed"}, {"decoder2_upsampling": "interpolate"}):
        torch.manual_seed(0)
        out.append(ScaleConditionedSwinUNETR(**kw, **extra).eval())
    return out


def _by_position(x):
    """Mean of every channel at each of the 8 positions of the 2x2x2 cell."""
    return torch.stack([x[..., i::2, j::2, k::2].mean((0, 2, 3, 4)) for i in (0, 1) for j in (0, 1) for k in (0, 1)])


def test_default_upsampling_is_the_legacy_network():
    plain, transposed, _ = _nets()
    a, b = plain.state_dict(), transposed.state_dict()
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    assert "decoder2.transp_conv.conv.weight" in a
    x = torch.randn(1, 1, 64, 64, 64, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        assert torch.equal(plain(x, 10.0)[0], transposed(x, 10.0)[0])


def test_interpolation_changes_decoder2_only_and_has_no_checkerboard():
    transposed, _, interp = _nets()
    a, b = transposed.state_dict(), interp.state_dict()
    assert set(a) ^ set(b) == {"decoder2.transp_conv.conv.weight", "decoder2.transp_conv.proj.weight"}
    x = torch.randn(2, 24, 16, 16, 16, generator=torch.Generator().manual_seed(1)) + 1
    with torch.no_grad():
        up, old = interp.decoder2.transp_conv(x), transposed.decoder2.transp_conv(x)
    assert up.shape == old.shape == (2, 12, 32, 32, 32)
    spread = [(_by_position(u).std(0) / u.std((0, 2, 3, 4))).mean() for u in (up, old)]
    assert spread[0] < 0.02 and spread[1] > 0.2
    with pytest.raises(ValueError):
        type(interp)(img_size=(64, 64, 64), in_channels=1, out_channels=1, feature_size=12, decoder2_upsampling="nearest")


@pytest.fixture(scope="module")
def chunks(tmp_path_factory):
    root = tmp_path_factory.mktemp("g11g") / "chunks"
    return root, H.write_layout(root)


def _embedding_model(tmp_path, chunks, kind):
    from tomocpt.networks.embeddingModel import EmbeddingPretrainModel

    cfg = H.config(tmp_path, chunks[1])
    cfg.train.network.SwinUNETR.decoder2_upsampling = kind
    with applied_main_config(cfg) as g:
        return EmbeddingPretrainModel(lr=1e-3, config=g)


def test_embedding_model_trains_with_interpolation(tmp_path, chunks):
    model = _embedding_model(tmp_path, chunks, "interpolate")
    assert model.model.decoder2.transp_conv.proj.weight.requires_grad
    pts = [[0, 20, 20, 20, 1, 12.0], [0, 44, 44, 44, 2, 16.0], [1, 32, 32, 32, 1, 12.0], [1, 12, 44, 30, 2, 16.0]]
    model.training_step(H.batch(pts), 0).backward()
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing
    assert model.model.decoder2.transp_conv.proj.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("source, target", [("interpolate", "interpolate"), ("interpolate", "transposed"),
                                            ("transposed", "interpolate")])
def test_transfer_needs_the_same_upsampling(tmp_path, chunks, source, target):
    from tomocpt.configManager.configManager import clear_cli_snapshot, set_cli_snapshot
    from tomocpt.training.helpers import _create_model

    model = _embedding_model(tmp_path / "a", chunks, source)
    ckpt = tmp_path / "source.ckpt"
    torch.save({"state_dict": model.state_dict(), "hyper_parameters": dict(model.hparams), "pytorch-lightning_version": "2.4.0"}, ckpt)
    cfg = H.config(tmp_path / "b", chunks[1], mode="picking")
    cfg.train.network.SwinUNETR.decoder2_upsampling = target
    cfg.train.fine_tune_from = str(ckpt)
    with applied_main_config(cfg) as g:
        set_cli_snapshot(g)
        try:
            if source != target:
                with pytest.raises(ValueError, match="decoder2_upsampling=" + source):
                    _create_model(g.train)
                return
            picker = _create_model(g.train)[0]
        finally:
            clear_cli_snapshot()
    k = "decoder2.transp_conv.proj.weight"
    assert torch.equal(picker.model.state_dict()[k], model.model.state_dict()[k])
