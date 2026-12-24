"""Selection of embedding directions for reference picking (``benchmarks/embed_select.py``)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ep = pytest.importorskip("benchmarks.embed_probe")
es = pytest.importorskip("benchmarks.embed_select")

E = 12
ALL_ARMS = list(es.ARMS)


def _map(seed, shape=(16, 24, 24)):
    g = torch.Generator().manual_seed(seed)
    mix = torch.randn(E, E, generator=torch.Generator().manual_seed(99))
    x = mix @ torch.randn(E, int(np.prod(shape)), generator=g) + 0.5
    return F.normalize(x, dim=0).view(E, *shape).half()


class Guard(dict):
    """A cache that refuses the runs outside ``allowed``."""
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
    p.centres = {"head": {n: {c: ep.sample_at(p.cache[n][0].maps["head"], pts, "cpu").numpy() for c, pts in runs[n].coords.items()}
                          for n in names}}
    p.degraded = {n: [[{"head": _map(i + 10 * c)}] for c in (1, 2)] for i, n in enumerate(("r0", "r1"))}
    return p


def test_all_directions_give_the_head_c_cosines():
    p = _probe()
    qs, means = p.queries("head_c", ["r0", "r1"], 0)
    basis = es.fit_basis(p, "head", 0, ["r0", "r1"], ALL_ARMS, p.degraded)
    m, q = p.cache["test"][0].maps["head"], torch.stack([x for _, x in qs[0]])
    plain = (q @ es.centre(m, means[0]).flatten(1)).view(len(q), *m.shape[1:])
    y = es.rotate(m, basis.mean, basis.directions)
    assert torch.allclose(es.cosine_maps(q, y, basis, torch.arange(E), None), plain, atol=1e-5)
    for order in basis.orders.values():  # any order of all directions
        assert torch.allclose(es.cosine_maps(q, y, basis, order, None), plain, atol=1e-5)


def test_all_arm_scores_like_the_probe():
    p, splits = _probe(), [(["r0", "r1"], ["cal"], ["test"])]
    want = p.picking("head_c", splits)
    got = es.per_species(es.select_picking(p, "head_c", splits, ["variance"]), "all")
    for c in (1, 2):
        for k in ("f1", "f4", "precision", "recall"):
            assert got[c][k] == pytest.approx(want[c][20][k], abs=1e-6)


def test_directions_are_orthonormal_and_sorted():
    p = _probe()
    b = es.fit_basis(p, "head", 0, ["r0", "r1"], ["variance"])
    assert torch.allclose(b.directions.T @ b.directions, torch.eye(E), atol=1e-5)
    assert (b.eigenvalues[:-1] >= b.eigenvalues[1:]).all()
    y = es.rotate(p.cache["r0"][0].maps["head"], b.mean, b.directions)
    z = es.rotate(p.cache["r1"][0].maps["head"], b.mean, b.directions)
    var = torch.cat([y.flatten(1), z.flatten(1)], 1).var(1, unbiased=False)
    assert torch.allclose(var, b.eigenvalues, rtol=1e-3, atol=1e-6)


def test_fixed_seeds_give_identical_results():
    splits = [(["r0", "r1"], ["cal"], ["test"])]
    a, b = (es.select_picking(_probe(), "head_c", splits, ALL_ARMS) for _ in range(2))
    assert a["counts"] == b["counts"] and a["chosen"] == b["chosen"]

    class Echo:
        def features(self, x, apix):
            return {"x": x}
    aug = SimpleNamespace(**{k: getattr(__import__("tomocpt.defaultConfigs.train_config", fromlist=["x"]).AugmentationConfig(), k)
                             for k in ("missing_wedge_prob", "amplitude_prob", "sample_kernel_prob", "keep_angle_min", "keep_angle_max",
                                       "smooth_sigma_min", "smooth_sigma_max", "step_sigma_min", "step_sigma_max", "offset_min",
                                       "offset_max", "taper_width", "reclip", "clip_value", "noise_std", "use_mw_aug", "use_fourier_aug")})
    deg, x = es.DegradedEmbedder(Echo(), aug), torch.randn(2, 1, 32, 32, 32, generator=torch.Generator().manual_seed(0)) * 0.3
    state = np.random.get_state()[1].copy(), torch.get_rng_state()
    out = []
    for c in (0, 0, 1):
        with es.seeded(0, "run", 0, c):
            out.append(deg.features(x, 10.0)["x"])
    assert torch.equal(out[0], out[1])
    assert not torch.allclose(out[0], out[2], atol=1e-3) and not torch.allclose(out[0], x, atol=1e-3)
    assert np.array_equal(state[0], np.random.get_state()[1]) and torch.equal(state[1], torch.get_rng_state())
    assert aug.use_mw_aug is False  # the given settings are not changed


def test_selection_never_reads_calibration_or_test_embeddings():
    p = _probe()
    Guard.allowed = {"r0", "r1"}
    try:
        a = es.fit_basis(p, "head", 0, ["r0", "r1"], ALL_ARMS, p.degraded)
        with pytest.raises(AssertionError):
            p.cache["cal"]
    finally:
        Guard.allowed = None
    for n in ("cal", "test"):
        p.cache[n] = [p.cache[n][0]._replace(maps={"head": _map(1000)})]
    b = es.fit_basis(p, "head", 0, ["r0", "r1"], ALL_ARMS, p.degraded)
    assert all(torch.equal(a.orders[k], b.orders[k]) for k in a.orders)


def test_test_runs_do_not_choose_m():
    splits = [(["r0", "r1"], ["cal"], ["test"])]
    p, q = _probe(), _probe()
    q.cache["test"] = [q.cache["test"][0]._replace(maps={"head": _map(77)})]
    q.runs["test"] = q.runs["test"]._replace(coords={c: v[::-1] * 0.7 for c, v in q.runs["test"].coords.items()})
    assert (es.select_picking(p, "head_c", splits, ALL_ARMS)["chosen"] == es.select_picking(q, "head_c", splits, ALL_ARMS)["chosen"])


def test_choose_m_uses_the_allowed_species_only():
    f1 = {("all", 64): {1: 0.2, 2: 0.0}, ("variance", 4): {1: 0.1, 2: 0.9}, ("variance", 8): {1: 0.3, 2: 0.0},
          ("variance", 16): {1: 0.3, 2: 0.0}, ("variance", 32): {1: 0.2, 2: 0.0}}
    assert es.choose_m(f1, "variance", 64, [1]) == 16  # tie: the larger m
    assert es.choose_m(f1, "variance", 64, [1, 2]) == 4


def _spots(seed, d, shape=(32, 64, 64), n=60):
    rng = np.random.default_rng(seed)
    zz = torch.stack(torch.meshgrid(*[torch.arange(s, dtype=torch.float32) for s in shape], indexing="ij"))
    out = torch.zeros(shape)
    for p in rng.uniform(0, 1, (n, 3)) * shape:
        r2 = ((zz - torch.tensor(p, dtype=torch.float32).view(3, 1, 1, 1)) ** 2).sum(0)
        out = torch.maximum(out, torch.exp(-r2 / (2 * (d / 4) ** 2)))
    return out


def test_repeat_scale_prefers_a_repeatable_particle_field():
    d, shape = 6.0, (32, 64, 64)

    def unit(x):
        return (x - x.mean()) / x.std()

    def noise(s):
        return torch.randn(shape, generator=torch.Generator().manual_seed(s))
    gradient = unit(torch.linspace(-1, 1, shape[2]).expand(shape).clone())
    field = unit(_spots(0, d))

    def stack(copy):  # particle field, noise, smooth gradient, particle-sized field that differs between copies
        return torch.stack([field + 0.2 * noise(10 + copy), noise(20 + copy), gradient + 0.05 * noise(30 + copy), unit(_spots(40 + copy, d))])
    clean, a, b = stack(0), stack(1), stack(2)
    # per-voxel renormalisation mixes the channels; test the scores on the maps themselves
    acc = torch.stack([torch.corrcoef(torch.stack([x.flatten(), y.flatten()]))[0, 1].clamp(0, 1) for x, y in zip(a, b)])
    big = torch.cat([a, torch.full((1,) + shape, 1e3)]), torch.cat([b, torch.full((1,) + shape, 1e3)])
    rep = es.repeatability(*big, torch.zeros(5), torch.eye(5))[:4]  # a dominant constant channel: norms are nearly equal
    assert torch.allclose(rep, acc, atol=1e-2)
    frac = es.scale_fraction(clean, d, 2 * d)
    score = rep * frac
    assert score.argmax() == 0 and score[0] > 2 * score[1:].max()
    assert rep[2] > 0.9 and frac[2] < frac[0] and rep[3] < 0.3


def test_scale_fraction_of_a_plane_wave_and_diversity_order():
    x = torch.arange(64).float()
    waves = torch.stack([torch.cos(2 * np.pi * x * k / 64).expand(32, 64, 64) for k in (2, 8, 30)])
    # band 1/24 .. 1/6 cycles per voxel: only k = 8 (1/8) lies inside
    assert torch.allclose(es.scale_fraction(waves, 6.0, 12.0), torch.tensor([0.0, 1.0, 0.0]), atol=1e-4)
    even = torch.randn(4, 64, 64, generator=torch.Generator().manual_seed(0))
    bead = torch.randn(4, 64, 64, generator=torch.Generator().manual_seed(1)) * 0.02
    bead[:, 8:14, 8:14] += 5
    s = es.diversity_score(torch.stack([even, bead]))
    assert s[1] > s[0]
