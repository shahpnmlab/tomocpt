import numpy as np
import pytest
import torch

from gate8 import g8c2_helpers as G8
from gate11 import g11_helpers as H

N = 64


def _objects(seed=0, B=2, per=12):
    rng = np.random.default_rng(seed)
    rows = []
    for b in range(B):
        for _ in range(per):
            c = int(rng.integers(0, 5))
            rows.append([b, *rng.uniform(-6, N + 6, 3), c, H.DIAM[c] / 10.0])
    segs = [[0, 5, 5, 5, 30, 40, 50, 5, 25.0], [1, 60, 2, 2, 20, 2, 60, 5, 25.0]]
    return torch.tensor(rows, dtype=torch.float32), torch.tensor(segs, dtype=torch.float32)


def test_G11_C1_positives_never_held_out_and_within_jitter():
    from tomocpt.training.embedding_targets import positive_anchors

    pts, _ = _objects(per=60)
    usable = torch.ones(2, H.C, dtype=torch.bool)
    usable[:, H.HELDOUT] = False
    usable[1, 2] = False
    exact, lab = positive_anchors(pts, N, usable, 0.1, 1000, None)
    assert len(exact) and H.HELDOUT not in lab.tolist() and not ((lab == 2) & (exact[:, 0] == 1)).any()
    r = pts[:, 5] / 2
    m = torch.minimum(r, torch.tensor(16.0))[:, None]
    ok = ((pts[:, 1:4] >= m) & (pts[:, 1:4] <= N - 1 - m)).all(1) & usable[pts[:, 0].long(), pts[:, 4].long()]
    assert len(exact) == int(ok.sum())
    moved, lab2 = positive_anchors(pts, N, usable, 0.1, 1000, torch.Generator().manual_seed(0))
    assert torch.equal(lab, lab2)
    dist = (moved[:, 1:] - exact[:, 1:]).norm(dim=1)
    lim = torch.tensor([max(1.0, 0.1 * H.DIAM[c] / 10.0) for c in lab.tolist()])
    assert (dist <= lim + 1e-4).all() and dist.max() > 0.3
    capped, lab3 = positive_anchors(pts, N, usable, 0.1, 3, torch.Generator().manual_seed(0))
    assert torch.bincount(lab3).max() <= 3


def _brute(pts, segs, excluded, mask=None):
    from tomocpt.training.embedding_targets import BACKGROUND, IGNORE, RING, STRUCTURE

    ax = 2 * np.arange(N // 2) + 0.5
    g = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1)
    out = np.full((len(excluded),) + g.shape[:3], BACKGROUND, np.int8)
    for b in range(len(excluded)):
        if mask is not None:
            out[b][mask[b]] = STRUCTURE
        ring, core, ign = (np.zeros(g.shape[:3], bool) for _ in range(3))
        for s in segs[segs[:, 0] == b]:
            a, e = s[1:4], s[4:7]
            t = np.clip(((g - a) @ (e - a)) / ((e - a) @ (e - a)), 0, 1)
            d = np.linalg.norm(g - (a + t[..., None] * (e - a)), axis=-1)
            if excluded[b][int(s[7])]:
                ign |= d <= 1.2 * s[8] / 2
            else:
                out[b][d <= s[8] / 2] = STRUCTURE
        for p in pts[pts[:, 0] == b]:
            d, R = np.linalg.norm(g - p[1:4], axis=-1), p[5] / 2
            if excluded[b][int(p[4])]:
                ign |= d <= 1.2 * R
            else:
                core |= d < 0.5 * R
                ring |= (d >= 0.5 * R) & (d <= 1.2 * R)
        out[b][ring] = RING
        out[b][core | ign] = IGNORE
    return out


@pytest.mark.parametrize("exclude_filament", [False, True])
def test_G11_C7_negative_map_matches_brute_force(exclude_filament):
    from tomocpt.training.embedding_targets import negative_map

    pts, segs = _objects()
    excluded = torch.zeros(2, H.C, dtype=torch.bool)
    excluded[:, H.HELDOUT] = True
    excluded[1, 5] = exclude_filament
    mask = torch.zeros(2, 1, N, N, N, dtype=torch.bool)
    mask[:, :, 40:44] = True
    got = negative_map(pts, segs, excluded, N, 2, mask).cpu().numpy()
    ref = _brute(pts.numpy(), segs.numpy(), excluded.numpy(), mask[:, 0, ::2, ::2, ::2].numpy())
    assert got.shape == ref.shape and (got != ref).mean() < 1e-4  # float32 ties at the radii
    assert set(np.unique(ref)) == {0, 1, 2, 3}


def test_G11_C1_no_negative_near_a_held_out_object():
    from tomocpt.training.embedding_targets import BACKGROUND, RING, STRUCTURE, negative_map, sample_negatives

    pts, segs = _objects(per=20)
    excluded = torch.zeros(2, H.C, dtype=torch.bool)
    excluded[:, H.HELDOUT] = True
    m = negative_map(pts, segs, excluded, N, 2, None)
    pos, kind = sample_negatives(m, {RING: 300, BACKGROUND: 300, STRUCTURE: 50}, 2, torch.Generator().manual_seed(0))
    assert (kind == RING).sum() == 300 and (kind == BACKGROUND).sum() == 300 and (kind == STRUCTURE).sum() == 50
    for p in pts[pts[:, 4] == H.HELDOUT]:
        d = (pos[pos[:, 0] == p[0], 1:] - p[1:4]).norm(dim=1)
        assert (d > 1.2 * p[5] / 2 - 1e-3).all()


def test_G11_C8_sample_embeddings_linear_ramp():
    from tomocpt.training.embedding_targets import sample_embeddings

    m = N // 2
    ax = 2.0 * torch.arange(m) + 0.5
    g = torch.stack(torch.meshgrid(ax, ax, ax, indexing="ij"))
    emb = torch.stack([g, g * 2 + 1]).requires_grad_(True)
    rng = np.random.default_rng(0)
    pos = torch.tensor(np.c_[rng.integers(0, 2, 50), rng.uniform(1, 62, (50, 3))], dtype=torch.float32)
    e = sample_embeddings(emb, pos, N)
    ref = torch.where(pos[:, :1] == 0, pos[:, 1:], pos[:, 1:] * 2 + 1)
    assert torch.allclose(e, ref, atol=1e-4)
    e.sum().backward()
    assert emb.grad is not None
    assert sample_embeddings(emb, torch.zeros(0, 4), N).shape == (0, 3)


def _augment(store, render):
    from tomocpt.dataManager.gpu_augment import GpuAugment
    from tomocpt.defaultConfigs.train_config import AugmentationConfig

    return GpuAugment([store], G8.N_CLASSES, augmentation=AugmentationConfig(elastic_weight=0.0), device="cpu",
                      train=True, render=render)


def test_G11_C6_render_false_gives_the_mapped_objects(tmp_path):
    st = G8.write_store(tmp_path)
    rng = np.random.default_rng(3)
    corners = np.array([[10, 20, 30], [32, 64, 0]])
    A = np.stack([G8.random_affine_np(rng), np.eye(3)])
    a = _augment(st, False)(G8.descriptors(corners, meta=st.meta), affine=torch.tensor(A))
    b = _augment(st, True)(G8.descriptors(corners, meta=st.meta), affine=torch.tensor(A))
    assert torch.equal(a["input_data"], b["input_data"])
    assert "target_data" not in a and "points" not in b
    for i in range(2):
        ref = G8.map_points(st.points, corners[i], A[i])
        R = ref[:, 4:5] / 2
        ref = ref[np.all((ref[:, :3] >= -R) & (ref[:, :3] < N + R), axis=1)]
        got = a["points"][a["points"][:, 0] == i].numpy()
        assert len(got) == len(ref) > 0
        assert np.allclose(got[:, 1:4], ref[:, :3], atol=1e-3) and np.allclose(got[:, 5], ref[:, 4], atol=1e-3)
        sref = G8.map_segments(st.segments, corners[i], A[i])
        for s in a["segments"][a["segments"][:, 0] == i].numpy():
            assert np.abs(sref[:, :6] - s[1:7]).max(1).min() < 1e-3


def test_G11_C6_render_false_refuses_elastic(tmp_path):
    from tomocpt.dataManager.gpu_augment import GpuAugment
    from tomocpt.defaultConfigs.train_config import AugmentationConfig

    st = G8.write_store(tmp_path)
    with pytest.raises(ValueError):
        GpuAugment([st], G8.N_CLASSES, augmentation=AugmentationConfig(), device="cpu", render=False)
