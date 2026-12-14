"""Where a shape embedding is trained, and as what (Gate 11a).

Objects come from ``GpuAugment(render=False)``: ``points [P, 6]`` = ``(b, z, y, x, class, d_vox)`` and
``segments [M, 9]`` = ``(b, z0, y0, x0, z1, y1, x1, class, d_vox)``, in voxels of the ``n^3`` crop.
Positions are ``(b, z, y, x)`` in the same voxels. The embedding grid has ``n / stride`` voxels per axis;
grid voxel ``i`` is centred at ``stride * i + (stride - 1) / 2``.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

IGNORE, RING, BACKGROUND, STRUCTURE = 0, 1, 2, 3
CORE, OUTER = 0.5, 1.2  # radii: ignored core, outer edge of the ring and of the zone around excluded objects


def positive_anchors(points: torch.Tensor, n: int, usable: torch.Tensor, r_pos_frac: float, max_per_class: int,
                     generator: Optional[torch.Generator] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(positions [N, 4], class [N])`` of the particles of usable classes (``usable [B, C]``) at least
    ``min(d / 2, n / 4)`` voxels inside the crop; a random subset of ``max_per_class`` per class. With a
    (CPU) ``generator`` each position moves uniformly within ``max(1, r_pos_frac * d)`` voxels."""
    b, c = points[:, 0].long(), points[:, 4].long()
    d = points[:, 5]
    margin = (d / 2).clamp_max(n / 4)[:, None]
    ok = usable.to(points.device)[b, c] & ((points[:, 1:4] >= margin) & (points[:, 1:4] <= n - 1 - margin)).all(1)
    p = points[ok]
    if len(p):
        # random rank of every particle within its class
        perm = torch.randperm(len(p), generator=generator).to(p.device) if generator is not None else \
            torch.arange(len(p), device=p.device)
        cls = p[perm, 4].long()
        order = torch.argsort(cls, stable=True)
        s = cls[order]
        first = torch.searchsorted(s, s, right=False)
        keep = perm[order[torch.arange(len(s), device=p.device) - first < int(max_per_class)]]
        p = p[keep.sort().values]
    pos = p[:, :4].clone()
    if generator is not None and len(p):
        step = F.normalize(torch.randn(len(p), 3, generator=generator), dim=1) * torch.rand(len(p), 1, generator=generator) ** (1 / 3)
        pos[:, 1:] += step.to(p) * (r_pos_frac * p[:, 5:6]).clamp_min(1.0)
    return pos, p[:, 4].long()


def _segment_distance(g: torch.Tensor, a: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
    """``[V, M]`` distances of the points ``g [V, 3]`` to the segments ``a -> e`` (``[M, 3]``)."""
    u = e - a
    t = ((g[:, None] - a[None]) * u[None]).sum(-1) / (u ** 2).sum(-1).clamp_min(1e-6)
    return (g[:, None] - (a[None] + t.clamp(0, 1)[..., None] * u[None])).norm(dim=-1)


@torch.no_grad()
def negative_map(points: torch.Tensor, segments: Optional[torch.Tensor], excluded: torch.Tensor, n: int,
                 stride: int = 2, negative_mask: Optional[torch.Tensor] = None, block: int = 64) -> torch.Tensor:
    """int8 ``[B, m, m, m]`` (``m = n / stride``): which grid voxels can be negatives, and of which kind.

    Later rules win: ``BACKGROUND``; ``STRUCTURE`` in ``negative_mask [B, 1, n, n, n]`` or within a filament
    radius; ``RING`` from 0.5 to 1.2 radii of a particle; ``IGNORE`` within 0.5 radii of a particle, and
    within 1.2 radii of any object of an ``excluded [B, C]`` class (held out or not available)."""
    B, m = len(excluded), n // stride
    device = points.device
    excluded = excluded.to(device)
    ax = stride * torch.arange(m, device=device, dtype=torch.float32) + (stride - 1) / 2.0
    grid = torch.stack(torch.meshgrid(ax, ax, ax, indexing="ij"), dim=-1).reshape(-1, 3)
    out = torch.full((B, m ** 3), BACKGROUND, dtype=torch.int8, device=device)
    if negative_mask is not None:
        out[F.max_pool3d(negative_mask.to(device).float(), stride).reshape(B, -1) > 0] = STRUCTURE
    for b in range(B):
        ring, ignore = (torch.zeros(m ** 3, dtype=torch.bool, device=device) for _ in range(2))
        if segments is not None and len(segments):
            for s in segments[segments[:, 0] == b].float().split(block):
                rel = _segment_distance(grid, s[:, 1:4], s[:, 4:7]) / (s[:, 8] / 2)
                ex = excluded[b, s[:, 7].long()]
                out[b][((rel <= 1.0) & ~ex).any(1)] = STRUCTURE
                ignore |= ((rel <= OUTER) & ex).any(1)
        for p in points[points[:, 0] == b].float().split(block):
            rel = (grid[:, None] - p[None, :, 1:4]).norm(dim=-1) / (p[:, 5] / 2)
            near = rel <= OUTER
            ring |= near.any(1)
            ignore |= ((rel < CORE) | (near & excluded[b, p[:, 4].long()])).any(1)
        out[b][ring] = RING
        out[b][ignore] = IGNORE
    return out.reshape(B, m, m, m)


def sample_negatives(neg_map: torch.Tensor, counts: Dict[int, int], stride: int = 2,
                     generator: Optional[torch.Generator] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(positions [N, 4], kind [N])``: up to ``counts[kind]`` random grid voxels of each kind."""
    pos, kinds = [], []
    for kind, k in counts.items():
        idx = (neg_map == int(kind)).nonzero()
        if int(k) <= 0 or not len(idx):
            continue
        idx = idx[torch.randperm(len(idx), generator=generator)[:int(k)].to(idx.device)].float()
        idx[:, 1:] = idx[:, 1:] * stride + (stride - 1) / 2.0
        pos.append(idx)
        kinds.append(torch.full((len(idx),), int(kind), dtype=torch.long, device=neg_map.device))
    if not pos:
        return torch.zeros(0, 4, device=neg_map.device), torch.zeros(0, dtype=torch.long, device=neg_map.device)
    return torch.cat(pos), torch.cat(kinds)


def species_centroids(embeddings: torch.Tensor, labels: torch.Tensor, n_classes: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(unit centroids [K, E], class [K])`` of the classes that have embeddings (label -1 is skipped)."""
    ok = labels >= 0
    e, c = F.normalize(embeddings[ok].float(), dim=1), labels[ok].long()
    total = e.new_zeros(n_classes, e.shape[1]).index_add_(0, c, e)
    present = torch.bincount(c, minlength=n_classes).nonzero()[:, 0]
    return F.normalize(total[present], dim=1), present


def species_similarity(z: torch.Tensor, pos: torch.Tensor, points: torch.Tensor, centroids: torch.Tensor,
                       classes: torch.Tensor) -> torch.Tensor:
    """``[N]``: the highest cosine of each embedding ``z [N, E]`` at ``pos [N, 4]`` to a species centroid. The species
    of the objects within 1.2 radii of the position do not count: next to a particle, looking like it is expected."""
    s = F.normalize(z.float(), dim=1) @ centroids.T
    if len(points) and len(pos):
        points = points.to(pos)
        d = torch.cdist(pos[:, 1:], points[:, 1:4], compute_mode="donot_use_mm_for_euclid_dist")
        near = (pos[:, :1] == points[None, :, 0]) & (d <= OUTER * points[None, :, 5] / 2)
        own = (near.float() @ (points[:, 4].long()[:, None] == classes[None].to(points.device)).float()) > 0
        s = s.masked_fill(own.to(s.device), -1.0)
    return s.max(1).values


def hard_negative_subset(kind: torch.Tensor, score: torch.Tensor, counts: Dict[int, int]) -> torch.Tensor:
    """Indices of at most ``counts[kind]`` candidates per kind: the better half by ``score``, the rest in the
    (random) order of the candidates."""
    keep = []
    for k, n in counts.items():
        idx = (kind == int(k)).nonzero()[:, 0]
        if int(n) <= 0 or not len(idx):
            continue
        n = min(int(n), len(idx))
        hard = score[idx].topk((n + 1) // 2).indices
        rest = torch.ones(len(idx), dtype=torch.bool, device=idx.device)
        rest[hard] = False
        keep.append(torch.cat([idx[hard], idx[rest][:n - len(hard)]]))
    return torch.cat(keep) if keep else torch.zeros(0, dtype=torch.long, device=kind.device)


def sample_embeddings(emb_map: torch.Tensor, pos: torch.Tensor, n: int) -> torch.Tensor:
    """``[N, E]`` trilinear values (not normalised) of ``emb_map [B, E, m, m, m]`` at ``pos [N, 4]``."""
    m = emb_map.shape[-1]
    stride = n / m
    pos = pos.to(emb_map.device)
    b = pos[:, 0].long()
    g = ((pos[:, 1:] - (stride - 1) / 2.0) / stride).clamp(0, m - 1)
    lo = g.floor().long().clamp_max(m - 2)
    f = (g - lo).to(emb_map.dtype)
    out = emb_map.new_zeros(len(pos), emb_map.shape[1])
    for corner in range(8):
        o = torch.tensor([(corner >> a) & 1 for a in range(3)], device=pos.device)
        w = torch.where(o.bool(), f, 1 - f).prod(1, keepdim=True)
        i = lo + o
        out = out + w * emb_map[b, :, i[:, 0], i[:, 1], i[:, 2]]
    return out
