"""Supervised shape-embedding pre-training (Gate 11b, ``docs/pretraining_overhaul_plan.md``).

The L2-normalised embedding at a voxel describes the object centred there. It is trained with species
labels (supervised contrastive loss with a memory bank, plus species proxies) and is judged on species
that never enter the loss. The projection has the picker's name (``contrastive_head``), so the weights
move into a picker as a plain copy (``training.helpers._fine_tune_into_v2``).
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from tomocpt.configManager.configManager import safe_getattr
from tomocpt.dataManager.instance_sampler import read_heldout
from tomocpt.labels.render_torch import render_targets_torch
from tomocpt.logger import get_logger
from tomocpt.networks.baseModel import BaseModel
from tomocpt.networks.ssl.heads import DenseProjectionHead
from tomocpt.training.discriminative import (ContrastiveMemoryBank, PrototypeClassifier, prototype_ce_loss,
                                             supcon_loss)
from tomocpt.training.embedding_targets import (BACKGROUND, IGNORE, RING, STRUCTURE, hard_negative_subset, negative_map,
                                                positive_anchors, sample_embeddings, sample_negatives,
                                                species_centroids, species_similarity)
from tomocpt.training.multiclass_loss import (HESSIAN_REFERENCE_D_VOX, auto_hessian_block, auto_loss_checkpoint,
                                             class_probabilities, multiclass_picking_loss, renormalise_targets)

logging = get_logger()


@torch.no_grad()
def grouped_knn(emb: torch.Tensor, labels: torch.Tensor, tomograms: torch.Tensor, k: int = 5,
                block: int = 2048) -> Dict[int, float]:
    """Recall per label of a cosine ``k``-NN vote whose neighbours come from other tomograms only.
    Entries without any neighbour in another tomogram are left out."""
    if not len(emb):
        return {}
    z = F.normalize(emb.float(), dim=1)
    labels, tomograms = labels.to(z.device).long(), tomograms.to(z.device).long()
    n_labels, hits = int(labels.max()) + 1, []
    for i in range(0, len(z), block):
        s = (z[i:i + block] @ z.T).masked_fill(tomograms[i:i + block, None] == tomograms[None], float("-inf"))
        top, idx = s.topk(min(k, len(z)), dim=1)
        found = torch.isfinite(top)
        # one vote each; the similarity only breaks ties
        vote = torch.where(found, 1.0 + 1e-3 * top, torch.zeros_like(top))
        pred = torch.zeros(len(s), n_labels, device=z.device).scatter_add_(1, labels[idx], vote).argmax(1)
        hits.append(torch.where(found.any(1), (pred == labels[i:i + block]).float(), torch.full_like(top[:, 0], float("nan"))))
    hits = torch.cat(hits)
    out = {}
    for c in labels.unique().tolist():
        h = hits[(labels == c) & ~torch.isnan(hits)]
        if len(h):
            out[c] = float(h.mean())
    return out


@torch.no_grad()
def embedding_health(emb: torch.Tensor) -> Dict[str, float]:
    """Collapse monitors of the normalised embeddings ``[N, E]``: ``std`` (mean over dimensions), ``rank``
    (exponential of the entropy of the covariance spectrum) and ``cos`` (mean off-diagonal cosine)."""
    z = F.normalize(emb.float(), dim=1)
    n = len(z)
    if n < 2:
        return {"std": 0.0, "rank": 0.0, "cos": 1.0}
    c = z - z.mean(0)
    ev = torch.linalg.eigvalsh((c.T @ c / n).double()).clamp_min(0)
    p = ev / ev.sum().clamp_min(1e-12)
    rank = float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum())) if float(ev.sum()) > 1e-10 else 0.0
    cos = float((z.sum(0).pow(2).sum() - n) / (n * (n - 1)))
    return {"std": float(z.std(0).mean()), "rank": rank, "cos": cos}


class EmbeddingPretrainModel(BaseModel):
    """Scale-conditioned SwinUNETR (one objectness channel) with a dense shape embedding on ``decoder2``."""

    def __init__(self, lr=None, config=None, constants_dict=None, train_continue=None):
        restoring = config is not None
        super().__init__(lr=lr, config=config, constants_dict=constants_dict, train_continue=train_continue)
        if not self.is_pipeline_v2():
            raise ValueError("train.mode=embedding needs train.data_pipeline_version=2")
        if not self.scale_conditioning():
            raise ValueError("train.mode=embedding needs train.network.scale_conditioning=true")
        from tomocpt.labels.multiclass import FILAMENT

        table = self.class_table()
        # Channel 0: objectness. With species heatmaps, channel 1 + c is class-table row c.
        self.species_heatmaps = float(self._emb("species_heatmap_weight") or 0.0) > 0
        out_channels = 1 + len(table) if self.species_heatmaps else 1
        self.model_name, self.model = self.build_model(require_labels=True, out_channels=out_channels)
        dim = int(self._emb("embed_dim"))
        self.contrastive_head = DenseProjectionHead(self.model.out.conv.conv.in_channels, dim)
        self.contrastive_bank = ContrastiveMemoryBank(len(table), int(self._emb("bank_size")), dim,
                                                      max_age=int(self._emb("bank_max_age") or 0))
        particle = np.array([str(getattr(r.kind, "value", r.kind)) != FILAMENT for r in table])
        try:
            heldout = read_heldout(self._emb("heldout_species"), table)
        except FileNotFoundError:
            if not restoring:
                raise
            # The checkpoint's own ``heldout`` buffer is loaded next.
            heldout = np.zeros(len(table), dtype=bool)
            logging.info(f"{self._emb('heldout_species')} not found: held-out species come from the checkpoint.")
        self.register_buffer("heldout", torch.as_tensor(heldout))
        self.register_buffer("particle", torch.as_tensor(particle), persistent=False)
        # The proxies cover every particle species, so a checkpoint loads without the held-out file;
        # held-out species are masked out of the softmax and their proxies only ever get a zero gradient.
        self.prototype_classifier = None
        if float(self._emb("proxy_weight")) > 0:
            self.prototype_classifier = PrototypeClassifier(int(particle.sum()), dim, scale=float(self._emb("proxy_scale")))
        self._val: List[tuple] = []

    def _emb(self, name):
        return safe_getattr(self.hparams.config.train.embedding, name)

    # ------------------------------------------------------------------ forward
    def forward(self, x, apix=None):
        return self.model(x, apix=apix)[0]

    def forward_embed(self, x, apix):
        """``(objectness logits [B, 1, n, n, n], embedding map [B, E, n/2, n/2, n/2])`` (float32, not normalised)."""
        logits, _, dec2 = self.model.forward_features(x, apix=apix)
        with torch.autocast(device_type=dec2.device.type, enabled=False):
            return logits.float(), self.contrastive_head(dec2.float())

    # ------------------------------------------------------------------ losses
    def _usable(self, batch) -> torch.Tensor:
        return batch["class_available"].bool() & self.particle & ~self.heldout

    def embedding_losses(self, emb_map, logits, batch, generator: Optional[torch.Generator] = None,
                         use_bank: bool = True) -> dict:
        """Loss terms of one batch. ``generator`` (CPU) jitters the anchors and draws the negatives;
        ``None`` is the validation draw: anchors at the centres and a fixed negative draw."""
        n = logits.shape[-1]
        stride = n // emb_map.shape[-1]
        points, segments = batch["points"], batch.get("segments")
        available, usable = batch["class_available"].bool(), self._usable(batch)
        excluded = ~available | self.heldout
        pos, cls = positive_anchors(points, n, usable, float(self._emb("r_pos_frac")),
                                    int(self._emb("anchors_per_class")), generator)
        neg_gen = generator if generator is not None else torch.Generator().manual_seed(0)
        neg_map = negative_map(points, segments, excluded, n, stride, batch.get("negative_mask"))
        ring_weight = float(self._emb("ring_weight"))
        counts = {RING: int(self._emb("ring_negatives")) if ring_weight > 0 else 0,
                  BACKGROUND: int(self._emb("background_negatives")), STRUCTURE: int(self._emb("structure_negatives"))}
        be, bl = self.contrastive_bank.get(self.global_step) if use_bank else (None, None)
        pool = int(self._emb("hard_negative_pool"))
        # Hard negatives need the species seen so far (the bank); validation always draws at random.
        mine = pool > 1 and bl is not None and len(bl) > 0
        neg, kind = sample_negatives(neg_map, {k: v * pool for k, v in counts.items()} if mine else counts, stride, neg_gen)
        hardness = None
        if mine and len(neg):
            with torch.no_grad(), torch.autocast(device_type=emb_map.device.type, enabled=False):
                centroids, classes = species_centroids(be, bl, len(self.heldout))
                score = species_similarity(sample_embeddings(emb_map.detach().float(), neg, n), neg, points, centroids, classes)
                keep = hard_negative_subset(kind, score, counts)
            neg, kind, hardness = neg[keep], kind[keep], (score.mean(), score[keep].mean())

        with torch.autocast(device_type=emb_map.device.type, enabled=False):
            z = sample_embeddings(emb_map.float(), torch.cat([pos.to(neg), neg]), n)
            labels = torch.cat([cls, torch.full_like(kind, -1)])
            weights = torch.ones(len(z), device=z.device)
            weights[len(pos):][kind == RING] = ring_weight
            supcon = supcon_loss(z, labels, be, bl, temperature=float(self._emb("temperature")),
                                 weights=weights, per_class=True)
            total = weights.sum() + (0 if bl is None else len(bl)) - 1
            out = {"supcon": supcon, "chance": torch.log(total.clamp_min(2.0)).detach(), "n_anchors": len(pos),
                   "embeddings": z[:len(pos)].detach(), "labels": cls}
            if hardness is not None:
                out["neg_sim_random"], out["neg_sim_used"] = hardness
            loss = supcon
            if self.prototype_classifier is not None:
                row = torch.cumsum(self.particle.long(), 0) - 1
                allowed = torch.cat([~self.heldout[self.particle], torch.zeros(1, dtype=torch.bool, device=z.device)])
                out["proxy"] = prototype_ce_loss(self.prototype_classifier.cosine(z[:len(pos)]), row[cls],
                                                 allowed.expand(len(pos), -1), self.prototype_classifier.scale,
                                                 zero_from=self.prototype_classifier.prototypes)
                loss = loss + float(self._emb("proxy_weight")) * out["proxy"]
            out["objectness"] = self.objectness_loss(logits[:, :1], points, segments, usable, excluded, stride)
            loss = loss + float(self._emb("objectness_weight")) * out["objectness"]
            if self.species_heatmaps:
                out["species"] = self.species_loss(logits[:, 1:], points, segments, usable, excluded, batch["class_d_vox"],
                                                   stride)
                loss = loss + float(self._emb("species_heatmap_weight")) * out["species"]
            out["loss"] = loss
        return out

    def objectness_loss(self, logits, points, segments, usable, excluded, stride: int = 2):
        """The v2 picking loss of one channel that marks every trained, available particle. The prediction is
        replaced by its target inside (and just around) held-out and unavailable objects, so they do not count."""
        B, n = logits.shape[0], logits.shape[-1]
        b, c = points[:, 0].long(), points[:, 4].long()
        shown = points[usable[b, c]]
        pts = torch.cat([shown[:, 1:4], torch.zeros_like(shown[:, :1]), shown[:, 5:6]], dim=1)
        target = render_targets_torch(pts, (n, n, n), 1, batch_index=shown[:, 0].long(), batch_size=B)
        hidden = points[excluded[b, c]]
        if segments is not None and len(segments):
            segments = segments[excluded[segments[:, 0].long(), segments[:, 7].long()]]
        y_pred = torch.sigmoid(logits)
        if len(hidden) or (segments is not None and len(segments)):
            near = negative_map(hidden, segments, excluded, n, stride) == IGNORE
            near = F.interpolate(near[:, None].float(), size=(n, n, n), mode="nearest") > 0
            y_pred = torch.where(near, target, y_pred)
        # mean diameter per sample scales the Hessian term
        w = torch.zeros(B, device=logits.device).index_add_(0, shown[:, 0].long(), torch.ones_like(shown[:, 5]))
        d = torch.zeros(B, device=logits.device).index_add_(0, shown[:, 0].long(), shown[:, 5])
        d = torch.where(w > 0, d / w.clamp_min(1), torch.full_like(d, float(HESSIAN_REFERENCE_D_VOX)))
        return multiclass_picking_loss(y_pred, target, torch.ones(B, 1, dtype=torch.bool, device=logits.device),
                                       d[:, None], checkpoint=False)

    def species_loss(self, logits, points, segments, usable, excluded, d_vox, stride: int = 2):
        """The v2 picking loss of the softmax head over the trained species of each sample (``usable``), one
        channel per class-table row. Inside held-out and unavailable objects the prediction is replaced by its
        target, as in :meth:`objectness_loss`."""
        B, C, n = logits.shape[0], logits.shape[1], logits.shape[-1]
        b, c = points[:, 0].long(), points[:, 4].long()
        shown = points[usable[b, c]]
        pts = torch.cat([shown[:, 1:5], shown[:, 5:6]], dim=1)
        target = renormalise_targets(render_targets_torch(pts, (n, n, n), C, batch_index=shown[:, 0].long(), batch_size=B))
        y_pred = class_probabilities(logits, "softmax", usable)
        hidden = points[excluded[b, c]]
        if segments is not None and len(segments):
            segments = segments[excluded[segments[:, 0].long(), segments[:, 7].long()]]
        if len(hidden) or (segments is not None and len(segments)):
            near = negative_map(hidden, segments, excluded, n, stride) == IGNORE
            near = F.interpolate(near[:, None].float(), size=(n, n, n), mode="nearest") > 0
            y_pred = torch.where(near, target, y_pred)
        nvox = n ** 3
        return multiclass_picking_loss(y_pred, target, usable, d_vox.to(y_pred),
                                       checkpoint=auto_loss_checkpoint(B, C, nvox, logits.device),
                                       hessian_block=auto_hessian_block(B, nvox))

    def compute(self, batch, generator: Optional[torch.Generator] = None, use_bank: bool = True) -> dict:
        logits, emb_map = self.forward_embed(batch["input_data"], batch["apix_work"])
        return self.embedding_losses(emb_map, logits, batch, generator, use_bank)

    def after_step(self, out: dict, step: int) -> None:
        """Positive anchors of the step go to the memory bank."""
        if out["n_anchors"]:
            self.contrastive_bank.push(F.normalize(out["embeddings"], dim=1), out["labels"], step=step)

    # ------------------------------------------------------------------ validation monitors
    @torch.no_grad()
    def collect(self, batch, batch_idx: int = 0, emb_map=None) -> None:
        """Keeps the embeddings at the centres of every available particle, held-out species included."""
        if emb_map is None:
            emb_map = self.forward_embed(batch["input_data"], batch["apix_work"])[1]
        n = batch["input_data"].shape[-1]
        pos, cls = positive_anchors(batch["points"], n, batch["class_available"].bool() & self.particle,
                                    0.0, 10 ** 9, None)
        z = F.normalize(sample_embeddings(emb_map.float(), pos, n), dim=1)
        self._val.append((z, cls, batch["tomogram"][pos[:, 0].long()]))

    def validation_metrics(self) -> Dict[str, float]:
        """``knn_trained``, ``knn_heldout`` (balanced over the species) and :func:`embedding_health` of the
        collected embeddings, which are then dropped."""
        if not self._val:
            return {}
        z, cls, tomo = (torch.cat(v) for v in zip(*self._val))
        self._val.clear()
        recall = grouped_knn(z, cls, tomo)
        held = self.heldout.tolist()
        mean = lambda v: float(np.mean(v)) if v else 0.0  # noqa: E731
        return {"knn_trained": mean([r for c, r in recall.items() if not held[c]]),
                "knn_heldout": mean([r for c, r in recall.items() if held[c]]), **embedding_health(z)}

    # ------------------------------------------------------------------ Lightning
    def training_step(self, batch, batch_idx):
        out = self.compute(batch, torch.default_generator)
        self.after_step(out, self.global_step)
        bs = len(batch["input_data"])
        self.log("train_loss", out["loss"], prog_bar=True, batch_size=bs)
        self.log("train_supcon_over_chance", out["supcon"].detach() / out["chance"], prog_bar=True, batch_size=bs)
        self.log("train_anchors", float(out["n_anchors"]), batch_size=bs)
        for k in ("supcon", "proxy", "objectness", "species", "neg_sim_random", "neg_sim_used"):
            if k in out:
                self.log(f"train_{k}", out[k].detach(), batch_size=bs)
        return out["loss"]

    def on_validation_epoch_start(self):
        self._val.clear()

    def validation_step(self, batch, batch_idx):
        # No memory bank: its size changes during training, which would shift the loss between epochs.
        logits, emb_map = self.forward_embed(batch["input_data"], batch["apix_work"])
        out = self.embedding_losses(emb_map, logits, batch, None, use_bank=False)
        self.collect(batch, batch_idx, emb_map)
        kw = dict(batch_size=len(batch["input_data"]), sync_dist=True)
        self.log("val_loss", out["loss"], prog_bar=True, **kw)
        self.log("val_supcon_over_chance", out["supcon"] / out["chance"], **kw)
        for k in ("supcon", "proxy", "objectness", "species"):
            if k in out:
                self.log(f"val_{k}", out[k], **kw)
        return out["loss"]

    def on_validation_epoch_end(self):
        super().on_validation_epoch_end()
        m = self.validation_metrics()
        if not m or self.trainer.sanity_checking:
            return
        for k, name in (("knn_trained", "val_knn_trained"), ("knn_heldout", "val_knn_heldout"),
                        ("std", "val_embed_std"), ("rank", "val_embed_rank"), ("cos", "val_embed_cos")):
            self.log(name, m[k], sync_dist=True, prog_bar=k.startswith("knn"))
        if m["cos"] > 0.95 or m["rank"] < 3:
            logging.warning(f"The embedding looks collapsed: mean cosine {m['cos']:.3f}, effective rank {m['rank']:.1f}")
