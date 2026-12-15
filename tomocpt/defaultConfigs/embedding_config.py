"""Supervised shape-embedding pre-training (Gate 11, ``docs/pretraining_overhaul_plan.md``)."""

from dataclasses import dataclass
from typing import Annotated, Optional

import typer


@dataclass
class EmbeddingPretrainConfig:
    heldout_species: Annotated[
        Optional[str], typer.Option(help='JSON file {"heldout": [class numbers]}: species never used in the loss '
                                         "(no anchor, no negative near them), kept to measure generalisation")
    ] = None
    sampling: Annotated[
        str, typer.Option(help="How training crops pick a species: 'species_uniform' or 'sqrt' (square root of its count)")
    ] = "species_uniform"
    max_instance_repeats: Annotated[
        float, typer.Option(help="An instance is drawn at most this many times per epoch on average (rare species)")
    ] = 8.0
    paired_crop_p: Annotated[
        float, typer.Option(help="Probability that a crop is followed by a second crop of the same particle "
                                 "(other offset, voxel size and augmentation)")
    ] = 0.5
    r_pos_frac: Annotated[
        float, typer.Option(help="Positive anchors lie within max(1 voxel, this fraction of the diameter) of a centre")
    ] = 0.1
    anchors_per_class: Annotated[int, typer.Option(help="Maximum positive anchors per species and batch")] = 16
    ring_negatives: Annotated[
        int, typer.Option(help="Negatives per batch from the ring around particles (0.5 to 1.2 radii off centre)")
    ] = 256
    background_negatives: Annotated[
        int, typer.Option(help="Negatives per batch far from every labelled object (needs exhaustive annotation)")
    ] = 256
    structure_negatives: Annotated[
        int, typer.Option(help="Negatives per batch on filaments and in prepData.negative_masks")
    ] = 64
    hard_negative_pool: Annotated[
        int, typer.Option(help="Hard negatives: this many random candidates are drawn per negative, and half of the "
                               "negatives are the candidates that look most like a trained species (1 = all random)")
    ] = 1
    embed_dim: Annotated[int, typer.Option(help="Size of the shape embedding (the picker's train.discriminative.embed_dim "
                                                "must be equal for the head to be transferred)")] = 64
    temperature: Annotated[float, typer.Option(help="Temperature of the supervised contrastive loss")] = 0.1
    bank_size: Annotated[int, typer.Option(help="Memory bank: positive embeddings kept per species")] = 256
    bank_max_age: Annotated[int, typer.Option(help="Memory bank: entries older than this many steps are not used (0 = no limit)")] = 2000
    ring_weight: Annotated[
        float, typer.Option(help="Weight of the ring negatives in the contrastive denominator (0 = none)")
    ] = 1.0
    proxy_weight: Annotated[float, typer.Option(help="Weight of the species-proxy cross-entropy (0 = off)")] = 0.5
    proxy_scale: Annotated[float, typer.Option(help="Scale of the cosine logits of the species proxies")] = 10.0
    objectness_weight: Annotated[
        float, typer.Option(help="Weight of the class-agnostic particle heatmap (trains the last decoder stage)")
    ] = 1.0
    species_heatmap_weight: Annotated[
        float, typer.Option(help="Weight of the per-species heatmaps: one softmax channel per trained species after the "
                                 "objectness channel, trained with the picking loss (0 = off, no extra channels)")
    ] = 0.0
    val_samples: Annotated[int, typer.Option(help="Fixed validation crops (all species, held-out ones included)")] = 2048
