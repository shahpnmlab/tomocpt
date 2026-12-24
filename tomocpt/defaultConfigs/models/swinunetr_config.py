from dataclasses import dataclass
from enum import Enum
from typing import Annotated

import typer


class Decoder2Upsampling(str, Enum):
    transposed = "transposed"
    interpolate = "interpolate"


@dataclass
class SwinUnetrConfig:
    ##### THIS IS CONFIG FOR SWINUNETR
    drop_rate: Annotated[float, typer.Option(help='SwinUNETR dropout rate')] = 0.3
    attn_drop_rate: Annotated[float, typer.Option(help='SwinUNETR attention dropout rate')] = 0.3
    dropout_path_rate: Annotated[float, typer.Option(help='SwinUNETR stochastic depth (drop path) rate')] = 0.2
    in_channels: Annotated[int, typer.Option(help='Input channels (one tomogram)')] = 1
    out_channels: Annotated[int, typer.Option(help='Output channels of a pipeline-v1 model; pipeline v2 sets one per class-table row')] = 1
    feature_size: Annotated[int, typer.Option(help='SwinUNETR width (multiple of 12); must match a checkpoint to fine-tune from')] = 12 * 3  # Should be multiple of 12
    use_v2: Annotated[bool, typer.Option(help='MONAI SwinUNETR v2 (extra residual convolution blocks in the encoder)')] = True
    use_checkpoint: Annotated[bool, typer.Option(help='Gradient checkpointing of the Swin blocks; with True it is switched off automatically when memory allows (picking on a GPU); False never checkpoints')] = True
    # Default = legacy: every existing checkpoint holds transposed-convolution weights (CLAUDE.md, invariants 1 and 2).
    decoder2_upsampling: Annotated[Decoder2Upsampling, typer.Option(help='Upsampling into decoder2, whose output gives the embeddings: transposed (MONAI; leaves a voxel checkerboard in the embeddings) or interpolate (1x1x1 convolution, then trilinear); must match a checkpoint to fine-tune from')] = Decoder2Upsampling.transposed
