"""UNet backbone with block-wise RNA FiLM conditioning."""

from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn

from src.unet import (
    AttentionBlock,
    Downsample,
    ResBlock,
    TimestepEmbedSequential,
    Upsample,
    conv_nd,
    linear,
    normalization,
    timestep_embedding,
    zero_module,
)


logger = logging.getLogger(__name__)


def _rna_adapter(rna_embed_dim: int, time_embed_dim: int) -> nn.Module:
    """A zero-initialized residual RNA adapter for one UNet block."""
    return nn.Sequential(
        nn.SiLU(),
        linear(rna_embed_dim, time_embed_dim),
        nn.SiLU(),
        zero_module(linear(time_embed_dim, time_embed_dim)),
    )


class RNAFiLMUNet(nn.Module):
    """UNet with block-specific RNA FiLM/AdaGN adapters.

    Compared with the original ``RNAConditionedUNet``, RNA is not only added once
    to the timestep embedding.  Each ResBlock receives an additional
    zero-initialized block-specific RNA residual.  When loaded from a GeneFlow
    checkpoint, the base behavior starts close to the original model, then
    fine-tuning can learn stronger RNA control in each UNet stage.
    """

    def __init__(
        self,
        in_channels: int,
        model_channels: int,
        out_channels: int,
        num_res_blocks: int,
        attention_resolutions,
        dropout: float = 0,
        channel_mult=(1, 2, 4, 8),
        conv_resample: bool = True,
        dims: int = 2,
        use_checkpoint: bool = False,
        num_heads: int = 1,
        num_head_channels: int = -1,
        num_heads_upsample: int = -1,
        use_scale_shift_norm: bool = True,
        resblock_updown: bool = False,
        use_new_attention_order: bool = False,
        rna_embed_dim: int = 128,
        rna_strength: float = 1.0,
    ):
        super().__init__()

        if num_heads_upsample == -1:
            num_heads_upsample = num_heads

        self.model_channels = model_channels
        self.time_embed_dim = self.model_channels * 4
        self.rna_strength = rna_strength
        self._feature_size = 0

        self.time_embed = nn.Sequential(
            linear(self.model_channels, self.time_embed_dim),
            nn.SiLU(),
            linear(self.time_embed_dim, self.time_embed_dim),
        )

        # Kept compatible with original checkpoint key names.
        self.rna_proj = nn.Sequential(
            linear(rna_embed_dim, self.time_embed_dim),
            nn.SiLU(),
            linear(self.time_embed_dim, self.time_embed_dim),
        )

        self.input_blocks = nn.ModuleList(
            [
                TimestepEmbedSequential(
                    conv_nd(dims, in_channels, model_channels, 3, padding=1)
                )
            ]
        )
        input_block_chans = [model_channels]
        ch = model_channels
        ds = 1

        for level, mult in enumerate(channel_mult):
            for _ in range(num_res_blocks):
                layers = [
                    ResBlock(
                        ch,
                        self.time_embed_dim,
                        dropout,
                        out_channels=int(mult * model_channels),
                        dims=dims,
                        use_checkpoint=use_checkpoint,
                        use_scale_shift_norm=use_scale_shift_norm,
                    )
                ]
                ch = int(mult * model_channels)
                if ds in attention_resolutions:
                    layers.append(
                        AttentionBlock(
                            ch,
                            use_checkpoint=use_checkpoint,
                            num_heads=num_heads,
                            num_head_channels=num_head_channels,
                            use_new_attention_order=use_new_attention_order,
                        )
                    )
                self.input_blocks.append(TimestepEmbedSequential(*layers))
                input_block_chans.append(ch)

            if level != len(channel_mult) - 1:
                out_ch = ch
                self.input_blocks.append(
                    TimestepEmbedSequential(
                        ResBlock(
                            ch,
                            self.time_embed_dim,
                            dropout,
                            out_channels=out_ch,
                            dims=dims,
                            use_checkpoint=use_checkpoint,
                            use_scale_shift_norm=use_scale_shift_norm,
                            down=True,
                        )
                        if resblock_updown
                        else Downsample(
                            ch, conv_resample, dims=dims, out_channels=out_ch
                        )
                    )
                )
                ch = out_ch
                input_block_chans.append(ch)
                ds *= 2

        self.middle_block = TimestepEmbedSequential(
            ResBlock(
                ch,
                self.time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
            AttentionBlock(
                ch,
                use_checkpoint=use_checkpoint,
                num_heads=num_heads,
                num_head_channels=num_head_channels,
                use_new_attention_order=use_new_attention_order,
            ),
            ResBlock(
                ch,
                self.time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
        )

        self.output_blocks = nn.ModuleList([])
        for level, mult in list(enumerate(channel_mult))[::-1]:
            for i in range(num_res_blocks + 1):
                ich = input_block_chans.pop()
                layers = [
                    ResBlock(
                        ch + ich,
                        self.time_embed_dim,
                        dropout,
                        out_channels=int(model_channels * mult),
                        dims=dims,
                        use_checkpoint=use_checkpoint,
                        use_scale_shift_norm=use_scale_shift_norm,
                    )
                ]
                ch = int(model_channels * mult)
                if ds in attention_resolutions:
                    layers.append(
                        AttentionBlock(
                            ch,
                            use_checkpoint=use_checkpoint,
                            num_heads=num_heads_upsample,
                            num_head_channels=num_head_channels,
                            use_new_attention_order=use_new_attention_order,
                        )
                    )
                if level and i == num_res_blocks:
                    out_ch = ch
                    layers.append(
                        ResBlock(
                            ch,
                            self.time_embed_dim,
                            dropout,
                            out_channels=out_ch,
                            dims=dims,
                            use_checkpoint=use_checkpoint,
                            use_scale_shift_norm=use_scale_shift_norm,
                            up=True,
                        )
                        if resblock_updown
                        else Upsample(ch, conv_resample, dims=dims, out_channels=out_ch)
                    )
                    ds //= 2
                self.output_blocks.append(TimestepEmbedSequential(*layers))
                self._feature_size += ch

        self.out = nn.Sequential(
            normalization(ch),
            nn.SiLU(),
            zero_module(conv_nd(dims, ch, out_channels, 3, padding=1)),
        )

        self.input_rna_adapters = nn.ModuleList(
            [_rna_adapter(rna_embed_dim, self.time_embed_dim) for _ in self.input_blocks]
        )
        self.middle_rna_adapter = _rna_adapter(rna_embed_dim, self.time_embed_dim)
        self.output_rna_adapters = nn.ModuleList(
            [_rna_adapter(rna_embed_dim, self.time_embed_dim) for _ in self.output_blocks]
        )

    def _conditioned_emb(self, t_emb, rna_emb, adapter):
        global_rna_emb = self.rna_proj(rna_emb)
        block_rna_emb = adapter(rna_emb)
        return t_emb + self.rna_strength * (global_rna_emb + block_rna_emb)

    def forward(self, x, timesteps, extra):
        if "rna_embedding" not in extra:
            raise ValueError("RNAFiLMUNet requires extra['rna_embedding']")

        rna_emb = extra["rna_embedding"]
        t_emb = self.time_embed(timestep_embedding(timesteps, self.model_channels))

        hs = []
        h = x
        for module, adapter in zip(self.input_blocks, self.input_rna_adapters):
            h = module(h, self._conditioned_emb(t_emb, rna_emb, adapter))
            hs.append(h)

        h = self.middle_block(
            h, self._conditioned_emb(t_emb, rna_emb, self.middle_rna_adapter)
        )

        for module, adapter in zip(self.output_blocks, self.output_rna_adapters):
            h = torch.cat([h, hs.pop()], dim=1)
            h = module(h, self._conditioned_emb(t_emb, rna_emb, adapter))

        h = h.type(x.dtype)
        return self.out(h)
