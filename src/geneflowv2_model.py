"""GeneFlowV2: stronger RNA-conditioned rectified-flow image generator.

This module intentionally does not modify the original GeneFlow model.  It keeps
the original RNA encoder/UNet naming where possible so checkpoints can be loaded
with ``strict=False`` and then fine-tuned with stronger RNA-conditioning losses.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn

from src.single_model import RNAEncoder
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


class RNAFiLMUNetV2(nn.Module):
    """UNet with block-specific RNA FiLM/AdaGN adapters.

    Compared with the original ``RNAConditionedUNet``, RNA is not only added once
    to the timestep embedding.  Each ResBlock receives an additional
    zero-initialized block-specific RNA residual.  When loaded from a GeneFlow
    checkpoint, the base behavior starts close to the original model, then V2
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
            raise ValueError("GeneFlowV2 requires extra['rna_embedding']")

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


class GeneFlowV2Model(nn.Module):
    """Single-cell RNA-to-H&E rectified-flow model with stronger RNA conditioning."""

    def __init__(
        self,
        rna_dim: int,
        img_channels: int = 3,
        img_size: int = 256,
        model_channels: int = 128,
        num_res_blocks: int = 2,
        attention_resolutions=(16,),
        dropout: float = 0.1,
        channel_mult=(1, 2, 2, 2),
        use_checkpoint: bool = False,
        num_heads: int = 2,
        num_head_channels: int = 16,
        use_scale_shift_norm: bool = True,
        resblock_updown: bool = True,
        use_new_attention_order: bool = True,
        concat_mask: bool = False,
        relation_rank: int = 50,
        use_gene_attention: bool = True,
        use_multi_head_attention: bool = True,
        use_feature_gating: bool = True,
        use_residual_blocks: bool = True,
        use_layer_norm: bool = True,
        use_gene_relations: bool = True,
        rna_strength: float = 1.0,
    ):
        super().__init__()
        self.rna_dim = rna_dim
        self.img_channels = img_channels
        self.img_size = img_size

        self.rna_encoder = RNAEncoder(
            input_dim=rna_dim,
            hidden_dims=[512, 256],
            output_dim=model_channels * 4,
            concat_mask=concat_mask,
            relation_rank=relation_rank,
            use_gene_attention=use_gene_attention,
            use_multi_head_attention=use_multi_head_attention,
            use_feature_gating=use_feature_gating,
            use_residual_blocks=use_residual_blocks,
            use_layer_norm=use_layer_norm,
            use_gene_relations=use_gene_relations,
        )

        self.unet = RNAFiLMUNetV2(
            in_channels=img_channels,
            model_channels=model_channels,
            out_channels=img_channels,
            num_res_blocks=num_res_blocks,
            attention_resolutions=attention_resolutions,
            dropout=dropout,
            channel_mult=channel_mult,
            use_checkpoint=use_checkpoint,
            num_heads=num_heads,
            num_head_channels=num_head_channels,
            use_scale_shift_norm=use_scale_shift_norm,
            resblock_updown=resblock_updown,
            use_new_attention_order=use_new_attention_order,
            rna_embed_dim=model_channels * 4,
            rna_strength=rna_strength,
        )

    def forward(self, x, t, gene_expr, gene_mask: Optional[torch.Tensor] = None):
        rna_embedding = self.rna_encoder(gene_expr, mask=gene_mask)
        return self.unet(x, t, extra={"rna_embedding": rna_embedding})

    def forward_with_cfg(
        self,
        x,
        t,
        gene_expr,
        gene_mask: Optional[torch.Tensor] = None,
        guidance_scale: float = 1.0,
    ):
        """Classifier-free guidance for RNA conditioning."""
        if guidance_scale == 1.0:
            return self.forward(x, t, gene_expr, gene_mask)

        v_cond = self.forward(x, t, gene_expr, gene_mask)
        null_expr = torch.zeros_like(gene_expr)
        null_mask = gene_mask
        v_uncond = self.forward(x, t, null_expr, null_mask)
        return v_uncond + guidance_scale * (v_cond - v_uncond)


def geneflowv2_config_from_args(args, rna_dim: int) -> dict:
    return {
        "rna_dim": rna_dim,
        "img_channels": args.img_channels,
        "img_size": args.img_size,
        "model_channels": args.model_channels,
        "num_res_blocks": args.num_res_blocks,
        "attention_resolutions": tuple(args.attention_resolutions),
        "dropout": args.dropout,
        "channel_mult": tuple(args.channel_mult),
        "num_heads": args.num_heads,
        "num_head_channels": args.num_head_channels,
        "use_scale_shift_norm": True,
        "resblock_updown": True,
        "use_new_attention_order": True,
        "concat_mask": args.concat_mask,
        "relation_rank": args.relation_rank,
        "use_gene_attention": not args.no_gene_attention,
        "use_multi_head_attention": not args.no_multi_head_attention,
        "use_feature_gating": not args.no_feature_gating,
        "use_residual_blocks": not args.no_residual_blocks,
        "use_layer_norm": not args.no_layer_norm,
        "use_gene_relations": not args.no_gene_relations,
        "rna_strength": args.rna_strength,
    }
