"""GeneFlowV3: gene-token Transformer with spatial RNA cross-attention.

V3 is intentionally isolated from GeneFlowV2.  RNA is represented as a set of
gene identity/expression tokens, contextualized with self-attention, and passed
to the image UNet in two complementary ways:

* a pooled cell embedding provides stable global FiLM conditioning; and
* multi-scale spatial cross-attention lets every low-resolution image feature
  query the individual gene tokens directly.

No GeneFlowV2 class or checkpoint format is modified by this module.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from src.geneflowv2_model import RNAFiLMUNetV2
from src.unet import timestep_embedding


GENEFLOWV3_ARCHITECTURE = "gene_token_transformer_multiscale_cross_attention_film"


@dataclass
class RNAConditioning:
    """Conditioning tensors consumed by the V3 UNet."""

    global_embedding: torch.Tensor
    gene_tokens: torch.Tensor
    gene_token_mask: torch.Tensor
    pooling_attention: Optional[torch.Tensor] = None


class GeneTokenTransformerEncoder(nn.Module):
    """Encode one expression value per gene with true token self-attention.

    Gene order is not treated as a biological sequence: there is no positional
    encoding.  Learned gene-identity embeddings travel with expression values,
    so attention models cell-specific gene-gene relationships.  The observation
    mask distinguishes a measured zero from a gene absent from the panel.
    """

    def __init__(
        self,
        num_genes: int,
        token_dim: int = 256,
        output_dim: int = 512,
        num_layers: int = 3,
        num_heads: int = 8,
        ff_dim: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()
        if num_genes <= 0:
            raise ValueError(f"num_genes must be positive, got {num_genes}")
        if token_dim % num_heads != 0:
            raise ValueError(
                f"token_dim ({token_dim}) must be divisible by num_heads ({num_heads})"
            )

        self.num_genes = int(num_genes)
        self.token_dim = int(token_dim)
        self.output_dim = int(output_dim)
        self.num_heads = int(num_heads)

        self.gene_identity = nn.Parameter(torch.empty(num_genes, token_dim))
        self.expression_encoder = nn.Sequential(
            nn.Linear(1, token_dim // 2),
            nn.SiLU(),
            nn.Linear(token_dim // 2, token_dim),
        )
        self.observation_embedding = nn.Embedding(2, token_dim)
        self.input_norm = nn.LayerNorm(token_dim)
        self.input_dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(token_dim),
            enable_nested_tensor=False,
        )

        # Cell-specific global pooling is retained for the complementary FiLM
        # path.  Spatial cross-attention receives the full encoded token set.
        self.pool_query = nn.Parameter(torch.empty(1, 1, token_dim))
        self.pool_attention = nn.MultiheadAttention(
            embed_dim=token_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.output_projection = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, output_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(output_dim, output_dim),
            nn.LayerNorm(output_dim),
        )

        # Classifier-free guidance uses learned null states, not an all-zero
        # measured RNA profile.  One null token remains visible to every V3
        # cross-attention block when a condition is dropped.
        self.null_embedding = nn.Parameter(torch.empty(1, output_dim))
        self.null_token = nn.Parameter(torch.empty(1, 1, token_dim))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.gene_identity, std=0.02)
        nn.init.normal_(self.pool_query, std=0.02)
        nn.init.normal_(self.null_embedding, std=0.02)
        nn.init.normal_(self.null_token, std=0.02)

    def _validate_inputs(
        self,
        expression: torch.Tensor,
        gene_mask: Optional[torch.Tensor],
        condition_present: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if expression.ndim != 2 or expression.shape[1] != self.num_genes:
            raise ValueError(
                f"expression must have shape [batch, {self.num_genes}], "
                f"got {tuple(expression.shape)}"
            )
        if gene_mask is None:
            observed = torch.ones_like(expression, dtype=torch.bool)
        else:
            if gene_mask.shape != expression.shape:
                raise ValueError(
                    f"gene_mask shape {tuple(gene_mask.shape)} does not match "
                    f"expression shape {tuple(expression.shape)}"
                )
            observed = gene_mask.to(device=expression.device) > 0

        batch_size = expression.shape[0]
        if condition_present is None:
            present = torch.ones(batch_size, dtype=torch.bool, device=expression.device)
        else:
            present = condition_present.to(device=expression.device, dtype=torch.bool)
            if present.ndim == 0:
                present = present.expand(batch_size)
            if present.shape != (batch_size,):
                raise ValueError(
                    f"condition_present must have shape [{batch_size}], "
                    f"got {tuple(present.shape)}"
                )
        return observed, present

    def encode_conditioning(
        self,
        expression: torch.Tensor,
        gene_mask: Optional[torch.Tensor] = None,
        condition_present: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> RNAConditioning:
        observed, present = self._validate_inputs(
            expression, gene_mask, condition_present
        )
        batch_size = expression.shape[0]

        # Missing genes contribute neither expression magnitude nor attention.
        # A measured zero remains an observed token and is therefore distinct.
        clean_expression = torch.nan_to_num(expression) * observed.to(expression.dtype)
        value_tokens = self.expression_encoder(clean_expression.unsqueeze(-1))
        gene_tokens = self.gene_identity.unsqueeze(0).expand(batch_size, -1, -1)
        observation_tokens = self.observation_embedding(observed.long())
        tokens = self.input_dropout(
            self.input_norm(gene_tokens + value_tokens + observation_tokens)
        )

        # PyTorch attention cannot process a row with every key masked.  A
        # harmless token is exposed for computation and replaced by the learned
        # null token below before the UNet sees it.
        has_observed_gene = observed.any(dim=1)
        safe_observed = observed.clone()
        safe_observed[~has_observed_gene, 0] = True
        key_padding_mask = ~safe_observed
        encoded_tokens = self.transformer(
            tokens, src_key_padding_mask=key_padding_mask
        )

        query = self.pool_query.expand(batch_size, -1, -1)
        pooled, attention = self.pool_attention(
            query,
            encoded_tokens,
            encoded_tokens,
            key_padding_mask=key_padding_mask,
            need_weights=return_attention,
            average_attn_weights=False,
        )
        conditional_embedding = self.output_projection(pooled[:, 0])

        effective_present = present & has_observed_gene
        null_embedding = self.null_embedding.expand(batch_size, -1)
        global_embedding = torch.where(
            effective_present[:, None], conditional_embedding, null_embedding
        )

        null_tokens = self.null_token.expand(batch_size, self.num_genes, -1)
        conditioned_tokens = torch.where(
            effective_present[:, None, None], encoded_tokens, null_tokens
        )
        null_mask = torch.zeros_like(observed)
        null_mask[:, 0] = True
        conditioned_mask = torch.where(
            effective_present[:, None], observed, null_mask
        )

        pooling_attention = None
        if return_attention:
            # [B, heads, query=1, genes] -> [B, genes]
            pooling_attention = attention[:, :, 0].mean(dim=1)
            pooling_attention = pooling_attention.masked_fill(~observed, 0.0)
            pooling_attention = torch.where(
                effective_present[:, None],
                pooling_attention,
                torch.zeros_like(pooling_attention),
            )

        return RNAConditioning(
            global_embedding=global_embedding,
            gene_tokens=conditioned_tokens,
            gene_token_mask=conditioned_mask,
            pooling_attention=pooling_attention,
        )

    def forward(
        self,
        expression: torch.Tensor,
        gene_mask: Optional[torch.Tensor] = None,
        condition_present: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ):
        conditioning = self.encode_conditioning(
            expression,
            gene_mask=gene_mask,
            condition_present=condition_present,
            return_attention=return_attention,
        )
        if not return_attention:
            return conditioning.global_embedding
        return (
            conditioning.global_embedding,
            conditioning.gene_tokens,
            conditioning.pooling_attention,
        )


class SpatialGeneCrossAttention(nn.Module):
    """Let spatial image features query the full set of encoded gene tokens."""

    def __init__(
        self,
        channels: int,
        token_dim: int,
        num_heads: int = 8,
        head_dim: int = 32,
        dropout: float = 0.0,
        gate_init: float = 0.1,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        if channels <= 0 or token_dim <= 0:
            raise ValueError("channels and token_dim must be positive")
        if num_heads <= 0 or head_dim <= 0:
            raise ValueError("num_heads and head_dim must be positive")
        if not 0.0 < gate_init < 1.0:
            raise ValueError("gate_init must be strictly between zero and one")

        self.channels = int(channels)
        self.token_dim = int(token_dim)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.inner_dim = self.num_heads * self.head_dim
        self.dropout = float(dropout)
        self.use_checkpoint = bool(use_checkpoint)

        # GroupNorm matches the surrounding UNet.  The attention projections
        # use a fixed inner width so cost does not explode at wide bottlenecks.
        self.feature_norm = nn.GroupNorm(32, channels)
        self.query_projection = nn.Conv1d(channels, self.inner_dim, 1)
        self.token_norm = nn.LayerNorm(token_dim)
        self.key_projection = nn.Linear(token_dim, self.inner_dim)
        self.value_projection = nn.Linear(token_dim, self.inner_dim)
        self.output_projection = nn.Conv1d(self.inner_dim, channels, 1)

        gate_logit = math.log(gate_init / (1.0 - gate_init))
        self.gate_logit = nn.Parameter(torch.tensor(gate_logit, dtype=torch.float32))

        # The sigmoid gate makes the residual initially small; a standard
        # projection initialization still lets useful gradients reach Q/K/V
        # immediately (unlike a doubly zero-initialized gate/path).
        nn.init.xavier_uniform_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def _project(self, x, gene_tokens):
        batch_size, _, *spatial = x.shape
        spatial_count = math.prod(spatial)
        query = self.query_projection(self.feature_norm(x).flatten(2)).transpose(1, 2)
        normalized_tokens = self.token_norm(gene_tokens)
        key = self.key_projection(normalized_tokens)
        value = self.value_projection(normalized_tokens)

        def split_heads(tensor, length):
            return tensor.view(
                batch_size, length, self.num_heads, self.head_dim
            ).transpose(1, 2)

        return (
            split_heads(query, spatial_count),
            split_heads(key, gene_tokens.shape[1]),
            split_heads(value, gene_tokens.shape[1]),
            spatial,
        )

    def _attention(
        self,
        x: torch.Tensor,
        gene_tokens: torch.Tensor,
        gene_token_mask: torch.Tensor,
        return_attention: bool,
    ):
        if gene_tokens.ndim != 3 or gene_tokens.shape[0] != x.shape[0]:
            raise ValueError("gene_tokens must have shape [batch, genes, token_dim]")
        if gene_tokens.shape[2] != self.token_dim:
            raise ValueError(
                f"expected token_dim={self.token_dim}, got {gene_tokens.shape[2]}"
            )
        if gene_token_mask.shape != gene_tokens.shape[:2]:
            raise ValueError("gene_token_mask must have shape [batch, genes]")
        if gene_token_mask.dtype == torch.bool:
            token_weights = None
            valid = gene_token_mask.to(device=x.device)
        else:
            # A floating-point mask is a continuous attention prior.  This is
            # useful for expression routing: adding log(weight) to the logits
            # is exactly equivalent to multiplying the unnormalized attention
            # probabilities by weight.  Zero remains a true masked token while
            # arbitrarily small positive weights approach zero continuously.
            token_weights = torch.nan_to_num(
                gene_token_mask.to(device=x.device, dtype=torch.float32),
                nan=0.0,
                posinf=1.0,
                neginf=0.0,
            ).clamp(min=0.0, max=1.0)
            valid = token_weights > 0
        if not bool(valid.any(dim=1).all()):
            raise ValueError("every sample must expose at least one gene or null token")

        query, key, value, spatial = self._project(x, gene_tokens)
        attention_bias = torch.zeros(
            x.shape[0], 1, 1, gene_tokens.shape[1], device=x.device, dtype=query.dtype
        )
        if token_weights is not None:
            smallest = torch.finfo(query.dtype).tiny
            attention_bias = attention_bias + token_weights.clamp_min(
                smallest
            ).log()[:, None, None, :].to(query.dtype)
        attention_bias = attention_bias.masked_fill(
            ~valid[:, None, None, :], torch.finfo(query.dtype).min
        )
        context = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_bias,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        context = context.transpose(1, 2).reshape(
            x.shape[0], math.prod(spatial), self.inner_dim
        )
        residual = self.output_projection(context.transpose(1, 2)).reshape(
            x.shape[0], self.channels, *spatial
        )
        output = x + torch.sigmoid(self.gate_logit).to(x.dtype) * residual

        if not return_attention:
            return output, None

        # Explicit weights are only materialized for diagnostics.  Training and
        # ordinary generation stay on the memory-efficient attention kernel.
        scores = torch.matmul(query.float(), key.float().transpose(-2, -1))
        scores = scores / math.sqrt(self.head_dim)
        if token_weights is not None:
            scores = scores + token_weights.clamp_min(
                torch.finfo(scores.dtype).tiny
            ).log()[:, None, None, :]
        scores = scores.masked_fill(~valid[:, None, None, :], float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        gene_importance = weights.mean(dim=(1, 2)).to(x.dtype)
        gene_importance = gene_importance.masked_fill(~valid, 0.0)
        return output, gene_importance

    def forward(
        self,
        x: torch.Tensor,
        gene_tokens: torch.Tensor,
        gene_token_mask: torch.Tensor,
        return_attention: bool = False,
    ):
        if self.use_checkpoint and self.training and not return_attention:
            return torch_checkpoint(
                lambda image, tokens, mask: self._attention(
                    image, tokens, mask, False
                )[0],
                x,
                gene_tokens,
                gene_token_mask,
                use_reentrant=False,
            )
        output, attention = self._attention(
            x, gene_tokens, gene_token_mask, return_attention
        )
        return (output, attention) if return_attention else output


class RNACrossAttentionUNetV3(RNAFiLMUNetV2):
    """V2 FiLM UNet augmented with multi-scale spatial gene cross-attention."""

    def __init__(
        self,
        *args,
        gene_token_dim: int,
        cross_attention_resolutions=(8, 16),
        cross_attention_heads: int = 8,
        cross_attention_head_dim: int = 32,
        cross_attention_dropout: float = 0.0,
        cross_attention_gate_init: float = 0.1,
        **kwargs,
    ):
        # Capture architecture values before the parent consumes them.
        model_channels = int(kwargs.get("model_channels", args[1] if len(args) > 1 else 0))
        num_res_blocks = int(
            kwargs.get("num_res_blocks", args[3] if len(args) > 3 else 0)
        )
        channel_mult = tuple(kwargs.get("channel_mult", (1, 2, 4, 8)))
        use_checkpoint = bool(kwargs.get("use_checkpoint", False))
        super().__init__(*args, **kwargs)

        requested = tuple(sorted({int(value) for value in cross_attention_resolutions}))
        if not requested or any(value <= 0 for value in requested):
            raise ValueError("cross_attention_resolutions must contain positive factors")
        self.cross_attention_resolutions = requested

        input_specs = [(model_channels, 1)]
        input_channels = [model_channels]
        channels = model_channels
        downsample = 1
        for level, multiplier in enumerate(channel_mult):
            for _ in range(num_res_blocks):
                channels = int(multiplier * model_channels)
                input_specs.append((channels, downsample))
                input_channels.append(channels)
            if level != len(channel_mult) - 1:
                input_specs.append((channels, downsample * 2))
                input_channels.append(channels)
                downsample *= 2

        middle_spec = (channels, downsample)
        output_specs = []
        for level, multiplier in list(enumerate(channel_mult))[::-1]:
            for block_index in range(num_res_blocks + 1):
                input_channels.pop()
                channels = int(multiplier * model_channels)
                if level and block_index == num_res_blocks:
                    downsample //= 2
                output_specs.append((channels, downsample))

        if len(input_specs) != len(self.input_blocks):
            raise RuntimeError("V3 input cross-attention layout does not match the UNet")
        if len(output_specs) != len(self.output_blocks):
            raise RuntimeError("V3 output cross-attention layout does not match the UNet")

        def make_block(spec):
            block_channels, factor = spec
            if factor not in self.cross_attention_resolutions:
                return nn.Identity()
            return SpatialGeneCrossAttention(
                channels=block_channels,
                token_dim=gene_token_dim,
                num_heads=cross_attention_heads,
                head_dim=cross_attention_head_dim,
                dropout=cross_attention_dropout,
                gate_init=cross_attention_gate_init,
                use_checkpoint=use_checkpoint,
            )

        self.input_cross_attention = nn.ModuleList(
            [make_block(spec) for spec in input_specs]
        )
        self.middle_cross_attention = make_block(middle_spec)
        self.output_cross_attention = nn.ModuleList(
            [make_block(spec) for spec in output_specs]
        )
        self.cross_attention_block_count = sum(
            isinstance(module, SpatialGeneCrossAttention)
            for module in (
                list(self.input_cross_attention)
                + [self.middle_cross_attention]
                + list(self.output_cross_attention)
            )
        )
        if self.cross_attention_block_count == 0:
            raise ValueError(
                "no cross-attention block matches the configured UNet resolutions"
            )

    @staticmethod
    def _apply_cross_attention(
        module,
        image,
        gene_tokens,
        gene_token_mask,
        return_attention,
    ):
        if not isinstance(module, SpatialGeneCrossAttention):
            return image, None
        if return_attention:
            return module(
                image, gene_tokens, gene_token_mask, return_attention=True
            )
        return module(image, gene_tokens, gene_token_mask), None

    def forward(self, x, timesteps, extra, return_cross_attention: bool = False):
        required = {"rna_embedding", "gene_tokens", "gene_token_mask"}
        missing = sorted(required.difference(extra))
        if missing:
            raise ValueError(f"GeneFlowV3 UNet missing conditioning fields: {missing}")

        rna_embedding = extra["rna_embedding"]
        gene_tokens = extra["gene_tokens"]
        gene_token_mask = extra["gene_token_mask"]
        time_embedding = self.time_embed(
            timestep_embedding(timesteps, self.model_channels)
        )

        attention_summaries = []
        skip_connections = []
        hidden = x
        for module, adapter, cross_attention in zip(
            self.input_blocks,
            self.input_rna_adapters,
            self.input_cross_attention,
        ):
            hidden = module(
                hidden,
                self._conditioned_emb(time_embedding, rna_embedding, adapter),
            )
            hidden, summary = self._apply_cross_attention(
                cross_attention,
                hidden,
                gene_tokens,
                gene_token_mask,
                return_cross_attention,
            )
            if summary is not None:
                attention_summaries.append(summary)
            skip_connections.append(hidden)

        hidden = self.middle_block(
            hidden,
            self._conditioned_emb(
                time_embedding, rna_embedding, self.middle_rna_adapter
            ),
        )
        hidden, summary = self._apply_cross_attention(
            self.middle_cross_attention,
            hidden,
            gene_tokens,
            gene_token_mask,
            return_cross_attention,
        )
        if summary is not None:
            attention_summaries.append(summary)

        for module, adapter, cross_attention in zip(
            self.output_blocks,
            self.output_rna_adapters,
            self.output_cross_attention,
        ):
            hidden = torch.cat([hidden, skip_connections.pop()], dim=1)
            hidden = module(
                hidden,
                self._conditioned_emb(time_embedding, rna_embedding, adapter),
            )
            hidden, summary = self._apply_cross_attention(
                cross_attention,
                hidden,
                gene_tokens,
                gene_token_mask,
                return_cross_attention,
            )
            if summary is not None:
                attention_summaries.append(summary)

        output = self.out(hidden.type(x.dtype))
        if not return_cross_attention:
            return output
        if not attention_summaries:
            raise RuntimeError("cross-attention diagnostics requested but none were produced")
        aggregate = torch.stack(attention_summaries, dim=0).mean(dim=0)
        return output, aggregate


class GeneFlowV3Model(nn.Module):
    """Gene-token Transformer + global FiLM + spatial cross-attention UNet."""

    def __init__(
        self,
        rna_dim: int,
        img_channels: int = 4,
        img_size: int = 256,
        model_channels: int = 128,
        num_res_blocks: int = 2,
        attention_resolutions=(16,),
        dropout: float = 0.0,
        channel_mult=(1, 2, 2, 2, 2),
        use_checkpoint: bool = False,
        num_heads: int = 2,
        num_head_channels: int = 16,
        use_scale_shift_norm: bool = True,
        resblock_updown: bool = True,
        use_new_attention_order: bool = True,
        rna_strength: float = 1.0,
        gene_token_dim: int = 256,
        gene_transformer_layers: int = 3,
        gene_transformer_heads: int = 8,
        gene_transformer_ff_dim: int = 1024,
        gene_transformer_dropout: float = 0.0,
        cross_attention_resolutions=(8, 16),
        cross_attention_heads: int = 8,
        cross_attention_head_dim: int = 32,
        cross_attention_dropout: float = 0.0,
        cross_attention_gate_init: float = 0.1,
    ):
        super().__init__()
        self.rna_dim = int(rna_dim)
        self.img_channels = int(img_channels)
        self.img_size = int(img_size)
        self.rna_embed_dim = int(model_channels * 4)

        self.rna_encoder = GeneTokenTransformerEncoder(
            num_genes=rna_dim,
            token_dim=gene_token_dim,
            output_dim=self.rna_embed_dim,
            num_layers=gene_transformer_layers,
            num_heads=gene_transformer_heads,
            ff_dim=gene_transformer_ff_dim,
            dropout=gene_transformer_dropout,
        )
        self.unet = RNACrossAttentionUNetV3(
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
            rna_embed_dim=self.rna_embed_dim,
            rna_strength=rna_strength,
            gene_token_dim=gene_token_dim,
            cross_attention_resolutions=cross_attention_resolutions,
            cross_attention_heads=cross_attention_heads,
            cross_attention_head_dim=cross_attention_head_dim,
            cross_attention_dropout=cross_attention_dropout,
            cross_attention_gate_init=cross_attention_gate_init,
        )

    def cross_attention_gate_values(self) -> torch.Tensor:
        """Return the effective residual gates for monitoring RNA-path usage."""
        gates = [
            torch.sigmoid(module.gate_logit)
            for module in self.unet.modules()
            if isinstance(module, SpatialGeneCrossAttention)
        ]
        if not gates:
            raise RuntimeError("GeneFlowV3 has no spatial gene cross-attention gates")
        return torch.stack(gates)

    def encode_rna(
        self,
        gene_expr: torch.Tensor,
        gene_mask: Optional[torch.Tensor] = None,
        condition_present: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ):
        return self.rna_encoder(
            gene_expr,
            gene_mask=gene_mask,
            condition_present=condition_present,
            return_attention=return_attention,
        )

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        gene_expr: torch.Tensor,
        gene_mask: Optional[torch.Tensor] = None,
        condition_present: Optional[torch.Tensor] = None,
        return_cross_attention: bool = False,
    ):
        conditioning = self.rna_encoder.encode_conditioning(
            gene_expr,
            gene_mask=gene_mask,
            condition_present=condition_present,
            return_attention=False,
        )
        return self.unet(
            x,
            t,
            extra={
                "rna_embedding": conditioning.global_embedding,
                "gene_tokens": conditioning.gene_tokens,
                "gene_token_mask": conditioning.gene_token_mask,
            },
            return_cross_attention=return_cross_attention,
        )

    def forward_with_cfg(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        gene_expr: torch.Tensor,
        gene_mask: Optional[torch.Tensor] = None,
        guidance_scale: float = 1.0,
    ) -> torch.Tensor:
        if guidance_scale == 1.0:
            return self.forward(x, t, gene_expr, gene_mask=gene_mask)

        batch_size = gene_expr.shape[0]
        conditional = torch.ones(batch_size, dtype=torch.bool, device=gene_expr.device)
        unconditional = torch.zeros(batch_size, dtype=torch.bool, device=gene_expr.device)
        v_cond = self.forward(
            x,
            t,
            gene_expr,
            gene_mask=gene_mask,
            condition_present=conditional,
        )
        v_uncond = self.forward(
            x,
            t,
            gene_expr,
            gene_mask=gene_mask,
            condition_present=unconditional,
        )
        return v_uncond + guidance_scale * (v_cond - v_uncond)


def geneflowv3_config_from_args(args, rna_dim: int) -> dict:
    return {
        "rna_dim": int(rna_dim),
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
        "rna_strength": args.rna_strength,
        "gene_token_dim": args.gene_token_dim,
        "gene_transformer_layers": args.gene_transformer_layers,
        "gene_transformer_heads": args.gene_transformer_heads,
        "gene_transformer_ff_dim": args.gene_transformer_ff_dim,
        "gene_transformer_dropout": args.gene_transformer_dropout,
        "cross_attention_resolutions": tuple(args.cross_attention_resolutions),
        "cross_attention_heads": args.cross_attention_heads,
        "cross_attention_head_dim": args.cross_attention_head_dim,
        "cross_attention_dropout": args.cross_attention_dropout,
        "cross_attention_gate_init": args.cross_attention_gate_init,
    }
