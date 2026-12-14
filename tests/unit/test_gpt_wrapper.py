"""Tests for AdaAttn integration with existing GPT-style models."""

import torch
from torch import nn

from adaattn.attention.adaattn import AdaAttention
from adaattn.attention.base import AttentionConfig
from adaattn.models.gpt_wrapper import GPTWithAdaAttn, replace_attention_with_adaattn
from adaattn.models.transformer import AdaAttnTransformer, AdaAttnTransformerConfig


class TinyAttention(nn.Module):
    """Minimal attention module exposing common projection names."""

    def __init__(self, embed_dim: int = 8, num_heads: int = 2) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> tuple[torch.Tensor, None]:
        del query, key
        output = self.out_proj(self.v_proj(value))
        return output, None


class TinyModel(nn.Module):
    """Model shape used to exercise attention replacement."""

    def __init__(self) -> None:
        super().__init__()
        self.attn = TinyAttention()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output, _ = self.attn(inputs, inputs, inputs)
        return output


def test_replace_attention_uses_inferred_dimensions_and_copies_weights() -> None:
    """Replacement should preserve the source module's attention dimensions."""
    model = TinyModel()
    with torch.no_grad():
        model.attn.q_proj.weight.fill_(0.25)
        model.attn.out_proj.weight.fill_(0.5)

    replace_attention_with_adaattn(model)

    assert isinstance(model.attn, AdaAttention)
    assert model.attn.config.embed_dim == 8
    assert model.attn.config.num_heads == 2
    assert torch.equal(
        model.attn.q_proj.weight,
        model.attn.q_proj.weight.new_full((8, 8), 0.25),
    )
    assert torch.equal(
        model.attn.out_proj.weight,
        model.attn.out_proj.weight.new_full((8, 8), 0.5),
    )


def test_wrapper_collects_and_resets_attention_statistics() -> None:
    """The wrapper should expose AdaAttention statistics using its public API."""
    model = TinyModel()
    config = AttentionConfig(
        embed_dim=8,
        num_heads=2,
        enable_adaptive_rank=False,
    )
    wrapped = GPTWithAdaAttn(model, config=config)

    wrapped(torch.randn(1, 4, 8))
    stats = wrapped.get_attention_stats()
    assert stats["attn"]["call_count"] == 1

    wrapped.reset_attention_stats()
    assert wrapped.get_attention_stats() == {}


def test_transformer_model_uses_compatible_ada_attention_contract() -> None:
    """The model should construct attention with matching model dimensions."""
    config = AdaAttnTransformerConfig(
        vocab_size=32,
        max_seq_len=8,
        hidden_dim=8,
        num_layers=1,
        num_heads=2,
        mlp_ratio=1.0,
        dropout=0.0,
        attention_config=AttentionConfig(enable_adaptive_rank=False),
    )
    model = AdaAttnTransformer(config)

    result = model(torch.tensor([[1, 2, 3]]))

    assert result["logits"].shape == (1, 3, 32)
    assert result["hidden_states"].shape == (1, 3, 8)
