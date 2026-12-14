"""
GPT wrapper for AdaAttn integration.

This module provides utilities to replace standard attention
in pre-trained GPT models with AdaAttn.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any, Optional

import torch
import torch.nn as nn

from adaattn.attention import AdaAttention
from adaattn.attention.base import AttentionConfig, PrecisionMode

logger = logging.getLogger(__name__)


def replace_attention_with_adaattn(
    model: nn.Module,
    config: Optional[AttentionConfig] = None,
    target_modules: Optional[list[str]] = None,
) -> nn.Module:
    """
    Replace attention modules in a model with AdaAttn.

    This function recursively traverses the model and replaces
    attention layers with AdaAttn equivalents.

    Args:
        model: The model to modify
        config: AdaAttn configuration
        target_modules: List of module names to replace (e.g., ["attn", "attention"])

    Returns:
        Modified model with AdaAttn layers
    """
    if config is None:
        config = AttentionConfig()

    if target_modules is None:
        target_modules = ["attn", "attention", "self_attn", "self_attention"]

    replacements = 0

    for name, module in model.named_modules():
        # Check if this is an attention module to replace
        module_name = name.split(".")[-1]

        if module_name in target_modules:
            # Try to infer dimensions from the existing module
            hidden_dim = None
            num_heads = None

            # Look for common attribute names
            for attr in ["embed_dim", "hidden_size", "d_model", "dim"]:
                if hasattr(module, attr):
                    hidden_dim = getattr(module, attr)
                    break

            for attr in ["num_heads", "n_head", "num_attention_heads"]:
                if hasattr(module, attr):
                    num_heads = getattr(module, attr)
                    break

            if hidden_dim is None or num_heads is None:
                logger.warning(f"Could not infer dimensions for {name}, skipping")
                continue

            # Create AdaAttn replacement
            layer_config = replace(
                config,
                embed_dim=hidden_dim,
                num_heads=num_heads,
            )
            default_precision = layer_config.precision
            if default_precision is PrecisionMode.AUTO:
                default_precision = PrecisionMode.FP16

            ada_attn = AdaAttention(
                embed_dim=hidden_dim,
                num_heads=num_heads,
                dropout=layer_config.dropout,
                enable_adaptive_rank=layer_config.enable_adaptive_rank,
                rank_threshold=layer_config.rank_threshold,
                default_precision=default_precision,
                config=layer_config,
            )

            # Copy weights if possible
            ada_attn = _copy_attention_weights(module, ada_attn)

            # Replace the module
            parent = _get_parent_module(model, name)
            setattr(parent, module_name, ada_attn)
            replacements += 1

            logger.info(f"Replaced {name} with AdaAttn")

    logger.info(f"Replaced {replacements} attention modules with AdaAttn")
    return model


def _get_parent_module(model: nn.Module, name: str) -> nn.Module:
    """Get the parent module for a given module name."""
    parts = name.split(".")
    parent = model
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent


def _copy_attention_weights(
    source: nn.Module,
    target: AdaAttention,
) -> AdaAttention:
    """Copy compatible attention weights from source to target."""

    def copy_linear(source_layer: nn.Module, target_layer: nn.Module) -> None:
        with torch.no_grad():
            target_layer.weight.copy_(source_layer.weight)
            if source_layer.bias is not None and target_layer.bias is not None:
                target_layer.bias.copy_(source_layer.bias)

    try:
        if all(hasattr(source, name) for name in ("q_proj", "k_proj", "v_proj")):
            copy_linear(source.q_proj, target.q_proj)
            copy_linear(source.k_proj, target.k_proj)
            copy_linear(source.v_proj, target.v_proj)
        elif all(hasattr(source, name) for name in ("query", "key", "value")):
            copy_linear(source.query, target.q_proj)
            copy_linear(source.key, target.k_proj)
            copy_linear(source.value, target.v_proj)
        elif hasattr(source, "c_attn"):
            qkv_weight = source.c_attn.weight
            hidden_dim = target.embed_dim
            if qkv_weight.shape == (hidden_dim, 3 * hidden_dim):
                qkv_weight = qkv_weight.transpose(0, 1)
            q_weight, k_weight, v_weight = qkv_weight.chunk(3, dim=0)
            with torch.no_grad():
                target.q_proj.weight.copy_(q_weight)
                target.k_proj.weight.copy_(k_weight)
                target.v_proj.weight.copy_(v_weight)

        if hasattr(source, "out_proj"):
            copy_linear(source.out_proj, target.out_proj)
        elif hasattr(source, "o_proj"):
            copy_linear(source.o_proj, target.out_proj)
        elif hasattr(source, "c_proj"):
            copy_linear(source.c_proj, target.out_proj)

        logger.debug("Successfully copied attention weights")
    except (AttributeError, RuntimeError) as exc:
        logger.warning("Could not copy weights: %s", exc)

    return target


class GPTWithAdaAttn(nn.Module):
    """
    Wrapper for GPT models with AdaAttn.

    This class wraps a pre-trained GPT model and replaces
    its attention layers with AdaAttn.
    """

    def __init__(
        self,
        base_model: nn.Module,
        config: Optional[AttentionConfig] = None,
    ) -> None:
        super().__init__()

        self.config = config or AttentionConfig()
        self.model = replace_attention_with_adaattn(
            base_model,
            config=self.config,
        )

        # Track attention statistics
        self.attention_stats = {}

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Forward pass through the wrapped model."""
        return self.model(*args, **kwargs)

    def get_attention_stats(self) -> dict:
        """Collect statistics for layers that have processed attention calls."""
        stats = {}
        for name, module in self.model.named_modules():
            if isinstance(module, AdaAttention):
                layer_stats = module.get_statistics()
                if layer_stats["call_count"] > 0:
                    stats[name] = layer_stats
        return stats

    def reset_attention_stats(self) -> None:
        """Reset attention statistics for all layers."""
        for module in self.model.modules():
            if isinstance(module, AdaAttention):
                module.reset_statistics()

    def set_adaptive_mode(self, enable: bool = True) -> None:
        """Enable or disable adaptive behavior in all AdaAttn layers."""
        for module in self.model.modules():
            if isinstance(module, AdaAttention):
                module.enable_adaptive_rank = enable
                module.enable_adaptive_precision = enable
                module.config.enable_adaptive_rank = enable

    def get_memory_savings(self) -> dict:
        """
        Estimate memory savings from adaptive attention.

        Returns:
            Dictionary with memory statistics
        """
        total_theoretical = 0
        total_actual = 0

        for _name, module in self.model.named_modules():
            if isinstance(module, AdaAttention):
                stats = module.get_statistics()
                if stats["call_count"] > 0:
                    # Theoretical: seq_len^2 * num_heads * batch
                    # Actual: depends on rank used
                    total_theoretical += stats.get("theoretical_memory", 0)
                    total_actual += stats.get("actual_memory", 0)

        savings = 1.0 - (total_actual / (total_theoretical + 1e-10))

        return {
            "theoretical_memory_mb": total_theoretical / 1e6,
            "actual_memory_mb": total_actual / 1e6,
            "savings_percent": savings * 100,
        }

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        config: Optional[AttentionConfig] = None,
        **kwargs: Any,
    ) -> GPTWithAdaAttn:
        """
        Load a pre-trained model and wrap it with AdaAttn.

        Args:
            model_name_or_path: HuggingFace model name or path
            config: AdaAttn configuration
            **kwargs: Additional arguments for model loading

        Returns:
            GPTWithAdaAttn instance
        """
        try:
            from transformers import AutoModelForCausalLM

            base_model = AutoModelForCausalLM.from_pretrained(
                model_name_or_path,
                **kwargs,
            )

            return cls(base_model, config=config)

        except ImportError as exc:
            raise ImportError(
                "transformers library is required for from_pretrained. "
                "Install it with: pip install transformers"
            ) from exc
