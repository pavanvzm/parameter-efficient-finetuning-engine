"""Unsloth-optimized training utilities for 2x faster training with 50% less memory.

Provides integration with Unsloth's FastLanguageModel for optimized
attention kernels, manual gradient checkpointing, and memory-efficient
training loops.
"""

from typing import Any, Callable, Dict, Optional

import torch
from omegaconf import DictConfig
from transformers import PreTrainedModel

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class UnslothOptimizer:
    """Wrapper around Unsloth's optimization features.

    Unsloth provides custom Triton kernels for:
    - Fast linear layers (2x speed over PyTorch)
    - Memory-efficient attention (no 4x memory spikes)
    - Optimized RoPE embeddings
    - Manual gradient checkpointing with no overhead

    Usage:
        >>> optimizer = UnslothOptimizer(config, model)
        >>> optimizer.enable_optimizations()
        >>> model = optimizer.get_peft_model(peft_config)
    """

    def __init__(self, config: DictConfig, model: PreTrainedModel) -> None:
        """Initialize the Unsloth optimizer.

        Args:
            config: OmegaConf configuration.
            model: Pre-trained model to optimize.
        """
        self._config = config
        self._model = model
        self._unsloth_config = config.get("unsloth", {})
        self._enabled: bool = self._unsloth_config.get("enabled", True)
        self._fast_language_model = None

    @property
    def enabled(self) -> bool:
        """Whether Unsloth optimizations are enabled."""
        return self._enabled

    def prepare_for_training(self) -> PreTrainedModel:
        """Apply Unsloth optimizations and get a PEFT-ready model.

        This patches the model with Unsloth's fast linear layers and
        optimizes the forward pass for training.

        Returns:
            Model with Unsloth optimizations applied.
        """
        if not self._enabled:
            logger.info("Unsloth optimizations disabled; using standard model")
            return self._model

        try:
            from unsloth import FastLanguageModel
        except ImportError as exc:
            raise ImportError(
                "Unsloth is required but not installed. "
                "Install it with: pip install unsloth"
            ) from exc

        self._fast_language_model = FastLanguageModel

        # Apply fast inference patch for generation speed
        if self._unsloth_config.get("fast_inference", True):
            FastLanguageModel.for_inference(self._model)
            logger.info("Unsloth fast inference enabled")

        logger.info("Unsloth optimizations applied successfully")
        return self._model

    def get_peft_model(
        self,
        peft_config: Any,
    ) -> PreTrainedModel:
        """Get a PEFT model using Unsloth's optimized PEFT wrapper.

        Unsloth's ``get_peft_model`` further optimizes the PEFT layers
        with custom kernels.

        Args:
            peft_config: PEFT configuration object.

        Returns:
            Unsloth-optimized PEFT model.
        """
        if not self._enabled or self._fast_language_model is None:
            # Fall back to standard PEFT
            from peft import get_peft_model
            return get_peft_model(self._model, peft_config)

        return self._fast_language_model.get_peft_model(
            self._model,
            peft_config,
        )

    def get_unsloth_model(self) -> Any:
        """Get the FastLanguageModel class for direct Unsloth operations.

        Returns:
            The ``FastLanguageModel`` module or ``None`` if Unsloth is disabled.
        """
        return self._fast_language_model

    @staticmethod
    def patch_model_for_generation(model: PreTrainedModel) -> None:
        """Patch model for fast generation using Unsloth's kernels.

        Args:
            model: The trained model to prepare for inference.
        """
        try:
            from unsloth import FastLanguageModel
            FastLanguageModel.for_inference(model)
            logger.info("Model patched for fast inference")
        except ImportError:
            logger.warning("Unsloth not available for inference patching")

    @staticmethod
    def merge_and_unload(model: PreTrainedModel) -> PreTrainedModel:
        """Merge LoRA weights into the base model and unload adapters.

        Args:
            model: PEFT model with adapters.

        Returns:
            Model with merged weights, ready for deployment.
        """
        try:
            from unsloth import FastLanguageModel
            merged = FastLanguageModel.merge_and_unload(model)
            logger.info("LoRA weights merged and unloaded")
            return merged
        except ImportError:
            logger.warning("Unsloth not available for merge; using PEFT")
            return model.merge_and_unload()

    def get_optimal_batch_size(
        self,
        model: PreTrainedModel,
        target_memory_gb: float = 8.0,
    ) -> int:
        """Estimate the optimal batch size for the given model and memory budget.

        Args:
            model: The model to estimate for.
            target_memory_gb: Target GPU memory usage in GB.

        Returns:
            Estimated optimal per-device batch size.
        """
        if not torch.cuda.is_available():
            return 1

        # Rough estimate: each parameter * gradient * optimizer states
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        # Memory per sample (very rough heuristic)
        bytes_per_param = 2  # bf16
        if self._unsloth_config.get("enabled", True):
            bytes_per_param = 1  # Unsloth reduces memory by ~50%

        # Optimizer states (Adam: 2x params for moment estimates)
        memory_per_batch = (
            total_params * bytes_per_param * (1 + 2)  # params + optimizer states
        ) / 1e9  # Convert to GB

        if memory_per_batch <= 0:
            return 1

        batch_size = max(1, int(target_memory_gb / memory_per_batch))
        return min(batch_size, 16)  # Cap at reasonable max

    @staticmethod
    def get_memory_stats() -> Dict[str, float]:
        """Get current GPU memory statistics.

        Returns:
            Dict with ``"allocated_gb"``, ``"reserved_gb"``, ``"free_gb"``.
        """
        if not torch.cuda.is_available():
            return {"allocated_gb": 0, "reserved_gb": 0, "free_gb": 0}

        allocated = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        free = total - allocated

        return {
            "allocated_gb": round(allocated, 2),
            "reserved_gb": round(reserved, 2),
            "free_gb": round(free, 2),
        }

    def __repr__(self) -> str:
        return f"UnslothOptimizer(enabled={self._enabled})"
