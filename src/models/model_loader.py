"""Dynamic model loading with BitsAndBytes quantization and Unsloth optimization.

Handles model instantiation from Hugging Face Hub with support for
4-bit/8-bit quantization, gradient checkpointing, and Unsloth's
optimized model patching.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch
import transformers
from omegaconf import DictConfig
from transformers import (
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    PreTrainedModel,
)

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


# Unsupported torch dtypes for certain operations
TORCH_DTYPE_MAP = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "auto": "auto",
}


class ModelLoader:
    """Loads and configures LLMs for parameter-efficient fine-tuning.

    Supports:
    - Standard loading from Hugging Face Hub
    - 4-bit and 8-bit quantization via BitsAndBytes
    - Unsloth-optimized model patching for 2x speed
    - Gradient checkpointing and memory optimizations
    - Automatic device mapping for multi-GPU setups
    """

    # Models with known FastLanguageModel support in Unsloth
    UNSLOTH_SUPPORTED_MODELS = {
        "llama", "mistral", "gemma", "falcon", "mixtral",
        "phi", "phi3", "qwen2", "qwen2.5", "stablelm",
    }

    def __init__(self, config: DictConfig) -> None:
        """Initialize the ModelLoader.

        Args:
            config: OmegaConf configuration with ``model``, ``quantization``,
                and ``unsloth`` sections.
        """
        self._config = config
        self._model_config = config.get("model", {})
        self._quant_config = config.get("quantization", {})
        self._unsloth_config = config.get("unsloth", {})

        self._model: Optional[PreTrainedModel] = None
        self._model_id: str = self._model_config.get(
            "model_id", "meta-llama/Llama-2-7b-hf"
        )
        self._model_type: str = self._model_config.get("model_type", "llama")

    @property
    def model(self) -> Optional[PreTrainedModel]:
        """The loaded model."""
        return self._model

    @property
    def model_id(self) -> str:
        """The Hugging Face model ID or local path."""
        return self._model_id

    def load_model(
        self,
        model_id: Optional[str] = None,
        use_unsloth: Optional[bool] = None,
        device_map: Optional[Union[str, Dict[str, Any]]] = None,
    ) -> PreTrainedModel:
        """Load a model with all configured optimizations.

        Args:
            model_id: Override for the model ID from config.
            use_unsloth: Whether to use Unsloth optimizations.
                ``None`` means use config value.
            device_map: Device map for model placement. Defaults to ``"auto"``.

        Returns:
            Loaded and configured model.

        Raises:
            ValueError: If model loading fails.
            ImportError: If Unsloth is requested but not installed.
        """
        if model_id:
            self._model_id = model_id

        use_unsloth = (
            use_unsloth if use_unsloth is not None
            else self._unsloth_config.get("enabled", True)
        )

        # Determine device map
        if device_map is None:
            device_map = "auto" if torch.cuda.is_available() else "cpu"

        # Load with or without Unsloth
        if use_unsloth and self._model_type in self.UNSLOTH_SUPPORTED_MODELS:
            self._model = self._load_with_unsloth(device_map=device_map)
        else:
            if use_unsloth:
                logger.warning(
                    "Unsloth may not support model type '%s'. "
                    "Falling back to standard loading.",
                    self._model_type,
                )
            self._model = self._load_standard(device_map=device_map)

        return self._model

    def _load_with_unsloth(self, device_map: str) -> PreTrainedModel:
        """Load a model using Unsloth's optimized FastLanguageModel.

        This provides 2x training speed and ~50% memory reduction
        through custom Triton kernels and optimized attention.

        Args:
            device_map: Device map string.

        Returns:
            Unsloth-optimized model.

        Raises:
            ImportError: If ``unsloth`` is not installed.
        """
        try:
            from unsloth import FastLanguageModel
        except ImportError as exc:
            raise ImportError(
                "Unsloth is not installed. Install it with: "
                "pip install unsloth"
            ) from exc

        max_seq_length = self._unsloth_config.get("max_seq_length", 2048)
        dtype = self._get_compute_dtype()
        load_in_4bit = self._quant_config.get("type") == "4bit"
        load_in_8bit = self._quant_config.get("type") == "8bit"

        logger.info(
            "Loading model with Unsloth: %s (4bit=%s, 8bit=%s, dtype=%s, max_seq=%d)",
            self._model_id,
            load_in_4bit,
            load_in_8bit,
            dtype,
            max_seq_length,
        )

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=self._model_id,
            max_seq_length=max_seq_length,
            dtype=dtype,
            load_in_4bit=load_in_4bit,
            load_in_8bit=load_in_8bit,
            device_map=device_map,
            trust_remote_code=self._model_config.get("trust_remote_code", False),
            use_gradient_checkpointing=self._unsloth_config.get(
                "use_gradient_checkpointing", True
            ),
            # Additional Unsloth kwargs
            **self._get_additional_kwargs(),
        )

        # Store tokenizer reference
        self._tokenizer = tokenizer

        logger.info(
            "Model loaded with Unsloth: %s parameters",
            self._count_parameters(model),
        )
        return model

    def _load_standard(self, device_map: str) -> PreTrainedModel:
        """Load a model using standard Hugging Face Transformers.

        Args:
            device_map: Device map string.

        Returns:
            Loaded model with quantization if configured.
        """
        quantization_config = self._get_quantization_config()
        compute_dtype = self._get_compute_dtype()
        torch_dtype = self._get_torch_dtype()

        logger.info(
            "Loading model (standard): %s (dtype=%s, quant=%s)",
            self._model_id,
            torch_dtype,
            "yes" if quantization_config else "no",
        )

        model_kwargs: Dict[str, Any] = {
            "pretrained_model_name_or_path": self._model_id,
            "torch_dtype": torch_dtype,
            "device_map": device_map,
            "trust_remote_code": self._model_config.get("trust_remote_code", False),
        }

        if quantization_config is not None:
            model_kwargs["quantization_config"] = quantization_config

        model = AutoModelForCausalLM.from_pretrained(**model_kwargs)

        # Enable gradient checkpointing if configured
        if self._model_config.get("gradient_checkpointing", True):
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            logger.info("Gradient checkpointing enabled")

        # Enable tf32 if available
        if self._config.get("training", {}).get("tf32", True):
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True

        # Configure model for training
        model.config.use_cache = False  # type: ignore[union-attr]

        logger.info(
            "Model loaded: %s parameters",
            self._count_parameters(model),
        )
        return model

    def _get_quantization_config(self) -> Optional[BitsAndBytesConfig]:
        """Build a BitsAndBytes quantization config from the configuration.

        Returns:
            BitsAndBytesConfig or ``None`` if quantization is disabled.
        """
        quant_type = self._quant_config.get("type", "none")
        if quant_type == "none":
            return None

        bnb_config = self._quant_config.get("bitsandbytes", {})

        if quant_type == "4bit":
            compute_dtype = self._get_compute_dtype()
            return BitsAndBytesConfig(
                load_in_4bit=True,
                load_in_8bit=False,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_quant_type=bnb_config.get("bnb_4bit_quant_type", "nf4"),
                bnb_4bit_use_double_quant=bnb_config.get(
                    "bnb_4bit_use_double_quant", True
                ),
                bnb_4bit_quant_storage=bnb_config.get(
                    "bnb_4bit_quant_storage_dtype", None
                ),
            )

        elif quant_type == "8bit":
            return BitsAndBytesConfig(
                load_in_4bit=False,
                load_in_8bit=True,
                llm_int8_threshold=bnb_config.get("llm_int8_threshold", 6.0),
                llm_int8_has_fp16_weight=bnb_config.get(
                    "llm_int8_has_fp16_weight", False
                ),
                llm_int8_skip_modules=bnb_config.get(
                    "llm_int8_skip_modules", None
                ),
            )

        return None

    def _get_compute_dtype(self) -> torch.dtype:
        """Get the compute dtype for quantization.

        Returns:
            PyTorch dtype for compute.
        """
        dtype_str = (
            self._quant_config.get("bitsandbytes", {})
            .get("bnb_4bit_compute_dtype", "bfloat16")
        )
        return TORCH_DTYPE_MAP.get(dtype_str, torch.bfloat16)

    def _get_torch_dtype(self) -> torch.dtype:
        """Get the torch dtype for model loading.

        Returns:
            PyTorch dtype, preferring bf16 if available.
        """
        training_config = self._config.get("training", {})
        if training_config.get("bf16", True):
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        elif training_config.get("fp16", False):
            return torch.float16
        return torch.float32

    def _get_additional_kwargs(self) -> Dict[str, Any]:
        """Get additional keyword arguments for model loading.

        Returns:
            Dict of extra kwargs.
        """
        kwargs: Dict[str, Any] = {}

        # Add tokenizer kwargs if available
        tokenizer_config = self._model_config.get("tokenizer", {})
        if tokenizer_config:
            kwargs["tokenizer_kwargs"] = {
                "padding_side": tokenizer_config.get("padding_side", "right"),
                "truncation_side": tokenizer_config.get("truncation_side", "right"),
            }

        return kwargs

    @staticmethod
    def _count_parameters(model: PreTrainedModel) -> Dict[str, Any]:
        """Count total and trainable parameters.

        Args:
            model: PyTorch model.

        Returns:
            Dict with ``"total"``, ``"trainable"``, and ``"trainable_pct"``.
        """
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return {
            "total": total,
            "trainable": trainable,
            "trainable_pct": 100.0 * trainable / total if total > 0 else 0.0,
        }

    def print_model_summary(self) -> None:
        """Print a summary of the loaded model's parameter distribution."""
        if self._model is None:
            logger.warning("No model loaded")
            return

        counts = self._count_parameters(self._model)
        logger.info("=" * 60)
        logger.info("Model Summary: %s", self._model_id)
        logger.info("  Total parameters:     %s", _format_params(counts["total"]))
        logger.info("  Trainable parameters: %s", _format_params(counts["trainable"]))
        logger.info("  Trainable %%:          %.4f%%", counts["trainable_pct"])
        logger.info("=" * 60)

    def unload_model(self) -> None:
        """Free the model from GPU memory."""
        if self._model is not None:
            del self._model
            self._model = None
            torch.cuda.empty_cache()
            logger.info("Model unloaded, GPU memory freed")


def _format_params(n: int) -> str:
    """Format parameter count for human readability.

    Args:
        n: Number of parameters.

    Returns:
        Formatted string (e.g. ``"7.0B"``, ``"350.0M"``).
    """
    if n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.1f}B"
    elif n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    elif n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)
