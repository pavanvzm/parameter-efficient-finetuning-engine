"""BitsAndBytes quantization manager for 4-bit and 8-bit model quantization.

Provides fine-grained control over quantization parameters,
memory-efficient model loading, and dtype management.
"""

from typing import Any, Dict, Optional

import torch
from omegaconf import DictConfig

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class QuantizationManager:
    """Manages model quantization settings for memory-efficient fine-tuning.

    Supports:
    - 4-bit NormalFloat (NF4) quantization
    - 4-bit FP4 quantization
    - 8-bit integer quantization
    - Double quantization for additional memory savings
    - Configurable compute dtypes

    Usage:
        >>> qm = QuantizationManager(config)
        >>> bnb_config = qm.get_bitsandbytes_config()
        >>> model = AutoModelForCausalLM.from_pretrained(..., quantization_config=bnb_config)
    """

    VALID_4BIT_TYPES = {"nf4", "fp4"}
    VALID_DTYPES = {"float16", "bfloat16", "float32"}

    def __init__(self, config: DictConfig) -> None:
        """Initialize the QuantizationManager.

        Args:
            config: OmegaConf configuration with a ``quantization`` section.
        """
        self._config = config
        self._quant_config = config.get("quantization", {})
        self._bnb_config = self._quant_config.get("bitsandbytes", {})

    @property
    def quantization_type(self) -> str:
        """Get the quantization type string.

        Returns:
            ``"4bit"``, ``"8bit"``, or ``"none"``.
        """
        return self._quant_config.get("type", "none")

    @property
    def is_quantized(self) -> bool:
        """Whether quantization is enabled."""
        return self.quantization_type != "none"

    def get_bitsandbytes_config(self) -> Optional[Dict[str, Any]]:
        """Get the BitsAndBytes configuration dictionary.

        Returns:
            Configuration dict for model loading, or ``None`` if
            quantization is disabled.
        """
        quant_type = self.quantization_type

        if quant_type == "none":
            return None

        if quant_type == "4bit":
            return self._get_4bit_config()
        elif quant_type == "8bit":
            return self._get_8bit_config()
        else:
            logger.warning(
                "Unknown quantization type: '%s'. Disabling quantization.",
                quant_type,
            )
            return None

    def _get_4bit_config(self) -> Dict[str, Any]:
        """Build 4-bit quantization configuration.

        Returns:
            Dictionary of BitsAndBytes 4-bit parameters.
        """
        compute_dtype = self._get_compute_dtype()
        quant_type_4bit = self._bnb_config.get(
            "bnb_4bit_quant_type", "nf4"
        )
        use_double_quant = self._bnb_config.get(
            "bnb_4bit_use_double_quant", True
        )
        quant_storage_dtype = self._bnb_config.get(
            "bnb_4bit_quant_storage_dtype", None
        )

        if quant_type_4bit not in self.VALID_4BIT_TYPES:
            logger.warning(
                "Unsupported 4-bit type '%s'. Using 'nf4'.",
                quant_type_4bit,
            )
            quant_type_4bit = "nf4"

        config = {
            "load_in_4bit": True,
            "load_in_8bit": False,
            "bnb_4bit_compute_dtype": compute_dtype,
            "bnb_4bit_quant_type": quant_type_4bit,
            "bnb_4bit_use_double_quant": use_double_quant,
        }

        if quant_storage_dtype:
            config["bnb_4bit_quant_storage"] = self._parse_dtype(
                quant_storage_dtype
            )

        return config

    def _get_8bit_config(self) -> Dict[str, Any]:
        """Build 8-bit quantization configuration.

        Returns:
            Dictionary of BitsAndBytes 8-bit parameters.
        """
        return {
            "load_in_4bit": False,
            "load_in_8bit": True,
            "llm_int8_threshold": self._bnb_config.get(
                "llm_int8_threshold", 6.0
            ),
            "llm_int8_has_fp16_weight": self._bnb_config.get(
                "llm_int8_has_fp16_weight", False
            ),
            "llm_int8_skip_modules": self._bnb_config.get(
                "llm_int8_skip_modules", None
            ),
        }

    def _get_compute_dtype(self) -> torch.dtype:
        """Get the compute dtype for 4-bit quantization.

        Returns:
            PyTorch dtype for computation during training.
        """
        dtype_str = self._bnb_config.get(
            "bnb_4bit_compute_dtype", "bfloat16"
        )

        # First check CUDA capability for bf16
        if dtype_str == "bfloat16" and not torch.cuda.is_available():
            logger.info("CUDA not available; using float32 for compute")
            return torch.float32

        return self._parse_dtype(dtype_str)

    def _parse_dtype(self, dtype_str: str) -> torch.dtype:
        """Parse a dtype string to a torch dtype.

        Args:
            dtype_str: String representation (``"float16"``, ``"bfloat16"``,
                ``"float32"``).

        Returns:
            Corresponding torch dtype.
        """
        if dtype_str in ("bfloat16", "bf16"):
            return torch.bfloat16
        elif dtype_str in ("float16", "fp16"):
            return torch.float16
        elif dtype_str in ("float32", "fp32"):
            return torch.float32
        else:
            logger.warning(
                "Unknown dtype '%s'. Using bfloat16.", dtype_str
            )
            return torch.bfloat16

    def get_optimal_dtype(self) -> torch.dtype:
        """Get the optimal training dtype based on hardware.

        Returns:
            ``torch.bfloat16`` if supported, ``torch.float16`` otherwise.
        """
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16

    def estimate_memory_savings(self, total_parameters: int) -> Dict[str, Any]:
        """Estimate memory savings from quantization.

        Args:
            total_parameters: Number of model parameters.

        Returns:
            Dict with memory estimates in GB.
        """
        # Approximate memory: 2 bytes per param for fp16, 0.5 for 4-bit, 1 for 8-bit
        fp16_memory = total_parameters * 2 / 1e9  # GB

        if self.quantization_type == "4bit":
            quant_memory = total_parameters * 0.5 / 1e9
            savings_pct = 75.0
        elif self.quantization_type == "8bit":
            quant_memory = total_parameters * 1.0 / 1e9
            savings_pct = 50.0
        else:
            quant_memory = fp16_memory
            savings_pct = 0.0

        return {
            "total_parameters": total_parameters,
            "fp16_estimate_gb": round(fp16_memory, 2),
            "quantized_estimate_gb": round(quant_memory, 2),
            "savings_gb": round(fp16_memory - quant_memory, 2),
            "savings_pct": round(savings_pct, 1),
            "quantization_type": self.quantization_type,
        }

    def validate_hardware(self) -> bool:
        """Validate that the current hardware supports the configured quantization.

        Returns:
            ``True`` if hardware is sufficient, ``False`` otherwise.
        """
        if not torch.cuda.is_available():
            if self.is_quantized:
                logger.warning(
                    "CUDA not available. Quantization requires a GPU."
                )
                return False
            return True

        # Check CUDA capability for 4-bit
        if self.quantization_type == "4bit":
            capability = torch.cuda.get_device_capability()
            if capability[0] < 7:  # Need Volta or newer (compute 7.0+)
                logger.warning(
                    "4-bit quantization requires GPU with compute capability >= 7.0 "
                    "(Volta). Current: %s.%s",
                    capability[0],
                    capability[1],
                )
                return False

        # Check available GPU memory (rough check)
        free_mem, total_mem = self._get_gpu_memory()
        if free_mem < 2.0:  # Less than 2 GB free
            logger.warning(
                "Low GPU memory: %.1f GB free (%.1f GB total). "
                "Consider using 4-bit quantization or a smaller model.",
                free_mem,
                total_mem,
            )
            return False

        return True

    def _get_gpu_memory(self) -> tuple:
        """Get available and total GPU memory.

        Returns:
            Tuple of ``(free_gb, total_gb)``.
        """
        if not torch.cuda.is_available():
            return (0.0, 0.0)

        try:
            total_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
            allocated = torch.cuda.memory_allocated(0) / 1e9
            free_mem = total_mem - allocated
            return (free_mem, total_mem)
        except (RuntimeError, AttributeError):
            return (0.0, 0.0)

    def clear_gpu_cache(self) -> None:
        """Clear GPU cache to free memory."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            logger.info("GPU cache cleared")

    def get_quantization_summary(self) -> str:
        """Get a human-readable summary of the quantization configuration.

        Returns:
            Formatted summary string.
        """
        lines = [
            "=" * 50,
            "Quantization Configuration",
            "=" * 50,
            f"  Type:               {self.quantization_type}",
        ]

        if self.quantization_type == "4bit":
            lines += [
                f"  Quant type:         {self._bnb_config.get('bnb_4bit_quant_type', 'nf4')}",
                f"  Compute dtype:      {self._get_compute_dtype()}",
                f"  Double quant:       {self._bnb_config.get('bnb_4bit_use_double_quant', True)}",
            ]

        if self.is_quantized:
            lines += [
                "",
                "  Note: Quantized models require bitsandbytes.",
                "  Install: pip install bitsandbytes",
            ]

        lines.append("=" * 50)
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"QuantizationManager(type={self.quantization_type})"
