"""PEFT configuration manager supporting multiple fine-tuning methods.

Implements the Strategy pattern for PEFT method selection.
Supports LoRA, QLoRA, AdaLoRA, and Prefix Tuning with
fully configurable hyperparameters.
"""

from typing import Any, Dict, List, Optional

from omegaconf import DictConfig
from peft import (
    AdaLoraConfig,
    LoraConfig,
    PrefixTuningConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from peft.utils.config import PeftConfig
from transformers import PreTrainedModel

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class PEFTConfigurator:
    """Configures and applies PEFT methods to a base model.

    Supports:
    - **LoRA**: Low-Rank Adaptation (Hu et al., 2021)
    - **QLoRA**: Quantized LoRA (Dettmers et al., 2023)
    - **AdaLoRA**: Adaptive Budget Allocation (Zhang et al., 2023)
    - **Prefix Tuning**: Continuous Prefix Prompts (Li & Liang, 2021)

    Usage:
        >>> configurator = PEFTConfigurator(config)
        >>> peft_config = configurator.get_config()
        >>> model = configurator.apply_peft(base_model)
    """

    PEFT_METHODS = {"lora", "qlora", "adalora", "prefix_tuning"}

    # Default target modules for known model architectures
    DEFAULT_TARGET_MODULES: Dict[str, List[str]] = {
        "llama": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "mistral": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "gemma": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "falcon": ["query_key_value", "dense"],
        "mixtral": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "phi": ["q_proj", "k_proj", "v_proj", "dense"],
        "phi3": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "qwen2": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "stablelm": ["q_proj", "k_proj", "v_proj", "o_proj"],
    }

    def __init__(self, config: DictConfig) -> None:
        """Initialize the PEFT configurator.

        Args:
            config: OmegaConf configuration with ``peft`` section.
        """
        self._config = config
        self._peft_config = config.get("peft", {})
        self._method: str = self._peft_config.get("method", "qlora")
        self._model_type: str = config.get("model", {}).get("model_type", "llama")

        if self._method not in self.PEFT_METHODS:
            raise ValueError(
                f"Unknown PEFT method '{self._method}'. "
                f"Must be one of: {sorted(self.PEFT_METHODS)}"
            )

    def get_config(self) -> PeftConfig:
        """Get the PEFT configuration for the selected method.

        Returns:
            Configured PeftConfig instance (LoraConfig, AdaLoraConfig,
            or PrefixTuningConfig).
        """
        method_map = {
            "lora": self._build_lora_config,
            "qlora": self._build_lora_config,  # QLoRA uses LoraConfig + quantization
            "adalora": self._build_adalora_config,
            "prefix_tuning": self._build_prefix_tuning_config,
        }

        builder = method_map.get(self._method)
        if builder is None:
            raise ValueError(f"Unsupported PEFT method: {self._method}")

        return builder()

    def apply_peft(self, model: PreTrainedModel) -> PreTrainedModel:
        """Apply PEFT configuration to a base model.

        For QLoRA, this also prepares the model for k-bit training
        (freezing base layers, adding gradient checkpointing).

        Args:
            model: Base pre-trained model.

        Returns:
            PEFT-wrapped model with trainable adapter layers.
        """
        peft_config = self.get_config()

        # For QLoRA, prepare model for k-bit training
        if self._method == "qlora":
            logger.info("Preparing model for k-bit (QLoRA) training...")
            model = prepare_model_for_kbit_training(
                model,
                use_gradient_checkpointing=self._config.get(
                    "model", {}
                ).get("gradient_checkpointing", True),
                gradient_checkpointing_kwargs={"use_reentrant": False},
            )

        # Apply PEFT
        logger.info("Applying PEFT method '%s'...", self._method)
        model = get_peft_model(model, peft_config)

        # Print parameter summary
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )
        logger.info(
            "PEFT applied: trainable params=%d (%.2f%% of %d)",
            trainable_params,
            100.0 * trainable_params / total_params if total_params > 0 else 0.0,
            total_params,
        )

        return model

    def _build_lora_config(self) -> LoraConfig:
        """Build a LoRA configuration.

        Returns:
            LoraConfig with parameters from the configuration.
        """
        lora_params = self._peft_config.get("lora", {})

        # Auto-detect target modules if not specified
        target_modules = lora_params.get("target_modules")
        if target_modules is None:
            target_modules = self.DEFAULT_TARGET_MODULES.get(
                self._model_type,
                ["q_proj", "v_proj"],  # Safe fallback
            )
            logger.info(
                "Auto-detected target modules for '%s': %s",
                self._model_type,
                target_modules,
            )

        return LoraConfig(
            r=lora_params.get("r", 16),
            lora_alpha=lora_params.get("lora_alpha", 32),
            lora_dropout=lora_params.get("lora_dropout", 0.05),
            target_modules=target_modules,
            bias=lora_params.get("bias", "none"),
            task_type=lora_params.get("task_type", "CAUSAL_LM"),
            modules_to_save=lora_params.get("modules_to_save", None),
            layers_to_transform=lora_params.get("layers_to_transform", None),
            fan_in_fan_out=lora_params.get("fan_in_fan_out", False),
            enable_lora=lora_params.get("enable_lora", None),
            use_rslora=lora_params.get("use_rslora", True),
            init_lora_weights=lora_params.get("init_lora_weights", True),
        )

    def _build_adalora_config(self) -> AdaLoraConfig:
        """Build an AdaLoRA configuration.

        AdaLoRA adaptively allocates the parameter budget across
        layers based on importance scoring, achieving better
        performance under the same total rank budget.

        Returns:
            AdaLoraConfig with parameters from the configuration.
        """
        adalora_params = self._peft_config.get("adalora", {})
        lora_params = self._peft_config.get("lora", {})

        target_modules = lora_params.get("target_modules")
        if target_modules is None:
            target_modules = self.DEFAULT_TARGET_MODULES.get(
                self._model_type, ["q_proj", "v_proj"]
            )

        return AdaLoraConfig(
            init_r=adalora_params.get("init_r", 12),
            target_r=adalora_params.get("target_r", 8),
            beta1=adalora_params.get("beta1", 0.85),
            beta2=adalora_params.get("beta2", 0.85),
            tfinal=adalora_params.get("tfinal", 0),
            deltaT=adalora_params.get("deltaT", 10),
            lora_alpha=lora_params.get("lora_alpha", 32),
            lora_dropout=lora_params.get("lora_dropout", 0.05),
            target_modules=target_modules,
            task_type=lora_params.get("task_type", "CAUSAL_LM"),
            orth_reg_weight=adalora_params.get("orth_reg_weight", 0.5),
        )

    def _build_prefix_tuning_config(self) -> PrefixTuningConfig:
        """Build a Prefix Tuning configuration.

        Prefix Tuning prepends learnable continuous vectors (virtual
        tokens) to the input, keeping the base model frozen.

        Returns:
            PrefixTuningConfig with parameters from the configuration.
        """
        prefix_params = self._peft_config.get("prefix_tuning", {})

        return PrefixTuningConfig(
            num_virtual_tokens=prefix_params.get("num_virtual_tokens", 20),
            prefix_projection=prefix_params.get("prefix_projection", True),
            encoder_hidden_size=prefix_params.get("encoder_hidden_size", 512),
            prefix_dropout=prefix_params.get("prefix_dropout", 0.1),
            task_type="CAUSAL_LM",
        )

    def get_method_info(self) -> Dict[str, Any]:
        """Get information about the selected PEFT method.

        Returns:
            Dictionary with method description and parameters.
        """
        method_info = {
            "lora": {
                "description": (
                    "Low-Rank Adaptation - Decomposes weight updates into "
                    "low-rank matrices A and B"
                ),
                "paper": "LoRA: Low-Rank Adaptation of Large Language Models (Hu et al., 2021)",
                "memory_savings": "~70% vs full fine-tuning",
                "performance": ">95% of full fine-tuning quality",
            },
            "qlora": {
                "description": (
                    "Quantized LoRA - Combines 4-bit NormalFloat quantization "
                    "with LoRA adapters"
                ),
                "paper": "QLoRA: Efficient Finetuning of Quantized LLMs (Dettmers et al., 2023)",
                "memory_savings": "~90% vs full fine-tuning",
                "performance": ">99% of full fine-tuning quality",
            },
            "adalora": {
                "description": (
                    "Adaptive LoRA - Dynamically allocates rank budget across "
                    "layers based on importance"
                ),
                "paper": "AdaLoRA: Adaptive Budget Allocation for PEFT (Zhang et al., 2023)",
                "memory_savings": "~75% vs full fine-tuning",
                "performance": "Comparable or better than LoRA at same budget",
            },
            "prefix_tuning": {
                "description": (
                    "Prefix Tuning - Prepends learnable continuous prompts "
                    "to the input embeddings"
                ),
                "paper": "Prefix-Tuning: Optimizing Continuous Prompts (Li & Liang, 2021)",
                "memory_savings": "~85% vs full fine-tuning",
                "performance": "~90% of full fine-tuning quality",
            },
        }

        return method_info.get(self._method, {})

    @property
    def method(self) -> str:
        """The active PEFT method."""
        return self._method

    @method.setter
    def method(self, method: str) -> None:
        """Change the PEFT method."""
        if method not in self.PEFT_METHODS:
            raise ValueError(f"Unsupported PEFT method: {method}")
        self._method = method

    def __repr__(self) -> str:
        return f"PEFTConfigurator(method={self._method}, model_type={self._model_type})"
