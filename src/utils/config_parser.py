"""Configuration parser for YAML-based configuration with environment variable overrides.

Uses OmegaConf under the hood for flexible merging of defaults,
model-specific configs, env vars, and CLI overrides.
"""

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import yaml
from omegaconf import DictConfig, ListConfig, OmegaConf

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


ENV_VAR_PREFIX = "PEFT_"
ENV_VAR_PATTERN = re.compile(r"\$\{([^}]+)\}")


def _resolve_env_vars(value: Any) -> Any:
    """Recursively resolve ``${ENV_VAR}`` placeholders in config values.

    Args:
        value: Config value that may contain env var references.

    Returns:
        Resolved value with env vars substituted.
    """
    if isinstance(value, str):
        def _replace(match: re.Match) -> str:
            var_name = match.group(1)
            resolved = os.environ.get(var_name, "")
            if not resolved:
                logger.warning(
                    "Environment variable '%s' referenced in config but not set",
                    var_name,
                )
            return resolved
        return ENV_VAR_PATTERN.sub(_replace, value)
    elif isinstance(value, dict):
        return {k: _resolve_env_vars(v) for k, v in value.items()}
    elif isinstance(value, list):
        return [_resolve_env_vars(v) for v in value]
    return value


def _env_to_omegaconf(prefix: str = ENV_VAR_PREFIX) -> DictConfig:
    """Convert environment variables with a given prefix to an OmegaConf node.

    Args:
        prefix: Env var prefix (default ``PEFT_``).

    Returns:
        OmegaConf DictConfig with nested keys from env vars.
    """
    config_dict: Dict[str, Any] = {}
    for key, value in sorted(os.environ.items()):
        if not key.startswith(prefix):
            continue
        # Strip prefix and split on __ for nesting
        nested_key = key[len(prefix):].lower()
        parts = nested_key.split("__")

        current = config_dict
        for part in parts[:-1]:
            if part not in current:
                current[part] = {}
            current = current[part]

        # Attempt type coercion
        last_key = parts[-1]
        if value in ("true", "True", "yes"):
            current[last_key] = True
        elif value in ("false", "False", "no"):
            current[last_key] = False
        elif value == "null":
            current[last_key] = None
        else:
            try:
                if "." in value:
                    current[last_key] = float(value)
                else:
                    current[last_key] = int(value)
            except ValueError:
                current[last_key] = value

    return OmegaConf.create(config_dict)


def load_config(
    config_path: Optional[Union[str, Path]] = None,
    model_config: Optional[str] = None,
    cli_overrides: Optional[List[str]] = None,
) -> DictConfig:
    """Load and merge configuration from multiple sources.

    Priority (highest wins):
        1. CLI overrides (``key=value``)
        2. Environment variables (``PEFT_*``)
        3. Model-specific config
        4. Default config file
        5. Built-in defaults

    Args:
        config_path: Path to a custom config YAML file.
        model_config: Model identifier (e.g. ``llama2_7b``) to load
            model-specific overrides from ``config/model_configs/``.
        cli_overrides: List of ``key=value`` strings for CLI overrides.

    Returns:
        Merged OmegaConf DictConfig.
    """
    # 1. Built-in defaults (hard-coded minimal baseline)
    base_config = OmegaConf.create(_get_builtin_defaults())

    # 2. Default config file
    default_config_path = (
        Path(__file__).resolve().parent.parent.parent
        / "config"
        / "default_config.yaml"
    )
    if default_config_path.exists():
        file_config = OmegaConf.load(str(default_config_path))
        base_config = OmegaConf.merge(base_config, file_config)
        logger.info("Loaded default config from %s", default_config_path)

    # 3. Custom config path (overrides defaults)
    if config_path:
        config_file = Path(config_path)
        if config_file.exists():
            custom_config = OmegaConf.load(str(config_file))
            base_config = OmegaConf.merge(base_config, custom_config)
            logger.info("Loaded custom config from %s", config_path)
        else:
            logger.warning("Config file not found: %s", config_path)

    # 4. Model-specific config
    if model_config:
        model_config_path = (
            Path(__file__).resolve().parent.parent.parent
            / "config"
            / "model_configs"
            / f"{model_config}.yaml"
        )
        if model_config_path.exists():
            model_cfg = OmegaConf.load(str(model_config_path))
            base_config = OmegaConf.merge(base_config, model_cfg)
            logger.info("Loaded model config: %s", model_config)
        else:
            logger.warning(
                "Model config not found: %s (tried %s)",
                model_config,
                model_config_path,
            )

    # 5. Resolve env var placeholders in config values
    base_config = OmegaConf.to_container(base_config, resolve=True)
    base_config = _resolve_env_vars(base_config)
    base_config = OmegaConf.create(base_config)

    # 6. Environment variable overrides
    env_config = _env_to_omegaconf(prefix=ENV_VAR_PREFIX)
    if env_config:
        base_config = OmegaConf.merge(base_config, env_config)
        logger.info("Applied %d env var overrides", len(OmegaConf.to_container(env_config)))

    # 7. CLI overrides
    if cli_overrides:
        for override in cli_overrides:
            if "=" not in override:
                logger.warning("Skipping malformed CLI override: %s", override)
                continue
            key, value = override.split("=", 1)
            OmegaConf.update(base_config, key, value, merge=True)
            logger.info("Applied CLI override: %s = %s", key, value)

    return base_config


def save_config(config: DictConfig, path: Union[str, Path]) -> None:
    """Save a configuration to a YAML file.

    Args:
        config: OmegaConf configuration to save.
        path: Output file path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        OmegaConf.save(config, f)
    logger.info("Config saved to %s", path)


def flatten_config(
    config: DictConfig,
    parent_key: str = "",
    sep: str = ".",
) -> Dict[str, Any]:
    """Flatten a nested config into dot-separated key-value pairs.

    Args:
        config: Nested OmegaConf configuration.
        parent_key: Internal key prefix for recursion.
        sep: Separator between nested keys.

    Returns:
        Flat dictionary with dot-separated keys.
    """
    items: Dict[str, Any] = {}
    for key, value in config.items():
        new_key = f"{parent_key}{sep}{key}" if parent_key else key
        if isinstance(value, (DictConfig, dict)):
            items.update(flatten_config(value, new_key, sep=sep))
        else:
            items[new_key] = value
    return items


def validate_config(config: DictConfig) -> Tuple[bool, List[str]]:
    """Validate configuration for required fields and type correctness.

    Args:
        config: Configuration to validate.

    Returns:
        Tuple of ``(is_valid, list_of_errors)``.
    """
    errors: List[str] = []

    # Required top-level keys
    required_keys = ["model", "peft", "training", "data"]
    for key in required_keys:
        if key not in config:
            errors.append(f"Missing required config section: '{key}'")

    # Model validation
    if "model" in config:
        if config.model.get("model_id") is None:
            errors.append("'model.model_id' is required")

    # PEFT validation
    if "peft" in config:
        valid_methods = {"lora", "qlora", "adalora", "prefix_tuning"}
        method = config.peft.get("method", "qlora")
        if method not in valid_methods:
            errors.append(
                f"Invalid PEFT method: '{method}'. "
                f"Must be one of: {', '.join(sorted(valid_methods))}"
            )

    # Training validation
    if "training" in config:
        lr = config.training.get("learning_rate")
        if lr is not None and lr <= 0:
            errors.append("'training.learning_rate' must be positive")
        batch_size = config.training.get("per_device_train_batch_size")
        if batch_size is not None and batch_size < 1:
            errors.append(
                "'training.per_device_train_batch_size' must be >= 1"
            )

    # Quantization validation
    if "quantization" in config:
        qtype = config.quantization.get("type", "none")
        if qtype not in ("4bit", "8bit", "none"):
            errors.append(
                f"Invalid quantization type: '{qtype}'. "
                "Must be '4bit', '8bit', or 'none'"
            )

    return len(errors) == 0, errors


def _get_builtin_defaults() -> Dict[str, Any]:
    """Return minimal built-in defaults when no config file exists."""
    return {
        "project": {"name": "peft-finetuning", "output_dir": "./outputs/", "seed": 42},
        "model": {
            "model_id": "meta-llama/Llama-2-7b-hf",
            "model_type": "llama",
            "gradient_checkpointing": True,
            "tokenizer": {
                "padding_side": "right",
                "truncation_side": "right",
                "max_length": 2048,
            },
        },
        "peft": {
            "method": "qlora",
            "lora": {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "bias": "none"},
        },
        "quantization": {
            "type": "4bit",
            "bitsandbytes": {
                "load_in_4bit": True,
                "bnb_4bit_compute_dtype": "bfloat16",
                "bnb_4bit_quant_type": "nf4",
                "bnb_4bit_use_double_quant": True,
            },
        },
        "unsloth": {"enabled": True, "max_seq_length": 2048},
        "training": {
            "output_dir": "./outputs/",
            "per_device_train_batch_size": 4,
            "per_device_eval_batch_size": 4,
            "gradient_accumulation_steps": 4,
            "learning_rate": 2.0e-4,
            "lr_scheduler_type": "cosine",
            "num_train_epochs": 3,
            "bf16": True,
            "logging_steps": 10,
            "save_steps": 500,
            "save_total_limit": 3,
            "report_to": ["wandb"],
            "dataloader_num_workers": 4,
        },
        "data": {
            "dataset_id": "yahma/alpaca-cleaned",
            "format": "alpaca",
        },
        "wandb": {
            "enabled": True,
            "project": "peft-finetuning-engine",
            "log_model": "all",
        },
        "evaluation": {
            "metrics": ["perplexity", "bleu", "rouge"],
            "generation": {
                "max_new_tokens": 256,
                "do_sample": True,
                "temperature": 0.7,
            },
        },
        "api": {
            "host": "0.0.0.0",
            "port": 8000,
            "max_batch_size": 8,
        },
        "hardware": {
            "gpu_memory_utilization": 0.9,
            "fallback_to_cpu": False,
        },
    }
