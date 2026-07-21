"""Tests for PEFT configuration module."""

from unittest.mock import MagicMock, patch

import pytest
from omegaconf import DictConfig, OmegaConf
from peft import AdaLoraConfig, LoraConfig, PrefixTuningConfig

from src.models.peft_configurator import PEFTConfigurator


@pytest.fixture
def lora_config() -> DictConfig:
    """Config for LoRA."""
    return OmegaConf.create({
        "peft": {
            "method": "lora",
            "lora": {
                "r": 16,
                "lora_alpha": 32,
                "lora_dropout": 0.05,
                "target_modules": None,
                "bias": "none",
                "task_type": "CAUSAL_LM",
                "modules_to_save": None,
                "layers_to_transform": None,
                "fan_in_fan_out": False,
                "enable_lora": None,
                "init_lora_weights": True,
            },
            "adalora": {
                "init_r": 12,
                "target_r": 8,
                "beta1": 0.85,
                "beta2": 0.85,
                "tfinal": 0,
                "deltaT": 10,
                "orth_reg_weight": 0.5,
            },
            "prefix_tuning": {
                "num_virtual_tokens": 20,
                "prefix_projection": True,
                "encoder_hidden_size": 512,
                "prefix_dropout": 0.1,
            },
        },
        "model": {"model_type": "llama"},
    })


@pytest.fixture
def qlora_config(lora_config: DictConfig) -> DictConfig:
    """Config for QLoRA."""
    config = lora_config.copy()
    config.peft.method = "qlora"
    return config


@pytest.fixture
def adalora_config(lora_config: DictConfig) -> DictConfig:
    """Config for AdaLoRA."""
    config = lora_config.copy()
    config.peft.method = "adalora"
    return config


@pytest.fixture
def prefix_tuning_config(lora_config: DictConfig) -> DictConfig:
    """Config for Prefix Tuning."""
    config = lora_config.copy()
    config.peft.method = "prefix_tuning"
    return config


class TestPEFTConfigurator:
    """Test suite for PEFTConfigurator."""

    def test_init_lora(self, lora_config: DictConfig):
        """Test initialization with LoRA."""
        configurator = PEFTConfigurator(lora_config)
        assert configurator.method == "lora"
        assert configurator._model_type == "llama"

    def test_init_qlora(self, qlora_config: DictConfig):
        """Test initialization with QLoRA."""
        configurator = PEFTConfigurator(qlora_config)
        assert configurator.method == "qlora"

    def test_init_adalora(self, adalora_config: DictConfig):
        """Test initialization with AdaLoRA."""
        configurator = PEFTConfigurator(adalora_config)
        assert configurator.method == "adalora"

    def test_init_prefix_tuning(self, prefix_tuning_config: DictConfig):
        """Test initialization with Prefix Tuning."""
        configurator = PEFTConfigurator(prefix_tuning_config)
        assert configurator.method == "prefix_tuning"

    def test_init_invalid_method(self, lora_config: DictConfig):
        """Test invalid method raises error."""
        lora_config.peft.method = "invalid_method"
        with pytest.raises(ValueError, match="Unknown PEFT method"):
            PEFTConfigurator(lora_config)

    def test_get_lora_config(self, lora_config: DictConfig):
        """Test generating LoRA config."""
        configurator = PEFTConfigurator(lora_config)
        peft_config = configurator.get_config()

        assert isinstance(peft_config, LoraConfig)
        assert peft_config.r == 16
        assert peft_config.lora_alpha == 32
        assert peft_config.lora_dropout == 0.05
        assert peft_config.task_type == "CAUSAL_LM"

    def test_get_adalora_config(self, adalora_config: DictConfig):
        """Test generating AdaLoRA config."""
        configurator = PEFTConfigurator(adalora_config)
        peft_config = configurator.get_config()

        assert isinstance(peft_config, AdaLoraConfig)
        assert peft_config.init_r == 12
        assert peft_config.target_r == 8

    def test_get_prefix_tuning_config(self, prefix_tuning_config: DictConfig):
        """Test generating Prefix Tuning config."""
        configurator = PEFTConfigurator(prefix_tuning_config)
        peft_config = configurator.get_config()

        assert isinstance(peft_config, PrefixTuningConfig)
        assert peft_config.num_virtual_tokens == 20
        assert peft_config.prefix_projection is True

    def test_auto_detect_target_modules(self, lora_config: DictConfig):
        """Test auto-detection of target modules."""
        configurator = PEFTConfigurator(lora_config)
        lora_config.peft.lora.target_modules = None

        peft_config = configurator.get_config()
        assert peft_config.target_modules is not None
        assert "q_proj" in peft_config.target_modules

    def test_custom_target_modules(self, lora_config: DictConfig):
        """Test custom target modules."""
        custom_modules = ["q_proj", "v_proj"]
        lora_config.peft.lora.target_modules = custom_modules

        configurator = PEFTConfigurator(lora_config)
        peft_config = configurator.get_config()

        assert peft_config.target_modules == custom_modules

    def test_set_method(self, lora_config: DictConfig):
        """Test changing PEFT method."""
        configurator = PEFTConfigurator(lora_config)
        assert configurator.method == "lora"

        configurator.method = "adalora"
        assert configurator.method == "adalora"

    def test_set_method_invalid(self, lora_config: DictConfig):
        """Test setting invalid method."""
        configurator = PEFTConfigurator(lora_config)
        with pytest.raises(ValueError):
            configurator.method = "invalid"

    def test_get_method_info(self, lora_config: DictConfig):
        """Test method information."""
        configurator = PEFTConfigurator(lora_config)
        info = configurator.get_method_info()

        assert "description" in info
        assert "paper" in info
        assert "LoRA" in info["description"]

    def test_get_method_info_adalora(self, adalora_config: DictConfig):
        """Test AdaLoRA method information."""
        configurator = PEFTConfigurator(adalora_config)
        info = configurator.get_method_info()

        assert "AdaLoRA" in info["description"]

    def test_repr(self, lora_config: DictConfig):
        """Test string representation."""
        configurator = PEFTConfigurator(lora_config)
        assert "lora" in repr(configurator)
        assert "llama" in repr(configurator)

    @patch("src.models.peft_configurator.get_peft_model")
    @patch("src.models.peft_configurator.prepare_model_for_kbit_training")
    def test_apply_peft_qlora(
        self, mock_prepare, mock_get_peft, qlora_config: DictConfig
    ):
        """Test applying QLoRA PEFT."""
        mock_model = MagicMock()
        mock_get_peft.return_value = mock_model
        mock_prepare.return_value = mock_model

        # Count parameters on mock
        mock_model.parameters.return_value = [MagicMock(numel=lambda: 100)]

        configurator = PEFTConfigurator(qlora_config)
        result = configurator.apply_peft(mock_model)

        assert result is not None
        mock_prepare.assert_called_once()
        mock_get_peft.assert_called_once()
