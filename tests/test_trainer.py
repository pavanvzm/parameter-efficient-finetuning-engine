"""Tests for the training pipeline."""

from unittest.mock import MagicMock, PropertyMock, patch

import pytest
from omegaconf import DictConfig, OmegaConf

from src.training.callbacks import (
    CheckpointCallback,
    EarlyStoppingCallback,
    GpuMemoryCallback,
    ProgressCallback,
)
from src.training.trainer import PEFTTrainer


@pytest.fixture
def minimal_config() -> DictConfig:
    """Create a minimal configuration for testing."""
    return OmegaConf.create({
        "project": {"name": "test", "output_dir": "./test_outputs", "seed": 42},
        "model": {
            "model_id": "gpt2",
            "model_type": "gpt2",
            "gradient_checkpointing": False,
            "tokenizer": {
                "padding_side": "right",
                "truncation_side": "right",
                "max_length": 128,
                "use_fast": True,
            },
            "trust_remote_code": False,
        },
        "peft": {
            "method": "lora",
            "lora": {
                "r": 8,
                "lora_alpha": 16,
                "lora_dropout": 0.05,
                "target_modules": None,
                "bias": "none",
                "task_type": "CAUSAL_LM",
                "init_lora_weights": True,
            },
            "adalora": {},
            "prefix_tuning": {},
        },
        "quantization": {
            "type": "none",
            "bitsandbytes": {
                "bnb_4bit_compute_dtype": "bfloat16",
                "bnb_4bit_quant_type": "nf4",
                "bnb_4bit_use_double_quant": True,
            },
        },
        "unsloth": {"enabled": False, "max_seq_length": 128},
        "training": {
            "output_dir": "./test_outputs",
            "per_device_train_batch_size": 1,
            "per_device_eval_batch_size": 1,
            "gradient_accumulation_steps": 1,
            "learning_rate": 1e-4,
            "lr_scheduler_type": "cosine",
            "num_train_epochs": 1,
            "max_steps": 2,
            "bf16": True,
            "fp16": False,
            "logging_steps": 1,
            "save_steps": 10,
            "save_total_limit": 1,
            "evaluation_strategy": "steps",
            "eval_steps": 10,
            "report_to": [],
            "dataloader_num_workers": 0,
            "remove_unused_columns": False,
            "log_level": "error",
            "early_stopping_patience": 2,
            "early_stopping_threshold": 0.01,
            "metric_for_best_model": "eval_loss",
            "greater_is_better": False,
            "load_best_model_at_end": True,
            "disable_tqdm": True,
        },
        "data": {
            "dataset_id": "yahma/alpaca-cleaned",
            "format": "alpaca",
            "streaming": False,
            "max_train_samples": 10,
            "max_eval_samples": 5,
            "preprocessing_num_workers": 1,
            "columns": {
                "instruction": "instruction",
                "input": "input",
                "output": "output",
            },
            "validation_split": "validation",
            "test_split": "test",
        },
        "wandb": {"enabled": False},
        "evaluation": {
            "metrics": ["perplexity"],
            "generation": {
                "max_new_tokens": 32,
                "do_sample": False,
                "temperature": 0.7,
            },
        },
        "api": {"host": "0.0.0.0", "port": 8000},
        "hardware": {"gpu_memory_utilization": 0.9, "fallback_to_cpu": True},
    })


class TestEarlyStoppingCallback:
    """Test suite for EarlyStoppingCallback."""

    def test_init(self):
        """Test initialization."""
        callback = EarlyStoppingCallback(patience=3, threshold=0.01)
        assert callback.patience == 3
        assert callback.threshold == 0.01

    def test_no_improvement_triggers_stop(self):
        """Test that no improvement triggers early stopping."""
        callback = EarlyStoppingCallback(patience=2, threshold=0.01)

        # Mock trainer state
        class MockState:
            global_step = 100

        class MockControl:
            should_training_stop = False

        control = MockControl()
        state = MockState()

        # First evaluation - sets baseline
        callback.on_evaluate(None, state, control, metrics={"eval_loss": 1.0})
        assert not control.should_training_stop

        # Second evaluation - no improvement
        callback.on_evaluate(None, state, control, metrics={"eval_loss": 1.0})
        assert not control.should_training_stop

        # Third evaluation - still no improvement, triggers stop
        callback.on_evaluate(None, state, control, metrics={"eval_loss": 1.0})
        assert control.should_training_stop

    def test_improvement_resets_counter(self):
        """Test that improvement resets the patience counter."""
        callback = EarlyStoppingCallback(patience=2, threshold=0.1)

        class MockState:
            global_step = 100

        class MockControl:
            should_training_stop = False

        control = MockControl()
        state = MockState()

        # Baseline
        callback.on_evaluate(None, state, control, metrics={"eval_loss": 1.0})

        # Improvement
        callback.on_evaluate(None, state, control, metrics={"eval_loss": 0.5})
        assert not control.should_training_stop

        # No improvement, but only 1/2
        callback.on_evaluate(None, state, control, metrics={"eval_loss": 0.5})
        assert not control.should_training_stop

        # 2/2 - should stop
        callback.on_evaluate(None, state, control, metrics={"eval_loss": 0.5})
        assert control.should_training_stop


class TestGpuMemoryCallback:
    """Test suite for GpuMemoryCallback."""

    def test_init(self):
        """Test initialization."""
        callback = GpuMemoryCallback(log_freq=10)
        assert callback.log_freq == 10

    def test_logging_no_gpu(self):
        """Test logging when no GPU available."""
        callback = GpuMemoryCallback(log_freq=1)

        class MockState:
            global_step = 1

        class MockControl:
            pass

        # Should not raise
        callback.on_step_end(None, MockState(), MockControl())


class TestProgressCallback:
    """Test suite for ProgressCallback."""

    def test_init(self):
        """Test initialization."""
        callback = ProgressCallback()
        assert callback._start_time is None

    def test_train_begin(self):
        """Test training start logging."""
        callback = ProgressCallback()

        class MockState:
            max_steps = 100
            num_train_examples = 1000

        class MockControl:
            pass

        result = callback.on_train_begin(None, MockState(), MockControl())
        assert result is not None


class TestCheckpointCallback:
    """Test suite for CheckpointCallback."""

    def test_init(self):
        """Test initialization."""
        callback = CheckpointCallback(
            output_dir="./outputs",
            save_total_limit=3,
            metric_name="eval_loss",
            greater_is_better=False,
        )
        assert callback.save_total_limit == 3
        assert callback.metric_name == "eval_loss"

    def test_best_metric_tracking(self):
        """Test best metric tracking."""
        callback = CheckpointCallback(output_dir="./outputs")

        class MockState:
            global_step = 100

        class MockControl:
            pass

        # First evaluation
        callback.on_evaluate(
            None, MockState(), MockControl(),
            metrics={"eval_loss": 1.0},
            best_model_checkpoint="checkpoint-100",
        )
        assert callback._best_metric == 1.0

        # Better metric
        callback.on_evaluate(
            None, MockState(), MockControl(),
            metrics={"eval_loss": 0.5},
            best_model_checkpoint="checkpoint-200",
        )
        assert callback._best_metric == 0.5


class TestPEFTTrainer:
    """Test suite for PEFTTrainer (basic initialization)."""

    def test_init(self, minimal_config: DictConfig):
        """Test initialization."""
        trainer = PEFTTrainer(minimal_config)
        assert trainer is not None
        assert not trainer.prepared
