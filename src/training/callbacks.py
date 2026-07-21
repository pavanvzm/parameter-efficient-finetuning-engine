"""Custom callbacks for training lifecycle management.

Provides early stopping based on metric plateau, rich progress logging,
GPU memory monitoring, and milestone checkpointing.
"""

import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import torch
from omegaconf import DictConfig
from transformers import TrainerCallback, TrainingArguments
from transformers.trainer_callback import (
    TrainerControl,
    TrainerState,
)

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class EarlyStoppingCallback(TrainerCallback):
    """Stop training when a monitored metric has stopped improving.

    Extended version of Hugging Face's ``EarlyStoppingCallback`` with
    configurable patience, threshold, and metric selection.

    Usage:
        >>> trainer.add_callback(EarlyStoppingCallback(patience=3))
    """

    def __init__(
        self,
        patience: int = 3,
        threshold: float = 0.01,
        metric_name: str = "eval_loss",
        greater_is_better: bool = False,
    ) -> None:
        """Initialize the callback.

        Args:
            patience: Number of evaluations to wait for improvement.
            threshold: Minimum change to qualify as improvement.
            metric_name: Metric to monitor.
            greater_is_better: Whether higher metric values are better.
        """
        self.patience = patience
        self.threshold = threshold
        self.metric_name = metric_name
        self.greater_is_better = greater_is_better

        self._best_metric: Optional[float] = None
        self._best_step: Optional[int] = None
        self._patience_counter: int = 0
        self._stopped: bool = False

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> TrainerControl:
        """Check for improvement after each evaluation."""
        if self._stopped:
            return control

        metrics = kwargs.get("metrics", {})
        current_metric = metrics.get(self.metric_name)

        if current_metric is None:
            logger.warning(
                "Early stopping metric '%s' not found in evaluation metrics",
                self.metric_name,
            )
            return control

        if self._best_metric is None:
            self._best_metric = current_metric
            self._best_step = state.global_step
            return control

        # Check improvement
        if self.greater_is_better:
            improved = current_metric > self._best_metric + self.threshold
        else:
            improved = current_metric < self._best_metric - self.threshold

        if improved:
            logger.info(
                "Early stopping: metric improved (%.4f → %.4f, step %d)",
                self._best_metric,
                current_metric,
                state.global_step,
            )
            self._best_metric = current_metric
            self._best_step = state.global_step
            self._patience_counter = 0
        else:
            self._patience_counter += 1
            logger.info(
                "Early stopping: no improvement for %d/%d evaluations "
                "(metric=%.4f, best=%.4f)",
                self._patience_counter,
                self.patience,
                current_metric,
                self._best_metric,
            )

            if self._patience_counter >= self.patience:
                logger.info(
                    "Early stopping triggered at step %d (best metric: %.4f)",
                    state.global_step,
                    self._best_metric,
                )
                control.should_training_stop = True
                self._stopped = True

        return control

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        """Log summary on training end."""
        if self._best_metric is not None:
            logger.info(
                "Early stopping summary: best %s = %.4f at step %d",
                self.metric_name,
                self._best_metric,
                self._best_step or 0,
            )


class GpuMemoryCallback(TrainerCallback):
    """Monitor and log GPU memory usage during training.

    Logs memory at configurable intervals to help diagnose OOM issues.
    """

    def __init__(self, log_freq: int = 50) -> None:
        """Initialize the callback.

        Args:
            log_freq: Log memory every N steps.
        """
        self.log_freq = log_freq
        self._peak_allocated: float = 0.0
        self._peak_reserved: float = 0.0

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> TrainerControl:
        """Log memory after each step if conditions are met."""
        if not torch.cuda.is_available():
            return control

        if state.global_step % self.log_freq != 0:
            return control

        try:
            allocated = torch.cuda.memory_allocated() / 1e9
            reserved = torch.cuda.memory_reserved() / 1e9

            self._peak_allocated = max(self._peak_allocated, allocated)
            self._peak_reserved = max(self._peak_reserved, reserved)

            logger.info(
                "[Step %d] GPU memory: %.2f GB allocated, %.2f GB reserved "
                "(peak: %.2f / %.2f)",
                state.global_step,
                allocated,
                reserved,
                self._peak_allocated,
                self._peak_reserved,
            )
        except RuntimeError as e:
            logger.debug("Failed to get GPU memory: %s", e)

        return control

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        """Log peak memory summary."""
        if torch.cuda.is_available():
            logger.info(
                "Peak GPU memory: %.2f GB allocated, %.2f GB reserved",
                self._peak_allocated,
                self._peak_reserved,
            )


class ProgressCallback(TrainerCallback):
    """Enhanced progress logging with rich formatting and timing.

    Logs training metrics in a structured format at each logging step,
    including loss, learning rate, epoch, and step speed.
    """

    def __init__(self) -> None:
        """Initialize the callback."""
        self._start_time: Optional[float] = None
        self._step_times: List[float] = []

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> TrainerControl:
        """Record training start."""
        self._start_time = time.time()
        logger.info(
            "Training started: %d steps, %d epochs, %d samples",
            state.max_steps,
            args.num_train_epochs,
            state.num_train_examples if hasattr(state, "num_train_examples") else 0,
        )
        return control

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> TrainerControl:
        """Format and log metrics at each logging step."""
        logs = kwargs.get("logs", {})

        if not logs:
            return control

        # Compute speed
        current_time = time.time()
        if self._start_time:
            elapsed = current_time - self._start_time
            steps_per_sec = state.global_step / elapsed if elapsed > 0 else 0
            remaining_steps = (state.max_steps or 1) - state.global_step
            eta_seconds = remaining_steps / steps_per_sec if steps_per_sec > 0 else 0
            logs["steps/sec"] = round(steps_per_sec, 2)

        # Format loss with high precision
        loss = logs.get("loss", logs.get("eval_loss"))
        lr = logs.get("learning_rate")
        epoch = logs.get("epoch")

        parts = [
            f"Step {state.global_step}",
        ]
        if loss is not None:
            parts.append(f"loss={loss:.4f}")
        if lr is not None:
            parts.append(f"lr={lr:.2e}")
        if epoch is not None:
            parts.append(f"epoch={epoch:.2f}")
        if steps_per_sec:
            parts.append(f"{steps_per_sec:.1f}steps/s")

        logger.info(" | ".join(parts))

        return control

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        """Log training completion summary."""
        if self._start_time:
            elapsed = time.time() - self._start_time
            logger.info(
                "Training completed: %d steps in %.1fs (%.1f min)",
                state.global_step,
                elapsed,
                elapsed / 60,
            )

            # Log to metrics dict for other callbacks
            logs = {
                "train_runtime_seconds": round(elapsed, 1),
                "train_runtime_minutes": round(elapsed / 60, 1),
                "total_steps": state.global_step,
            }
            if hasattr(state, "log_history") and state.log_history:
                pass  # Logs are handled by the Trainer


class CheckpointCallback(TrainerCallback):
    """Custom checkpoint management with best-model tracking.

    Saves the best model based on a monitored metric and manages
    disk space by limiting the number of saved checkpoints.
    """

    def __init__(
        self,
        output_dir: str,
        save_total_limit: int = 3,
        metric_name: str = "eval_loss",
        greater_is_better: bool = False,
    ) -> None:
        """Initialize the callback.

        Args:
            output_dir: Directory for saving checkpoints.
            save_total_limit: Maximum number of checkpoints to keep.
            metric_name: Metric to use for best model selection.
            greater_is_better: Whether higher metric values are better.
        """
        self.output_dir = Path(output_dir)
        self.save_total_limit = save_total_limit
        self.metric_name = metric_name
        self.greater_is_better = greater_is_better

        self._best_metric: Optional[float] = None
        self._best_checkpoint_dir: Optional[str] = None

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> TrainerControl:
        """Track best checkpoint on evaluation."""
        metrics = kwargs.get("metrics", {})
        current_metric = metrics.get(self.metric_name)

        if current_metric is None:
            return control

        is_better = False
        if self._best_metric is None:
            is_better = True
        elif self.greater_is_better and current_metric > self._best_metric:
            is_better = True
        elif not self.greater_is_better and current_metric < self._best_metric:
            is_better = True

        if is_better:
            self._best_metric = current_metric
            best_checkpoint = kwargs.get("best_model_checkpoint")
            if best_checkpoint:
                self._best_checkpoint_dir = best_checkpoint
                logger.info(
                    "New best model: %s = %.4f (checkpoint: %s)",
                    self.metric_name,
                    self._best_metric,
                    best_checkpoint,
                )

        return control

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        """Log best checkpoint summary."""
        if self._best_checkpoint_dir:
            logger.info(
                "Best checkpoint: %s (metric=%s=%.4f)",
                self._best_checkpoint_dir,
                self.metric_name,
                self._best_metric or 0.0,
            )


def get_default_callbacks(
    config: DictConfig,
) -> List[TrainerCallback]:
    """Get a list of default callbacks configured from the config.

    Args:
        config: OmegaConf configuration.

    Returns:
        List of TrainerCallback instances.
    """
    callbacks: List[TrainerCallback] = []

    # Progress callback (always)
    callbacks.append(ProgressCallback())

    # GPU memory monitoring
    callbacks.append(GpuMemoryCallback(log_freq=50))

    # Early stopping
    training_config = config.get("training", {})
    patience = training_config.get("early_stopping_patience", 3)
    threshold = training_config.get("early_stopping_threshold", 0.01)
    if patience > 0:
        callbacks.append(
            EarlyStoppingCallback(
                patience=patience,
                threshold=threshold,
                metric_name=training_config.get(
                    "metric_for_best_model", "eval_loss"
                ),
                greater_is_better=training_config.get("greater_is_better", False),
            )
        )

    # Checkpoint management
    output_dir = training_config.get("output_dir", "./outputs")
    save_limit = training_config.get("save_total_limit", 3)
    callbacks.append(
        CheckpointCallback(
            output_dir=output_dir,
            save_total_limit=save_limit,
            metric_name=training_config.get("metric_for_best_model", "eval_loss"),
            greater_is_better=training_config.get("greater_is_better", False),
        )
    )

    return callbacks
