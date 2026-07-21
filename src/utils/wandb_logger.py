"""Weights & Biases integration for experiment tracking and artifact logging.

Provides a singleton-style W&B logger with safe init/teardown,
metric logging, artifact tracking, and automatic report generation.
"""

import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd
import wandb
from omegaconf import DictConfig, OmegaConf

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class WandbLogger:
    """Production-grade W&B logger with safe lifecycle management.

    Usage:
        >>> logger = WandbLogger(config)
        >>> logger.init()
        >>> logger.log_metrics({"loss": 0.12, "lr": 2e-4})
        >>> logger.log_model_artifact("path/to/model", "fine-tuned-model")
        >>> logger.finish()
    """

    def __init__(self, config: Optional[DictConfig] = None) -> None:
        """Initialize the W&B logger wrapper.

        Args:
            config: OmegaConf config with a ``wandb`` section.
        """
        self._config = config
        self._run: Optional[wandb.Run] = None
        self._initialized: bool = False
        self._start_time: Optional[float] = None

        # W&B configuration defaults
        self._project: str = "peft-finetuning-engine"
        self._entity: Optional[str] = None
        self._run_name: Optional[str] = None
        self._tags: List[str] = []
        self._notes: Optional[str] = None
        self._log_model: str = "all"
        self._mode: str = "online"
        self._watch_model: bool = False

        if config is not None and "wandb" in config:
            wc = config.wandb
            self._project = wc.get("project", self._project)
            self._entity = wc.get("entity", self._entity)
            self._run_name = wc.get("run_name", self._run_name)
            self._tags = list(wc.get("tags", self._tags))
            self._notes = wc.get("notes", self._notes)
            self._log_model = wc.get("log_model", self._log_model)
            self._mode = wc.get("mode", self._mode)
            self._watch_model = wc.get("watch_model", self._watch_model)

        # Disabled check
        self._enabled = True
        if config is not None:
            self._enabled = OmegaConf.select(config, "wandb.enabled", default=True)

    @property
    def enabled(self) -> bool:
        """Whether W&B logging is enabled."""
        return self._enabled

    @property
    def initialized(self) -> bool:
        """Whether W&B run has been initialized."""
        return self._initialized

    @property
    def run(self) -> Optional[wandb.Run]:
        """Access the underlying W&B run."""
        return self._run

    @property
    def run_url(self) -> Optional[str]:
        """URL to the current W&B run (if online)."""
        if self._run is not None:
            return self._run.get_url()
        return None

    def init(self, model: Any = None) -> bool:
        """Initialize a W&B run.

        Args:
            model: Optional model to watch with ``wandb.watch``.

        Returns:
            ``True`` if initialized successfully, ``False`` if disabled.
        """
        if not self._enabled:
            logger.info("W&B logging is disabled")
            return False

        if self._initialized:
            logger.warning("W&B run already initialized, skipping")
            return True

        try:
            # Configure W&B
            wandb_kwargs: Dict[str, Any] = {
                "project": self._project,
                "tags": self._tags,
                "notes": self._notes,
                "mode": self._mode,
                "save_code": True,
            }

            if self._entity:
                wandb_kwargs["entity"] = self._entity
            if self._run_name:
                wandb_kwargs["name"] = self._run_name
            else:
                # Auto-generate run name with model info
                if self._config:
                    model_id = OmegaConf.select(
                        self._config, "model.model_id", default="unknown"
                    )
                    peft_method = OmegaConf.select(
                        self._config, "peft.method", default="lora"
                    )
                    wandb_kwargs["name"] = (
                        f"{Path(model_id).stem}-{peft_method}-{int(time.time())}"
                    )

            # Log full config as W&B config
            if self._config:
                config_dict = OmegaConf.to_container(self._config, resolve=True)
                wandb_kwargs["config"] = config_dict

            self._run = wandb.init(**wandb_kwargs)
            self._initialized = True
            self._start_time = time.time()

            # Watch model if requested
            if model is not None and self._watch_model:
                wandb.watch(model, log="all", log_freq=100)

            logger.info(
                "W&B run initialized: %s (%s)",
                self._run.name if self._run else "unknown",
                self.run_url or "offline",
            )
            return True

        except Exception as exc:
            logger.error("Failed to initialize W&B run: %s", exc)
            self._enabled = False
            return False

    def log_metrics(
        self,
        metrics: Dict[str, float],
        step: Optional[int] = None,
    ) -> None:
        """Log training or evaluation metrics.

        Args:
            metrics: Dictionary of metric name to value.
            step: Optional training step number.
        """
        if not self._enabled or not self._initialized:
            return

        try:
            if self._run is not None:
                self._run.log(metrics, step=step)
        except Exception as exc:
            logger.warning("Failed to log metrics to W&B: %s", exc)

    def log_summary(self, summary: Dict[str, Any]) -> None:
        """Set summary metrics for the run.

        Args:
            summary: Dictionary of summary metric name to value.
        """
        if not self._enabled or not self._initialized:
            return

        try:
            if self._run is not None:
                self._run.summary.update(summary)
        except Exception as exc:
            logger.warning("Failed to log summary to W&B: %s", exc)

    def log_table(
        self,
        table_name: str,
        dataframe: pd.DataFrame,
        step: Optional[int] = None,
    ) -> None:
        """Log a pandas DataFrame as a W&B Table.

        Args:
            table_name: Name for the table in W&B.
            dataframe: DataFrame to log.
            step: Optional training step.
        """
        if not self._enabled or not self._initialized:
            return

        try:
            table = wandb.Table(dataframe=dataframe)
            self.log_metrics({table_name: table}, step=step)
        except Exception as exc:
            logger.warning("Failed to log table to W&B: %s", exc)

    def log_model_artifact(
        self,
        model_path: Union[str, Path],
        artifact_name: str,
        artifact_type: str = "model",
        aliases: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """Log a model checkpoint as a W&B Artifact.

        Args:
            model_path: Path to the saved model directory.
            artifact_name: Name for the artifact in W&B.
            artifact_type: Type string (e.g. ``"model"``, ``"tokenizer"``).
            aliases: Optional list of aliases (e.g. ``["best", "latest"]``).
            metadata: Optional metadata dict attached to the artifact.

        Returns:
            Artifact ID if successful, ``None`` otherwise.
        """
        if not self._enabled or not self._initialized:
            return None

        model_path = Path(model_path)
        if not model_path.exists():
            logger.error("Model path does not exist: %s", model_path)
            return None

        try:
            aliases = aliases or ["latest"]
            artifact = wandb.Artifact(
                name=artifact_name,
                type=artifact_type,
                metadata=metadata or {},
            )
            if model_path.is_dir():
                artifact.add_dir(str(model_path))
            else:
                artifact.add_file(str(model_path))

            if self._run is not None:
                self._run.log_artifact(artifact, aliases=aliases)
                logger.info(
                    "Logged artifact '%s' (aliases: %s)", artifact_name, aliases
                )
                return artifact.id
            return None

        except Exception as exc:
            logger.error("Failed to log artifact '%s': %s", artifact_name, exc)
            return None

    def log_dataset_artifact(
        self,
        dataset_path: Union[str, Path],
        artifact_name: str,
        dataset_type: str = "dataset",
        aliases: Optional[List[str]] = None,
    ) -> Optional[str]:
        """Log a preprocessed dataset as a W&B Artifact.

        Args:
            dataset_path: Path to the dataset file(s).
            artifact_name: Name for the artifact in W&B.
            dataset_type: Type string (e.g. ``"dataset"``, ``"processed_data"``).
            aliases: Optional list of aliases.

        Returns:
            Artifact ID if successful, ``None`` otherwise.
        """
        return self.log_model_artifact(
            model_path=dataset_path,
            artifact_name=artifact_name,
            artifact_type=dataset_type,
            aliases=aliases,
        )

    def log_hardware_metrics(self) -> None:
        """Log GPU hardware metrics (memory, utilization) to W&B."""
        if not self._enabled or not self._initialized:
            return

        try:
            import torch

            if torch.cuda.is_available():
                metrics = {}
                for i in range(torch.cuda.device_count()):
                    metrics[f"gpu_{i}/memory_allocated_gb"] = (
                        torch.cuda.memory_allocated(i) / 1e9
                    )
                    metrics[f"gpu_{i}/memory_reserved_gb"] = (
                        torch.cuda.memory_reserved(i) / 1e9
                    )
                    metrics[f"gpu_{i}/utilization_pct"] = (
                        torch.cuda.utilization(i) * 100
                        if hasattr(torch.cuda, "utilization")
                        else 0
                    )
                self.log_metrics(metrics)
        except Exception as exc:
            logger.debug("Could not log hardware metrics: %s", exc)

    def log_evaluation_report(
        self,
        metrics: Dict[str, float],
        predictions: Optional[List[str]] = None,
        references: Optional[List[str]] = None,
        table_name: str = "eval_predictions",
    ) -> None:
        """Log evaluation results including a prediction-reference table.

        Args:
            metrics: Evaluation metrics dict.
            predictions: Optional list of generated text predictions.
            references: Optional list of ground-truth references.
            table_name: Name for the comparison table.
        """
        self.log_metrics(metrics)

        if predictions and references:
            df = pd.DataFrame({
                "predictions": predictions,
                "references": references,
            })
            self.log_table(table_name, df)

    def finish(self, exit_code: int = 0) -> None:
        """Finalize the W&B run.

        Args:
            exit_code: Exit code (0 = success, non-zero = failure).
        """
        if not self._enabled or not self._initialized:
            return

        try:
            if self._run is not None:
                # Compute elapsed time
                if self._start_time:
                    elapsed = time.time() - self._start_time
                    self._run.summary["elapsed_time_seconds"] = elapsed
                    self._run.summary["elapsed_time_hours"] = elapsed / 3600

                self._run.finish(exit_code=exit_code)
                logger.info(
                    "W&B run finished (exit_code=%d, elapsed=%.1fs)",
                    exit_code,
                    elapsed if self._start_time else 0,
                )
        except Exception as exc:
            logger.warning("Error finishing W&B run: %s", exc)
        finally:
            self._initialized = False
            self._run = None
            self._start_time = None


# Module-level convenience functions
_default_logger: Optional[WandbLogger] = None


def get_wandb_logger(config: Optional[DictConfig] = None) -> WandbLogger:
    """Get or create the global W&B logger instance.

    Args:
        config: Configuration dict for initializing the logger.

    Returns:
        WandbLogger singleton instance.
    """
    global _default_logger
    if _default_logger is None:
        _default_logger = WandbLogger(config)
    return _default_logger
