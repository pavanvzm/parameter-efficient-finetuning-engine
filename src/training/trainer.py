"""Main training orchestrator for PEFT fine-tuning.

Integrates model loading, PEFT configuration, Unsloth optimization,
data preprocessing, and Hugging Face Trainer into a unified training
pipeline with W&B experiment tracking.
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
from datasets import Dataset
from omegaconf import DictConfig
from transformers import (
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback as HFEarlyStoppingCallback,
    IntervalStrategy,
    PreTrainedModel,
    PreTrainedTokenizerFast,
    Trainer,
    TrainingArguments,
)

from src.data.dataset_factory import DatasetFactory
from src.data.preprocessing import get_tokenizer
from src.models.model_loader import ModelLoader
from src.models.peft_configurator import PEFTConfigurator
from src.training.callbacks import (
    GpuMemoryCallback,
    ProgressCallback,
    get_default_callbacks,
)
from src.training.unsloth_optimizer import UnslothOptimizer
from src.utils.logging_utils import get_logger
from src.utils.wandb_logger import WandbLogger

logger = get_logger(__name__)


class PEFTTrainer:
    """Main orchestrator for parameter-efficient fine-tuning.

    Coordinates the full training pipeline:
    1. Load and preprocess dataset
    2. Load base model with quantization
    3. Apply PEFT method (LoRA/QLoRA/AdaLoRA/Prefix Tuning)
    4. Configure training arguments
    5. Run training with Hugging Face Trainer
    6. Evaluate and save model artifacts
    7. Log everything to W&B

    Usage:
        >>> trainer = PEFTTrainer(config)
        >>> trainer.prepare()
        >>> result = trainer.train()
        >>> trainer.save_model("outputs/my-model")
    """

    def __init__(self, config: DictConfig) -> None:
        """Initialize the PEFT Trainer.

        Args:
            config: OmegaConf configuration.
        """
        self._config = config
        self._training_config = config.get("training", {})
        self._project_config = config.get("project", {})

        # Set seed for reproducibility
        seed = self._project_config.get("seed", 42)
        self._set_seed(seed)

        # Components (initialized in prepare())
        self._tokenizer: Optional[PreTrainedTokenizerFast] = None
        self._model: Optional[PreTrainedModel] = None
        self._train_dataset: Optional[Dataset] = None
        self._eval_dataset: Optional[Dataset] = None
        self._trainer: Optional[Trainer] = None
        self._wandb_logger: Optional[WandbLogger] = None
        self._data_collator: Optional[DataCollatorForSeq2Seq] = None

        # Training state
        self._train_result: Optional[Dict[str, Any]] = None
        self._prepared: bool = False

        # Set environment variables
        self._configure_environment()

    def prepare(self) -> "PEFTTrainer":
        """Prepare all components for training.

        Loads the model, tokenizer, dataset, and configures PEFT.

        Returns:
            Self for chaining.
        """
        # 1. Initialize W&B logger
        self._init_wandb()

        # 2. Load tokenizer
        logger.info("Loading tokenizer...")
        self._tokenizer = get_tokenizer(self._config)

        # 3. Load and preprocess dataset
        logger.info("Loading and preprocessing dataset...")
        dataset_factory = DatasetFactory(self._config, tokenizer=self._tokenizer)
        dataset_factory.create_dataset(tokenize=True)
        self._train_dataset = dataset_factory.get_train_dataset()
        self._eval_dataset = dataset_factory.get_eval_dataset()

        if self._train_dataset is None:
            raise ValueError("Training dataset could not be loaded")

        logger.info(
            "Datasets prepared: train=%s, eval=%s",
            len(self._train_dataset),
            len(self._eval_dataset) if self._eval_dataset else 0,
        )

        # 4. Load base model
        logger.info("Loading base model...")
        model_loader = ModelLoader(self._config)
        self._model = model_loader.load_model()

        # 5. Apply PEFT configuration
        logger.info("Configuring PEFT...")
        peft_configurator = PEFTConfigurator(self._config)

        # Check if using Unsloth
        unsloth_config = self._config.get("unsloth", {})
        use_unsloth = unsloth_config.get("enabled", True)

        if use_unsloth:
            unsloth_opt = UnslothOptimizer(self._config, self._model)
            unsloth_opt.prepare_for_training()
            self._model = unsloth_opt.get_peft_model(peft_configurator.get_config())
        else:
            self._model = peft_configurator.apply_peft(self._model)

        # Print model summary
        model_loader.print_model_summary()

        # 6. Create data collator
        self._data_collator = DataCollatorForSeq2Seq(
            tokenizer=self._tokenizer,
            model=self._model,
            padding=True,
            label_pad_token_id=self._tokenizer.pad_token_id if self._tokenizer else -100,
        )

        self._prepared = True
        logger.info("All components prepared for training")
        return self

    def train(self) -> Dict[str, Any]:
        """Run the training loop.

        Returns:
            Dictionary with training results (loss, metrics, runtime).
        """
        if not self._prepared:
            raise RuntimeError(
                "Trainer not prepared. Call trainer.prepare() first."
            )

        # Build training arguments
        training_args = self._build_training_args()

        # Get callbacks
        callbacks = get_default_callbacks(self._config)

        # Initialize Hugging Face Trainer
        logger.info("Initializing Hugging Face Trainer...")
        self._trainer = Trainer(
            model=self._model,
            args=training_args,
            train_dataset=self._train_dataset,
            eval_dataset=self._eval_dataset,
            tokenizer=self._tokenizer,
            data_collator=self._data_collator,
            callbacks=callbacks,
        )

        # Log config to W&B
        self._log_config_to_wandb()

        # Start training
        logger.info("=" * 60)
        logger.info("Starting training...")
        logger.info("  Model:     %s", self._config.model.model_id)
        logger.info("  Method:    %s", self._config.peft.method)
        logger.info("  Batch:     %d (grad_acc=%d, total=%d)",
                     training_args.per_device_train_batch_size,
                     training_args.gradient_accumulation_steps,
                     training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps)
        logger.info("  LR:        %s", training_args.learning_rate)
        logger.info("  Precision: %s", "bf16" if training_args.bf16 else "fp16" if training_args.fp16 else "fp32")
        logger.info("=" * 60)

        self._train_result = self._trainer.train()

        # Save training state
        logger.info("Training completed. Saving model...")
        self._save_training_outputs()

        # Log final metrics
        final_metrics = self._get_final_metrics()
        if self._wandb_logger and self._wandb_logger.initialized:
            self._wandb_logger.log_summary(final_metrics)

        return {
            "training_loss": self._train_result.training_loss if hasattr(self._train_result, "training_loss") else None,
            "global_step": self._trainer.state.global_step if self._trainer else None,
            "metrics": final_metrics,
        }

    def evaluate(self) -> Dict[str, float]:
        """Run evaluation on the evaluation dataset.

        Returns:
            Dictionary of evaluation metrics.
        """
        if self._trainer is None:
            raise RuntimeError("Trainer not initialized. Call train() first.")

        logger.info("Running evaluation...")
        metrics = self._trainer.evaluate()

        if self._wandb_logger and self._wandb_logger.initialized:
            self._wandb_logger.log_metrics(metrics)

        logger.info("Evaluation metrics: %s", metrics)
        return metrics

    def save_model(
        self,
        output_dir: Optional[str] = None,
        push_to_hub: bool = False,
        merge_adapters: bool = False,
    ) -> str:
        """Save the fine-tuned model.

        Args:
            output_dir: Output directory. Uses config value if not provided.
            push_to_hub: Whether to push to Hugging Face Hub.
            merge_adapters: Whether to merge LoRA weights into base model.

        Returns:
            Path to saved model.
        """
        if output_dir is None:
            output_dir = self._training_config.get("output_dir", "./outputs")

        save_path = Path(output_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        if merge_adapters and self._model is not None:
            logger.info("Merging LoRA adapters into base model...")
            try:
                from unsloth import FastLanguageModel
                model_to_save = FastLanguageModel.merge_and_unload(self._model)
            except ImportError:
                model_to_save = self._model.merge_and_unload()
        else:
            model_to_save = self._model

        # Save model and tokenizer
        logger.info("Saving model to %s", save_path)

        if self._tokenizer is not None:
            self._tokenizer.save_pretrained(str(save_path))

        if model_to_save is not None:
            model_to_save.save_pretrained(str(save_path))

        # Save training config
        import yaml
        config_path = save_path / "training_config.yaml"
        config_dict = self._config.to_dict() if hasattr(self._config, "to_dict") else {}
        with open(config_path, "w") as f:
            yaml.dump(config_dict, f, default_flow_style=False)

        # Log artifact to W&B
        if self._wandb_logger and self._wandb_logger.initialized:
            artifact_name = f"model-{save_path.name}"
            self._wandb_logger.log_model_artifact(
                model_path=str(save_path),
                artifact_name=artifact_name,
                artifact_type="model",
                aliases=["latest", "best"],
                metadata={
                    "model_id": self._config.model.model_id,
                    "peft_method": self._config.peft.method,
                    "global_step": self._trainer.state.global_step if self._trainer else 0,
                },
            )

        # Push to Hub
        if push_to_hub and model_to_save is not None and self._tokenizer is not None:
            logger.info("Pushing model to Hugging Face Hub...")
            model_to_save.push_to_hub(
                repo_id=f"peft-{save_path.name}",
                token=os.environ.get("HF_TOKEN"),
            )
            self._tokenizer.push_to_hub(
                repo_id=f"peft-{save_path.name}",
                token=os.environ.get("HF_TOKEN"),
            )

        logger.info("Model saved to %s", save_path)
        return str(save_path)

    def _build_training_args(self) -> TrainingArguments:
        """Build Hugging Face TrainingArguments from config.

        Returns:
            Configured TrainingArguments.
        """
        tc = self._training_config
        output_dir = tc.get("output_dir", "./outputs")

        # Determine precision
        bf16 = tc.get("bf16", True) and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        fp16 = tc.get("fp16", False) if not bf16 else False

        return TrainingArguments(
            output_dir=output_dir,
            run_name=tc.get("run_name") or f"peft-{self._config.model.model_id.split('/')[-1]}",
            # Batch size
            per_device_train_batch_size=tc.get("per_device_train_batch_size", 4),
            per_device_eval_batch_size=tc.get("per_device_eval_batch_size", 4),
            gradient_accumulation_steps=tc.get("gradient_accumulation_steps", 4),
            # Learning rate
            learning_rate=tc.get("learning_rate", 2e-4),
            lr_scheduler_type=tc.get("lr_scheduler_type", "cosine"),
            warmup_ratio=tc.get("warmup_ratio", 0.03),
            warmup_steps=tc.get("warmup_steps", 0),
            # Optimization
            optim=tc.get("optimizer", "adamw_torch"),
            weight_decay=tc.get("weight_decay", 0.01),
            adam_beta1=tc.get("adam_beta1", 0.9),
            adam_beta2=tc.get("adam_beta2", 0.999),
            adam_epsilon=tc.get("adam_epsilon", 1e-8),
            max_grad_norm=tc.get("max_grad_norm", 1.0),
            # Precision
            fp16=fp16,
            bf16=bf16,
            tf32=tc.get("tf32", True) and torch.cuda.is_available(),
            # Schedule
            num_train_epochs=tc.get("num_train_epochs", 3),
            max_steps=tc.get("max_steps", -1),
            # Evaluation
            evaluation_strategy=tc.get("evaluation_strategy", "steps"),
            eval_steps=tc.get("eval_steps", 500),
            eval_accumulation_steps=tc.get("eval_accumulation_steps"),
            # Logging
            logging_strategy=tc.get("logging_strategy", "steps"),
            logging_steps=tc.get("logging_steps", 10),
            report_to=tc.get("report_to", ["wandb"]),
            # Checkpointing
            save_strategy=tc.get("save_strategy", "steps"),
            save_steps=tc.get("save_steps", 500),
            save_total_limit=tc.get("save_total_limit", 3),
            load_best_model_at_end=tc.get("load_best_model_at_end", True),
            metric_for_best_model=tc.get("metric_for_best_model", "eval_loss"),
            greater_is_better=tc.get("greater_is_better", False),
            # Data loading
            dataloader_num_workers=tc.get("dataloader_num_workers", 4),
            dataloader_pin_memory=tc.get("dataloader_pin_memory", True),
            dataloader_drop_last=tc.get("dataloader_drop_last", False),
            group_by_length=tc.get("group_by_length", False),
            length_column_name=tc.get("length_column", "length"),
            # Packing
            packing=tc.get("packing", False),
            # Distributed
            ddp_find_unused_parameters=tc.get("ddp_find_unused_parameters"),
            ddp_bucket_cap_mb=tc.get("ddp_bucket_cap_mb"),
            local_rank=tc.get("local_rank", -1),
            deepspeed=tc.get("deepspeed"),
            fsdp=tc.get("fsdp"),
            fsdp_config=tc.get("fsdp_config"),
            # Resuming
            resume_from_checkpoint=tc.get("resume_from_checkpoint"),
            # Seed
            seed=self._project_config.get("seed", 42),
            data_seed=self._project_config.get("seed", 42),
            # Misc
            remove_unused_columns=False,
            gradient_checkpointing=self._config.model.get("gradient_checkpointing", True),
            gradient_checkpointing_kwargs={"use_reentrant": False},
            ddp_timeout=tc.get("ddp_timeout", 1800),
            # Debug
            disable_tqdm=tc.get("disable_tqdm", False),
            log_level=tc.get("log_level", "passive"),
        )

    def _save_training_outputs(self) -> None:
        """Save training outputs and state."""
        if self._trainer is None or self._train_result is None:
            return

        output_dir = self._training_config.get("output_dir", "./outputs")
        save_path = Path(output_dir)

        # Save trainer state
        if self._trainer.state is not None:
            self._trainer.save_state()

        # Save metrics
        if hasattr(self._train_result, "metrics"):
            import json
            metrics_path = save_path / "training_metrics.json"
            metrics_path.parent.mkdir(parents=True, exist_ok=True)
            with open(metrics_path, "w") as f:
                json.dump(self._train_result.metrics, f, indent=2, default=str)

    def _get_final_metrics(self) -> Dict[str, Any]:
        """Get final training metrics.

        Returns:
            Dict of final metrics.
        """
        metrics: Dict[str, Any] = {}

        if self._train_result is not None:
            if hasattr(self._train_result, "training_loss"):
                metrics["final_training_loss"] = self._train_result.training_loss
            if hasattr(self._train_result, "metrics"):
                metrics.update(self._train_result.metrics)

        if self._trainer is not None and self._trainer.state is not None:
            metrics["global_step"] = self._trainer.state.global_step
            metrics["epoch"] = self._trainer.state.epoch

        return metrics

    def _init_wandb(self) -> None:
        """Initialize W&B logger if enabled."""
        wandb_config = self._config.get("wandb", {})
        if wandb_config.get("enabled", True):
            self._wandb_logger = WandbLogger(self._config)
            self._wandb_logger.init()
            logger.info("W&B logger initialized")

    def _log_config_to_wandb(self) -> None:
        """Log training configuration to W&B."""
        if self._wandb_logger and self._wandb_logger.initialized:
            # Log hyperparameters
            tc = self._training_config
            hyperparams = {
                "learning_rate": tc.get("learning_rate"),
                "batch_size": tc.get("per_device_train_batch_size"),
                "gradient_accumulation_steps": tc.get("gradient_accumulation_steps"),
                "num_train_epochs": tc.get("num_train_epochs"),
                "optimizer": tc.get("optimizer"),
                "lr_scheduler": tc.get("lr_scheduler_type"),
                "warmup_ratio": tc.get("warmup_ratio"),
                "weight_decay": tc.get("weight_decay"),
                "peft_method": self._config.peft.method,
                "lora_r": self._config.peft.lora.r,
                "lora_alpha": self._config.peft.lora.lora_alpha,
                "lora_dropout": self._config.peft.lora.lora_dropout,
                "quantization": self._config.quantization.type,
                "model_id": self._config.model.model_id,
            }
            self._wandb_logger.log_metrics(hyperparams)

    def _configure_environment(self) -> None:
        """Configure environment variables for training."""
        # CUDA optimizations
        os.environ.setdefault("TORCH_CUDNN_V8_API_ENABLED", "1")
        os.environ.setdefault("TORCH_CUDNN_USE_HEURISTIC_MODE", "1")

        # HF transfers
        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

        # NCCL optimization for multi-GPU
        if torch.cuda.is_available() and torch.cuda.device_count() > 1:
            os.environ.setdefault("NCCL_DEBUG", "INFO")
            nccl_config = self._config.get("hardware", {}).get("nccl", {})
            if nccl_config.get("timeout"):
                os.environ["NCCL_TIMEOUT"] = str(nccl_config["timeout"])
            if nccl_config.get("block_timeout"):
                os.environ["NCCL_BLOCK_TIMEOUT"] = str(nccl_config["block_timeout"])

    @staticmethod
    def _set_seed(seed: int) -> None:
        """Set random seeds for reproducibility.

        Args:
            seed: Random seed.
        """
        import random
        import numpy as np

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    @property
    def model(self) -> Optional[PreTrainedModel]:
        """The trained model."""
        return self._model

    @property
    def tokenizer(self) -> Optional[PreTrainedTokenizerFast]:
        """The tokenizer."""
        return self._tokenizer

    @property
    def prepared(self) -> bool:
        """Whether the trainer is prepared for training."""
        return self._prepared
