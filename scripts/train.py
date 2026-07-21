#!/usr/bin/env python3
"""Training script for PEFT fine-tuning.

Usage:
    # Basic QLoRA fine-tuning on Alpaca
    python scripts/train.py --model_id meta-llama/Llama-2-7b-hf --dataset yahma/alpaca-cleaned

    # With custom config
    python scripts/train.py --config config/model_configs/mistral_7b.yaml

    # Multi-GPU training
    python scripts/train.py --num_processes 4 --model_id mistralai/Mistral-7B-v0.3

    # Resume from checkpoint
    python scripts/train.py --resume_from_checkpoint outputs/checkpoint-500
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.training.trainer import PEFTTrainer
from src.utils.config_parser import load_config, validate_config
from src.utils.logging_utils import get_logger, set_log_level

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Parameter-Efficient Fine-Tuning for LLMs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Quick start with QLoRA
  python scripts/train.py --model_id meta-llama/Llama-2-7b-hf --dataset yahma/alpaca-cleaned

  # Custom config
  python scripts/train.py --config config/model_configs/mistral_7b.yaml

  # Override specific parameters
  python scripts/train.py --learning_rate 1e-4 --num_epochs 5 --batch_size 2
        """,
    )

    # General
    parser.add_argument("--config", type=str, default=None,
                        help="Path to YAML config file")
    parser.add_argument("--model_config", type=str, default=None,
                        help="Model config name (e.g. llama2_7b, mistral_7b)")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory for checkpoints and artifacts")

    # Model
    parser.add_argument("--model_id", type=str, default=None,
                        help="Hugging Face model ID")
    parser.add_argument("--model_type", type=str, default=None,
                        help="Model type (llama, mistral, gemma, falcon)")

    # PEFT
    parser.add_argument("--peft_method", type=str, default=None,
                        choices=["lora", "qlora", "adalora", "prefix_tuning"],
                        help="PEFT method")
    parser.add_argument("--lora_r", type=int, default=None,
                        help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=None,
                        help="LoRA alpha")
    parser.add_argument("--lora_dropout", type=float, default=None,
                        help="LoRA dropout")

    # Training
    parser.add_argument("--learning_rate", type=float, default=None,
                        help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Per-device train batch size")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=None,
                        help="Gradient accumulation steps")
    parser.add_argument("--num_epochs", type=int, default=None,
                        help="Number of training epochs")
    parser.add_argument("--max_steps", type=int, default=None,
                        help="Maximum training steps")
    parser.add_argument("--warmup_steps", type=int, default=None,
                        help="Number of warmup steps")
    parser.add_argument("--weight_decay", type=float, default=None,
                        help="Weight decay")
    parser.add_argument("--bf16", action="store_true", default=None,
                        help="Use bfloat16 precision")
    parser.add_argument("--fp16", action="store_true", default=None,
                        help="Use float16 precision")
    parser.add_argument("--no_bf16", dest="bf16", action="store_false",
                        help="Disable bfloat16")
    parser.add_argument("--logging_steps", type=int, default=None,
                        help="Log every N steps")
    parser.add_argument("--save_steps", type=int, default=None,
                        help="Save checkpoint every N steps")
    parser.add_argument("--save_total_limit", type=int, default=None,
                        help="Maximum number of checkpoints to keep")

    # Data
    parser.add_argument("--dataset", type=str, default=None,
                        help="Hugging Face dataset ID or file path")
    parser.add_argument("--dataset_format", type=str, default=None,
                        choices=["alpaca", "chatml", "sharegpt", "json", "csv"],
                        help="Dataset format")
    parser.add_argument("--max_train_samples", type=int, default=None,
                        help="Limit training samples")
    parser.add_argument("--max_seq_length", type=int, default=None,
                        help="Maximum sequence length")

    # Quantization
    parser.add_argument("--quantization", type=str, default=None,
                        choices=["4bit", "8bit", "none"],
                        help="Quantization type")
    parser.add_argument("--no_unsloth", dest="use_unsloth", action="store_false",
                        help="Disable Unsloth optimizations")

    # W&B
    parser.add_argument("--wandb_project", type=str, default=None,
                        help="W&B project name")
    parser.add_argument("--wandb_run_name", type=str, default=None,
                        help="W&B run name")
    parser.add_argument("--no_wandb", dest="wandb_enabled", action="store_false",
                        help="Disable W&B logging")

    # Distributed
    parser.add_argument("--num_processes", type=int, default=1,
                        help="Number of processes for distributed training")
    parser.add_argument("--local_rank", type=int, default=-1,
                        help="Local rank for distributed training")

    # Resume
    parser.add_argument("--resume_from_checkpoint", type=str, default=None,
                        help="Resume from checkpoint path")

    # Eval
    parser.add_argument("--do_eval", action="store_true", default=True,
                        help="Run evaluation after training")
    parser.add_argument("--no_eval", dest="do_eval", action="store_false",
                        help="Skip evaluation")

    # Save
    parser.add_argument("--save_model", action="store_true", default=True,
                        help="Save model after training")
    parser.add_argument("--merge_adapters", action="store_true", default=False,
                        help="Merge LoRA adapters into base model")
    parser.add_argument("--push_to_hub", action="store_true", default=False,
                        help="Push model to Hugging Face Hub")

    # Other
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed")
    parser.add_argument("--log_level", type=str, default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                        help="Logging level")
    parser.add_argument("--overrides", type=str, nargs="*", default=None,
                        help="Additional config overrides (key=value)")

    return parser.parse_args()


def cli_overrides_to_list(args: argparse.Namespace) -> list:
    """Convert parsed CLI args to config override list.

    Args:
        args: Parsed CLI arguments.

    Returns:
        List of ``key=value`` strings.
    """
    overrides = []

    # Map CLI args to config keys
    mapping = {
        "output_dir": "training.output_dir",
        "model_id": "model.model_id",
        "model_type": "model.model_type",
        "peft_method": "peft.method",
        "lora_r": "peft.lora.r",
        "lora_alpha": "peft.lora.lora_alpha",
        "lora_dropout": "peft.lora.lora_dropout",
        "learning_rate": "training.learning_rate",
        "batch_size": "training.per_device_train_batch_size",
        "gradient_accumulation_steps": "training.gradient_accumulation_steps",
        "num_epochs": "training.num_train_epochs",
        "max_steps": "training.max_steps",
        "warmup_steps": "training.warmup_steps",
        "weight_decay": "training.weight_decay",
        "bf16": "training.bf16",
        "fp16": "training.fp16",
        "logging_steps": "training.logging_steps",
        "save_steps": "training.save_steps",
        "save_total_limit": "training.save_total_limit",
        "dataset": "data.dataset_id",
        "dataset_format": "data.format",
        "max_train_samples": "data.max_train_samples",
        "max_seq_length": "model.tokenizer.max_length",
        "quantization": "quantization.type",
        "use_unsloth": "unsloth.enabled",
        "wandb_project": "wandb.project",
        "wandb_run_name": "wandb.run_name",
        "wandb_enabled": "wandb.enabled",
        "seed": "project.seed",
    }

    for cli_arg, config_key in mapping.items():
        value = getattr(args, cli_arg, None)
        if value is not None:
            # Handle boolean flags that could be None
            if isinstance(value, bool) or value is not None:
                overrides.append(f"{config_key}={value}")

    # Additional custom overrides
    if args.overrides:
        overrides.extend(args.overrides)

    return overrides


def main() -> None:
    """Main entry point for training."""
    args = parse_args()

    # Set log level
    set_log_level(args.log_level)

    logger.info("=" * 60)
    logger.info("PEFT Fine-Tuning Engine")
    logger.info("=" * 60)

    # Load configuration
    cli_overrides = cli_overrides_to_list(args)
    config = load_config(
        config_path=args.config,
        model_config=args.model_config,
        cli_overrides=cli_overrides,
    )

    # Validate
    is_valid, errors = validate_config(config)
    if not is_valid:
        logger.error("Configuration validation failed:")
        for error in errors:
            logger.error("  - %s", error)
        sys.exit(1)

    logger.info("Configuration loaded and validated")

    # Handle distributed training
    if args.num_processes > 1:
        logger.info("Launching distributed training with %d processes", args.num_processes)
        _launch_distributed(args, config)
        return

    # Initialize trainer
    trainer = PEFTTrainer(config)

    # Prepare
    trainer.prepare()

    # Train
    result = trainer.train()

    logger.info("Training completed: loss=%.4f, steps=%d",
                 result.get("training_loss", 0),
                 result.get("global_step", 0))

    # Evaluate
    if args.do_eval:
        try:
            eval_metrics = trainer.evaluate()
            logger.info("Evaluation metrics: %s", eval_metrics)
        except Exception as exc:
            logger.warning("Evaluation failed (this is expected if no eval dataset): %s", exc)

    # Save model
    if args.save_model:
        output_dir = args.output_dir or config.training.output_dir
        save_path = trainer.save_model(
            output_dir=output_dir,
            push_to_hub=args.push_to_hub,
            merge_adapters=args.merge_adapters,
        )
        logger.info("Model saved to: %s", save_path)

    logger.info("=" * 60)
    logger.info("Training finished successfully!")
    logger.info("=" * 60)


def _launch_distributed(args: argparse.Namespace, config: dict) -> None:
    """Launch distributed training with torchrun.

    Args:
        args: Parsed CLI arguments.
        config: Loaded configuration.
    """
    import subprocess
    import sys

    # Build command for torchrun
    cmd = [
        "torchrun",
        f"--nproc_per_node={args.num_processes}",
        "--master_port=29500",
        sys.argv[0],  # Re-run this script
    ]

    # Pass all args except num_processes
    for arg_name, arg_value in vars(args).items():
        if arg_name == "num_processes":
            continue
        if arg_value is not None:
            if isinstance(arg_value, bool):
                if arg_value:
                    cmd.append(f"--{arg_name.replace('_', '-')}")
            else:
                cmd.extend([
                    f"--{arg_name.replace('_', '-')}",
                    str(arg_value),
                ])

    logger.info("Launching: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
