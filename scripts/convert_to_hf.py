#!/usr/bin/env python3
"""Convert PEFT fine-tuned model to Hugging Face format.

Merges LoRA adapters, saves in standard format, and optionally
pushes to Hugging Face Hub.

Usage:
    # Merge and save
    python scripts/convert_to_hf.py --model_path outputs/my-model --output_path hf_model

    # Push to Hub
    python scripts/convert_to_hf.py --model_path outputs/my-model --push_to_hub --repo_id my-org/my-model
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.api.model_serving import ModelServer
from src.utils.logging_utils import get_logger, set_log_level

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Convert PEFT model to standard Hugging Face format",
    )

    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to saved PEFT model directory")
    parser.add_argument("--base_model_id", type=str, default=None,
                        help="Base model ID (required if merging adapters)")
    parser.add_argument("--output_path", type=str, default=None,
                        help="Output path for converted model")
    parser.add_argument("--no_merge", dest="merge_adapters", action="store_false",
                        help="Do not merge adapters (save adapter weights only)")
    parser.add_argument("--push_to_hub", action="store_true", default=False,
                        help="Push model to Hugging Face Hub")
    parser.add_argument("--repo_id", type=str, default=None,
                        help="Repository ID for Hub push (e.g. username/model-name)")
    parser.add_argument("--private", action="store_true", default=False,
                        help="Make Hub repository private")
    parser.add_argument("--token", type=str, default=None,
                        help="Hugging Face token (uses HF_TOKEN env var if not set)")
    parser.add_argument("--load_in_4bit", action="store_true", default=False,
                        help="Load in 4-bit for merging")
    parser.add_argument("--log_level", type=str, default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    return parser.parse_args()


def main() -> None:
    """Main conversion entry point."""
    args = parse_args()
    set_log_level(args.log_level)

    # Determine base model ID
    base_model_id = args.base_model_id or _infer_base_model(args.model_path)
    if not base_model_id:
        logger.error(
            "Could not determine base model ID. "
            "Provide --base_model_id or save it in the model directory."
        )
        sys.exit(1)

    logger.info("=" * 60)
    logger.info("Converting PEFT Model to Hugging Face Format")
    logger.info("=" * 60)
    logger.info("Base model: %s", base_model_id)
    logger.info("Adapter:    %s", args.model_path)
    logger.info("Merge:      %s", args.merge_adapters)

    # Load model server
    model_server = ModelServer(
        model_id=base_model_id,
        load_in_4bit=args.load_in_4bit,
    )
    model_server.load()
    model_server.load_adapter(args.model_path)

    # Determine save path
    save_path = args.output_path or f"{args.model_path}_hf"

    # Save model (with or without merging)
    saved_path = model_server.save_pretrained(
        save_path=save_path,
        merge_adapters=args.merge_adapters,
    )
    logger.info("Model saved to: %s", saved_path)

    # Push to Hub
    if args.push_to_hub:
        repo_id = args.repo_id or Path(saved_path).name
        _push_to_hub(saved_path, repo_id, args)

    # Cleanup
    model_server.unload()
    logger.info("Conversion complete!")


def _infer_base_model(model_path: str) -> str:
    """Try to infer base model ID from saved config.

    Args:
        model_path: Path to model directory.

    Returns:
        Inferred model ID or empty string.
    """
    import yaml

    # Check for training config
    config_path = Path(model_path) / "training_config.yaml"
    if config_path.exists():
        with open(config_path) as f:
            config = yaml.safe_load(f)
        model_id = config.get("model", {}).get("model_id", "")
        if model_id:
            return model_id

    # Check for adapter config
    adapter_config_path = Path(model_path) / "adapter_config.json"
    if adapter_config_path.exists():
        import json
        with open(adapter_config_path) as f:
            adapter_config = json.load(f)
        base_model = adapter_config.get("base_model_name_or_path", "")
        if base_model:
            return base_model

    logger.warning(
        "Could not infer base model ID from %s", model_path
    )
    return ""


def _push_to_hub(
    save_path: str,
    repo_id: str,
    args: argparse.Namespace,
) -> None:
    """Push model to Hugging Face Hub.

    Args:
        save_path: Path to saved model.
        repo_id: Target repository ID.
        args: Parsed CLI arguments.
    """
    from huggingface_hub import HfApi, create_repo

    token = args.token or None  # Will use HF_TOKEN env var if not set

    logger.info("Pushing model to Hugging Face Hub: %s", repo_id)

    try:
        # Create repo if it doesn't exist
        create_repo(
            repo_id=repo_id,
            token=token,
            private=args.private,
            exist_ok=True,
        )

        # Upload model files
        api = HfApi()
        api.upload_folder(
            folder_path=save_path,
            repo_id=repo_id,
            token=token,
            repo_type="model",
        )

        logger.info("Model pushed to: https://huggingface.co/%s", repo_id)

        # Create model card
        from huggingface_hub import ModelCard
        card = ModelCard.from_template(
            card_data={
                "base_model": args.base_model_id or "unknown",
                "library_name": "peft",
                "tags": ["peft", "lora", "fine-tuned"],
            }
        )
        card.push_to_hub(repo_id, token=token)

    except Exception as exc:
        logger.error("Failed to push to Hub: %s", exc)


if __name__ == "__main__":
    main()
