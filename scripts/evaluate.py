#!/usr/bin/env python3
"""Evaluation script for fine-tuned PEFT models.

Usage:
    # Evaluate a trained model
    python scripts/evaluate.py --model_path outputs/my-model --dataset yahma/alpaca-cleaned

    # Evaluate with custom metrics
    python scripts/evaluate.py --model_path outputs/my-model --metrics perplexity bleu rouge
"""

import argparse
import json
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.api.model_serving import ModelServer
from src.evaluation.evaluator import Evaluator
from src.utils.config_parser import load_config
from src.utils.logging_utils import get_logger, set_log_level
from src.utils.wandb_logger import WandbLogger

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate fine-tuned PEFT models",
    )

    # Model
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to saved model or Hugging Face ID")
    parser.add_argument("--adapter_path", type=str, default=None,
                        help="Optional adapter path (if separate from model)")
    parser.add_argument("--model_id", type=str, default=None,
                        help="Base model ID (required if adapter_path is separate)")

    # Data
    parser.add_argument("--dataset", type=str, default=None,
                        help="Dataset for evaluation (HF ID or file path)")
    parser.add_argument("--dataset_split", type=str, default="test",
                        help="Dataset split to evaluate on")
    parser.add_argument("--prompts", type=str, nargs="*", default=None,
                        help="Custom prompts for evaluation")
    parser.add_argument("--references", type=str, nargs="*", default=None,
                        help="Reference texts for evaluation")
    parser.add_argument("--prompt_file", type=str, default=None,
                        help="JSON file with prompts/references")

    # Evaluation
    parser.add_argument("--metrics", type=str, nargs="+",
                        default=["perplexity", "bleu", "rouge"],
                        choices=["perplexity", "bleu", "rouge", "exact_match"],
                        help="Metrics to compute")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Maximum samples to evaluate")
    parser.add_argument("--batch_size", type=int, default=4,
                        help="Evaluation batch size")
    parser.add_argument("--max_new_tokens", type=int, default=256,
                        help="Maximum generation tokens")
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="Generation temperature")

    # Output
    parser.add_argument("--output_path", type=str, default=None,
                        help="Path to save evaluation results")
    parser.add_argument("--no_wandb", dest="wandb", action="store_false",
                        help="Disable W&B logging")

    # Hardware
    parser.add_argument("--load_in_4bit", action="store_true", default=True,
                        help="Load model in 4-bit")
    parser.add_argument("--no_4bit", dest="load_in_4bit", action="store_false",
                        help="Disable 4-bit loading")
    parser.add_argument("--log_level", type=str, default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    return parser.parse_args()


def main() -> None:
    """Main evaluation entry point."""
    args = parse_args()
    set_log_level(args.log_level)

    logger.info("=" * 60)
    logger.info("PEFT Model Evaluation")
    logger.info("=" * 60)

    # Resolve model server
    model_server = ModelServer(
        model_id=args.model_id or args.model_path,
        adapter_path=args.adapter_path,
        load_in_4bit=args.load_in_4bit,
    )
    model_server.load()

    if args.adapter_path:
        model_server.load_adapter(args.adapter_path)

    # Initialize evaluator
    config = load_config()
    wandb_logger = WandbLogger(config) if args.wandb else None
    if wandb_logger:
        wandb_logger.init()

    evaluator = Evaluator(
        config=config,
        model=model_server.model,
        tokenizer=model_server.tokenizer,
        wandb_logger=wandb_logger,
    )

    # Load evaluation data
    prompts, references = _load_evaluation_data(args)

    if prompts:
        logger.info("Evaluating on %d prompts...", len(prompts))
        results = evaluator.evaluate_generation(
            prompts=prompts,
            references=references if references else None,
        )
    else:
        logger.warning("No evaluation data provided. Running model info only.")
        results = {"info": "No evaluation data"}

    # Print results
    evaluator.print_results(results)

    # Save results
    output_path = evaluator.save_results(
        results,
        output_path=args.output_path,
    )
    logger.info("Results saved to: %s", output_path)

    # Cleanup
    if wandb_logger:
        wandb_logger.finish()
    model_server.unload()

    logger.info("Evaluation complete!")


def _load_evaluation_data(args: argparse.Namespace):
    """Load evaluation prompts and references."""
    prompts = []
    references = []

    # From prompt file
    if args.prompt_file:
        path = Path(args.prompt_file)
        if path.exists():
            import json
            with open(path) as f:
                data = json.load(f)
                if isinstance(data, list):
                    for item in data:
                        prompts.append(item.get("prompt", item.get("instruction", "")))
                        ref = item.get("reference", item.get("output", item.get("response", "")))
                        if ref:
                            references.append(ref)

    # From CLI
    if args.prompts:
        prompts.extend(args.prompts)
    if args.references:
        references.extend(args.references)

    # From dataset
    if args.dataset and not prompts:
        from datasets import load_dataset
        dataset = load_dataset(args.dataset, split=args.dataset_split)
        prompt_col = "instruction" if "instruction" in dataset.column_names else "text"
        ref_col = "output" if "output" in dataset.column_names else None

        for example in dataset:
            prompts.append(example[prompt_col])
            if ref_col and ref_col in example:
                references.append(example[ref_col])

        if args.max_samples:
            prompts = prompts[:args.max_samples]
            references = references[:args.max_samples]

    return prompts, references


if __name__ == "__main__":
    main()
