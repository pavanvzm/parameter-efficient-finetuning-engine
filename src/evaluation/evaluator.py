"""Evaluation harness for fine-tuned models.

Provides structured evaluation pipeline with generation, metric
computation, result reporting, and benchmark integration.
"""

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from datasets import Dataset
from omegaconf import DictConfig
from tqdm import tqdm
from transformers import PreTrainedModel, PreTrainedTokenizerFast

from src.evaluation.metrics import MetricsCalculator
from src.utils.logging_utils import get_logger
from src.utils.wandb_logger import WandbLogger

logger = get_logger(__name__)


class Evaluator:
    """Comprehensive evaluation harness for fine-tuned LLMs.

    Provides:
    - Text generation with configurable parameters
    - Multiple evaluation metrics (PPL, BLEU, ROUGE, EM)
    - Batch evaluation for efficiency
    - Result serialization and reporting
    - W&B integration for tracking evaluation results
    """

    def __init__(
        self,
        config: DictConfig,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerFast,
        wandb_logger: Optional[WandbLogger] = None,
    ) -> None:
        """Initialize the evaluator.

        Args:
            config: OmegaConf configuration.
            model: Fine-tuned model to evaluate.
            tokenizer: Model's tokenizer.
            wandb_logger: Optional W&B logger instance.
        """
        self._config = config
        self._model = model
        self._tokenizer = tokenizer
        self._wandb_logger = wandb_logger

        self._eval_config = config.get("evaluation", {})
        self._gen_config = self._eval_config.get("generation", {})
        self._metrics_calculator = MetricsCalculator(config)

        # Set model to eval mode
        self._model.eval()

    @torch.no_grad()
    def generate(
        self,
        prompts: List[str],
        **gen_kwargs: Any,
    ) -> List[str]:
        """Generate text completions for a list of prompts.

        Args:
            prompts: List of input prompt strings.
            **gen_kwargs: Override generation parameters.

        Returns:
            List of generated text strings.
        """
        device = self._model.device

        # Merge with config defaults
        params = {
            "max_new_tokens": self._gen_config.get("max_new_tokens", 256),
            "do_sample": self._gen_config.get("do_sample", True),
            "temperature": self._gen_config.get("temperature", 0.7),
            "top_p": self._gen_config.get("top_p", 0.9),
            "top_k": self._gen_config.get("top_k", 50),
            "repetition_penalty": self._gen_config.get("repetition_penalty", 1.1),
            "num_beams": self._gen_config.get("num_beams", 1),
            "pad_token_id": self._tokenizer.pad_token_id,
            "eos_token_id": self._tokenizer.eos_token_id,
        }
        params.update(gen_kwargs)

        # Tokenize prompts
        encoded = self._tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self._gen_config.get("max_input_length", 2048),
        ).to(device)

        # Generate
        start_time = time.time()
        outputs = self._model.generate(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
            **params,
        )
        elapsed = time.time() - start_time

        # Decode outputs
        generations = self._tokenizer.batch_decode(
            outputs[:, encoded["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )

        # Clean up
        generations = [g.strip() for g in generations]

        logger.info(
            "Generated %d completions in %.2fs (%.2f tokens/s)",
            len(generations),
            elapsed,
            sum(len(g.split()) for g in generations) / max(elapsed, 0.01),
        )

        return generations

    @torch.no_grad()
    def generate_streaming(
        self,
        prompt: str,
        **gen_kwargs: Any,
    ) -> List[str]:
        """Generate text with streaming token-by-token output.

        Args:
            prompt: Input prompt string.
            **gen_kwargs: Override generation parameters.

        Yields:
            Generated tokens as they are produced.
        """
        device = self._model.device

        params = {
            "max_new_tokens": self._gen_config.get("max_new_tokens", 256),
            "do_sample": self._gen_config.get("do_sample", True),
            "temperature": self._gen_config.get("temperature", 0.7),
            "top_p": self._gen_config.get("top_p", 0.9),
            "repetition_penalty": self._gen_config.get("repetition_penalty", 1.1),
            "pad_token_id": self._tokenizer.pad_token_id,
            "eos_token_id": self._tokenizer.eos_token_id,
        }
        params.update(gen_kwargs)

        encoded = self._tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048,
        ).to(device)

        input_len = encoded["input_ids"].shape[1]

        for _ in range(params["max_new_tokens"]):
            outputs = self._model.generate(
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
                max_new_tokens=1,
                **{k: v for k, v in params.items() if k not in ("max_new_tokens",)},
            )
            new_token = outputs[0, -1:]

            if new_token.item() == self._tokenizer.eos_token_id:
                break

            yield self._tokenizer.decode(new_token, skip_special_tokens=True)
            encoded["input_ids"] = torch.cat(
                [encoded["input_ids"], new_token.unsqueeze(0)], dim=-1
            )
            attention_pad = torch.ones(
                1, 1, dtype=encoded["attention_mask"].dtype, device=device
            )
            encoded["attention_mask"] = torch.cat(
                [encoded["attention_mask"], attention_pad], dim=-1
            )

    def evaluate_dataset(
        self,
        dataset: Dataset,
        input_column: str = "text",
        reference_column: Optional[str] = "output",
        prompt_prefix: str = "",
        max_samples: Optional[int] = None,
        batch_size: int = 4,
    ) -> Dict[str, Any]:
        """Evaluate model on a dataset with generation and metrics.

        Args:
            dataset: Hugging Face Dataset with prompts.
            input_column: Column name for input prompts.
            reference_column: Column name for reference outputs.
            prompt_prefix: Optional prefix to prepend to each prompt.
            max_samples: Maximum number of samples to evaluate.
            batch_size: Generation batch size.

        Returns:
            Dictionary with metrics and sample generations.
        """
        if max_samples:
            dataset = dataset.select(range(min(max_samples, len(dataset))))

        # Prepare prompts and references
        prompts = [
            prompt_prefix + example.get(input_column, "")
            for example in dataset
        ]

        references: Optional[List[str]] = None
        if reference_column and reference_column in dataset.column_names:
            references = [example.get(reference_column, "") for example in dataset]

        # Generate in batches
        all_predictions: List[str] = []
        for i in tqdm(range(0, len(prompts), batch_size), desc="Evaluating"):
            batch_prompts = prompts[i : i + batch_size]
            generations = self.generate(batch_prompts)
            all_predictions.extend(generations)

        # Compute metrics
        metrics: Dict[str, Any] = {}
        if references:
            metrics = self._metrics_calculator.compute_all(
                predictions=all_predictions,
                references=references,
                model=self._model,
                tokenizer=self._tokenizer,
            )
        else:
            # Stats only
            stats = self._metrics_calculator.compute_generation_stats(
                predictions=all_predictions
            )
            metrics.update(stats)

        # Add samples
        metrics["num_samples"] = len(all_predictions)
        metrics["samples"] = self._format_samples(
            prompts[:5], all_predictions[:5], references[:5] if references else None
        )

        # Log to W&B
        if self._wandb_logger and self._wandb_logger.initialized:
            self._wandb_logger.log_evaluation_report(
                metrics={k: v for k, v in metrics.items() if isinstance(v, (int, float))},
                predictions=all_predictions[:20],
                references=references[:20] if references else None,
            )

        return metrics

    def evaluate_generation(
        self,
        prompts: List[str],
        references: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Evaluate on a custom list of prompts.

        Args:
            prompts: List of input prompt strings.
            references: Optional list of reference strings.

        Returns:
            Dictionary with metrics and generated texts.
        """
        predictions = self.generate(prompts)

        metrics: Dict[str, Any] = {}
        if references:
            metrics = self._metrics_calculator.compute_all(
                predictions=predictions,
                references=references,
                model=self._model,
                tokenizer=self._tokenizer,
            )
        else:
            stats = self._metrics_calculator.compute_generation_stats(
                predictions=predictions
            )
            metrics.update(stats)

        metrics["num_samples"] = len(predictions)
        metrics["predictions"] = predictions[:10]
        if references:
            metrics["references"] = references[:10]

        return metrics

    def evaluate_perplexity(
        self,
        texts: List[str],
    ) -> Dict[str, float]:
        """Evaluate perplexity on a list of texts.

        Args:
            texts: List of text strings to evaluate perplexity on.

        Returns:
            Dict with ``"perplexity"`` and ``"loss"``.
        """
        return self._metrics_calculator.compute_perplexity(
            model=self._model,
            tokenizer=self._tokenizer,
            texts=texts,
        )

    def save_results(
        self,
        results: Dict[str, Any],
        output_path: Optional[str] = None,
    ) -> str:
        """Save evaluation results to a JSON file.

        Args:
            results: Evaluation results dictionary.
            output_path: Output file path. Auto-generated if not provided.

        Returns:
            Path to the saved results file.
        """
        if output_path is None:
            output_dir = self._config.get("training", {}).get(
                "output_dir", "./outputs"
            )
            output_path = str(Path(output_dir) / "evaluation_results.json")

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Clean non-serializable values
        cleaned = self._clean_results(results)

        with open(path, "w", encoding="utf-8") as f:
            json.dump(cleaned, f, indent=2, ensure_ascii=False)

        logger.info("Evaluation results saved to %s", path)
        return str(path)

    def print_results(self, results: Dict[str, Any]) -> None:
        """Print evaluation results in a readable format.

        Args:
            results: Evaluation results dictionary.
        """
        print("\n" + "=" * 60)
        print("EVALUATION RESULTS")
        print("=" * 60)

        # Numerical metrics
        metrics_shown = False
        for key, value in results.items():
            if isinstance(value, (int, float)):
                if not metrics_shown:
                    print("\nMetrics:")
                    metrics_shown = True
                print(f"  {key}: {value:.4f}" if isinstance(value, float) else f"  {key}: {value}")

        # Samples
        samples = results.get("samples", [])
        if samples:
            print(f"\nSample Generations ({len(samples)} shown):")
            for i, sample in enumerate(samples):
                print(f"\n  [{i + 1}]")
                print(f"  Prompt:    {sample.get('prompt', '')[:100]}...")
                print(f"  Generated: {sample.get('generated', '')[:100]}...")
                if "reference" in sample:
                    print(f"  Reference: {sample['reference'][:100]}...")

        print("\n" + "=" * 60)

    def _format_samples(
        self,
        prompts: List[str],
        predictions: List[str],
        references: Optional[List[str]] = None,
        max_len: int = 200,
    ) -> List[Dict[str, str]]:
        """Format sample generations for display.

        Args:
            prompts: List of input prompts.
            predictions: List of generated texts.
            references: Optional list of reference texts.
            max_len: Maximum character length for display.

        Returns:
            List of formatted sample dicts.
        """
        samples = []
        for i in range(min(len(prompts), len(predictions))):
            sample = {
                "prompt": prompts[i][:max_len],
                "generated": predictions[i][:max_len],
            }
            if references and i < len(references):
                sample["reference"] = references[i][:max_len]
            samples.append(sample)
        return samples

    @staticmethod
    def _clean_results(results: Dict[str, Any]) -> Dict[str, Any]:
        """Clean results for JSON serialization.

        Args:
            results: Raw results dict.

        Returns:
            JSON-serializable results dict.
        """
        cleaned = {}
        for key, value in results.items():
            if isinstance(value, dict):
                cleaned[key] = Evaluator._clean_results(value)
            elif isinstance(value, (list, tuple)):
                cleaned[key] = [
                    str(v) if not isinstance(v, (str, int, float, bool, type(None))) else v
                    for v in value
                ]
            elif isinstance(value, (str, int, float, bool, type(None))):
                cleaned[key] = value
            else:
                cleaned[key] = str(value)
        return cleaned

    def __repr__(self) -> str:
        return f"Evaluator(model={self._model.config._name_or_path if hasattr(self._model, 'config') else 'unknown'})"
