"""Evaluation metrics for fine-tuned language models.

Provides comprehensive metrics including perplexity, BLEU, ROUGE,
and text generation quality assessment.
"""

import math
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from omegaconf import DictConfig
from transformers import PreTrainedModel, PreTrainedTokenizerFast

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class MetricsCalculator:
    """Computes evaluation metrics for language model outputs.

    Supports:
    - Perplexity (PPL)
    - BLEU score (n-gram overlap)
    - ROUGE scores (ROUGE-1, ROUGE-2, ROUGE-L)
    - Exact match
    - Generation length statistics
    """

    def __init__(self, config: Optional[DictConfig] = None) -> None:
        """Initialize the metrics calculator.

        Args:
            config: Optional configuration for metrics.
        """
        self._config = config
        self._metrics_config = config.get("evaluation", {}) if config else {}

        # Lazy-loaded metric modules
        self._bleurt_scorer = None
        self._rouge_scorer = None

    def compute_perplexity(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerFast,
        texts: List[str],
        batch_size: int = 4,
        max_length: int = 2048,
    ) -> Dict[str, float]:
        """Compute perplexity on a list of texts.

        Perplexity measures how well the model predicts the text.
        Lower is better.

        Args:
            model: The language model.
            tokenizer: The tokenizer.
            texts: List of text strings.
            batch_size: Batch size for evaluation.
            max_length: Maximum sequence length.

        Returns:
            Dict with ``"perplexity"`` and ``"loss"`` keys.
        """
        device = model.device
        model.eval()
        total_loss = 0.0
        total_tokens = 0

        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i : i + batch_size]

                # Tokenize batch
                encoded = tokenizer(
                    batch_texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                ).to(device)

                input_ids = encoded["input_ids"]
                attention_mask = encoded["attention_mask"]

                # Forward pass
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
                loss = outputs.loss

                # Count non-padding tokens
                num_tokens = attention_mask.sum().item()
                total_loss += loss.item() * num_tokens
                total_tokens += num_tokens

        avg_loss = total_loss / max(total_tokens, 1)
        perplexity = math.exp(avg_loss)

        return {
            "perplexity": round(perplexity, 4),
            "loss": round(avg_loss, 4),
        }

    def compute_bleu(
        self,
        predictions: List[str],
        references: List[str],
    ) -> Dict[str, float]:
        """Compute BLEU score.

        BLEU measures n-gram precision between generated and reference texts.

        Args:
            predictions: List of generated texts.
            references: List of reference texts.

        Returns:
            Dict with BLEU scores (``"bleu"``, ``"bleu-1"`` through ``"bleu-4"``).
        """
        try:
            import evaluate
            bleu = evaluate.load("bleu")
        except ImportError:
            logger.warning("evaluate library not installed. Install with: pip install evaluate")
            return {"bleu": 0.0, "bleu-1": 0.0, "bleu-2": 0.0, "bleu-3": 0.0, "bleu-4": 0.0}

        # BLEU expects references as list of lists
        refs = [[ref] for ref in references]

        try:
            results = bleu.compute(predictions=predictions, references=refs)
            return {
                "bleu": round(results.get("bleu", 0.0), 4),
                "bleu-1": round(results.get("precisions", [0])[0], 4) if results.get("precisions") else 0.0,
                "bleu-2": round(results.get("precisions", [0, 0])[1], 4) if len(results.get("precisions", [])) > 1 else 0.0,
                "bleu-3": round(results.get("precisions", [0, 0, 0])[2], 4) if len(results.get("precisions", [])) > 2 else 0.0,
                "bleu-4": round(results.get("precisions", [0, 0, 0, 0])[3], 4) if len(results.get("precisions", [])) > 3 else 0.0,
            }
        except Exception as exc:
            logger.error("BLEU computation failed: %s", exc)
            return {"bleu": 0.0, "bleu-1": 0.0, "bleu-2": 0.0, "bleu-3": 0.0, "bleu-4": 0.0}

    def compute_rouge(
        self,
        predictions: List[str],
        references: List[str],
    ) -> Dict[str, float]:
        """Compute ROUGE scores.

        ROUGE measures recall-oriented overlap between generated and reference texts.

        Args:
            predictions: List of generated texts.
            references: List of reference texts.

        Returns:
            Dict with ``"rouge1"``, ``"rouge2"``, ``"rougeL"``, ``"rougeLsum"``.
        """
        try:
            import evaluate
            rouge = evaluate.load("rouge")
        except ImportError:
            logger.warning("evaluate library not installed")
            return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0, "rougeLsum": 0.0}

        try:
            results = rouge.compute(predictions=predictions, references=references)
            return {k: round(v, 4) for k, v in results.items()}
        except Exception as exc:
            logger.error("ROUGE computation failed: %s", exc)
            return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0, "rougeLsum": 0.0}

    def compute_exact_match(
        self,
        predictions: List[str],
        references: List[str],
    ) -> Dict[str, float]:
        """Compute exact match accuracy.

        Args:
            predictions: List of generated texts.
            references: List of reference texts.

        Returns:
            Dict with ``"exact_match"`` score.
        """
        if len(predictions) != len(references):
            logger.warning(
                "Mismatched lengths: predictions=%d, references=%d",
                len(predictions),
                len(references),
            )
            return {"exact_match": 0.0}

        matches = sum(
            1 for p, r in zip(predictions, references)
            if p.strip().lower() == r.strip().lower()
        )
        accuracy = matches / max(len(predictions), 1)

        return {"exact_match": round(accuracy, 4)}

    def compute_generation_stats(
        self,
        predictions: List[str],
        references: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Compute statistics about generated texts.

        Args:
            predictions: List of generated texts.
            references: Optional list of reference texts for comparison.

        Returns:
            Dict with length statistics.
        """
        pred_lengths = [len(p.split()) for p in predictions]

        stats = {
            "gen_len_mean": round(np.mean(pred_lengths), 2),
            "gen_len_std": round(np.std(pred_lengths), 2),
            "gen_len_min": int(np.min(pred_lengths)),
            "gen_len_max": int(np.max(pred_lengths)),
            "gen_len_median": float(np.median(pred_lengths)),
        }

        if references:
            ref_lengths = [len(r.split()) for r in references]
            stats["ref_len_mean"] = round(np.mean(ref_lengths), 2)
            stats["ref_len_std"] = round(np.std(ref_lengths), 2)

            # Length ratio
            ratios = [
                pl / max(rl, 1)
                for pl, rl in zip(pred_lengths, ref_lengths)
            ]
            stats["length_ratio"] = round(np.mean(ratios), 4)

        return stats

    def compute_all(
        self,
        predictions: List[str],
        references: List[str],
        model: Optional[PreTrainedModel] = None,
        tokenizer: Optional[PreTrainedTokenizerFast] = None,
    ) -> Dict[str, Any]:
        """Compute all available metrics.

        Args:
            predictions: Generated texts.
            references: Reference texts.
            model: Optional model for perplexity computation.
            tokenizer: Optional tokenizer for perplexity.

        Returns:
            Dictionary with all metrics.
        """
        metrics: Dict[str, Any] = {}

        # BLEU
        bleu_scores = self.compute_bleu(predictions, references)
        metrics.update(bleu_scores)

        # ROUGE
        rouge_scores = self.compute_rouge(predictions, references)
        metrics.update(rouge_scores)

        # Exact match
        em = self.compute_exact_match(predictions, references)
        metrics.update(em)

        # Generation stats
        stats = self.compute_generation_stats(predictions, references)
        metrics.update(stats)

        # Perplexity (if model provided)
        if model is not None and tokenizer is not None:
            try:
                ppl = self.compute_perplexity(model, tokenizer, predictions)
                metrics.update(ppl)
            except Exception as exc:
                logger.warning("Perplexity computation failed: %s", exc)

        return metrics
