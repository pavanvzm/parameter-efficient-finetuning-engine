"""Tests for the evaluation module."""

from unittest.mock import MagicMock, patch

import pytest
import torch

from src.evaluation.evaluator import Evaluator
from src.evaluation.metrics import MetricsCalculator


class TestMetricsCalculator:
    """Test suite for MetricsCalculator."""

    def test_init(self):
        """Test initialization."""
        calculator = MetricsCalculator()
        assert calculator is not None

    def test_exact_match_perfect(self):
        """Test exact match with identical texts."""
        calculator = MetricsCalculator()
        result = calculator.compute_exact_match(
            ["hello world", "test"],
            ["hello world", "test"],
        )
        assert result["exact_match"] == 1.0

    def test_exact_match_partial(self):
        """Test exact match with some mismatches."""
        calculator = MetricsCalculator()
        result = calculator.compute_exact_match(
            ["hello world", "test", "abc"],
            ["hello world", "different", "abc"],
        )
        assert result["exact_match"] == pytest.approx(2.0 / 3.0)

    def test_exact_match_none(self):
        """Test exact match with no matches."""
        calculator = MetricsCalculator()
        result = calculator.compute_exact_match(
            ["hello", "world"],
            ["goodbye", "universe"],
        )
        assert result["exact_match"] == 0.0

    def test_exact_match_empty(self):
        """Test exact match with empty lists."""
        calculator = MetricsCalculator()
        result = calculator.compute_exact_match([], [])
        assert result["exact_match"] == 0.0

    def test_exact_match_mismatched_lengths(self):
        """Test exact match with mismatched lengths doesn't crash."""
        calculator = MetricsCalculator()
        result = calculator.compute_exact_match(
            ["hello"], ["hello", "world"]
        )
        assert result["exact_match"] == 0.0

    def test_generation_stats(self):
        """Test generation statistics."""
        calculator = MetricsCalculator()
        stats = calculator.compute_generation_stats(
            predictions=["hello world", "test sentence here", "short"],
        )
        assert stats["gen_len_mean"] == pytest.approx((2 + 3 + 1) / 3)
        assert stats["gen_len_min"] == 1
        assert stats["gen_len_max"] == 3
        assert "gen_len_median" in stats

    def test_generation_stats_with_references(self):
        """Test generation stats with references."""
        calculator = MetricsCalculator()
        stats = calculator.compute_generation_stats(
            predictions=["hello world", "test"],
            references=["hi there", "exam"],
        )
        assert "ref_len_mean" in stats
        assert "length_ratio" in stats

    @patch("src.evaluation.metrics.evaluate.load")
    def test_bleu_score(self, mock_evaluate_load):
        """Test BLEU score computation."""
        mock_bleu = MagicMock()
        mock_bleu.compute.return_value = {
            "bleu": 0.5,
            "precisions": [0.8, 0.6, 0.4, 0.2],
        }
        mock_evaluate_load.return_value = mock_bleu

        calculator = MetricsCalculator()
        result = calculator.compute_bleu(
            predictions=["hello world"],
            references=["hello world"],
        )
        assert result["bleu"] == 0.5

    @patch("src.evaluation.metrics.evaluate.load")
    def test_rouge_score(self, mock_evaluate_load):
        """Test ROUGE score computation."""
        mock_rouge = MagicMock()
        mock_rouge.compute.return_value = {
            "rouge1": 0.8,
            "rouge2": 0.6,
            "rougeL": 0.7,
            "rougeLsum": 0.7,
        }
        mock_evaluate_load.return_value = mock_rouge

        calculator = MetricsCalculator()
        result = calculator.compute_rouge(
            predictions=["hello world"],
            references=["hello world"],
        )
        assert result["rouge1"] == 0.8
        assert result["rouge2"] == 0.6

    @patch("src.evaluation.metrics.evaluate.load")
    def test_bleu_import_error(self, mock_evaluate_load):
        """Test BLEU computation with import error."""
        mock_evaluate_load.side_effect = ImportError()
        calculator = MetricsCalculator()
        result = calculator.compute_bleu(["test"], ["test"])
        assert result["bleu"] == 0.0

    def test_compute_all(self):
        """Test computing all metrics."""
        calculator = MetricsCalculator()
        with patch.object(calculator, 'compute_bleu') as mock_bleu, \
             patch.object(calculator, 'compute_rouge') as mock_rouge, \
             patch.object(calculator, 'compute_exact_match') as mock_em:
            mock_bleu.return_value = {"bleu": 0.5}
            mock_rouge.return_value = {"rouge1": 0.8}
            mock_em.return_value = {"exact_match": 0.5}

            result = calculator.compute_all(
                predictions=["test"],
                references=["test"],
            )
            assert result["bleu"] == 0.5
            assert result["rouge1"] == 0.8
            assert result["exact_match"] == 0.5


class TestEvaluator:
    """Test suite for Evaluator."""

    @pytest.fixture
    def mock_model(self):
        """Create a mock model."""
        model = MagicMock()
        model.device = torch.device("cpu")
        model.config._name_or_path = "test-model"

        # Mock generate
        model.generate.return_value = torch.tensor([[1, 2, 3, 4, 5]])
        model.eval.return_value = model
        return model

    @pytest.fixture
    def mock_tokenizer(self):
        """Create a mock tokenizer."""
        tokenizer = MagicMock()
        tokenizer.pad_token_id = 0
        tokenizer.eos_token_id = 2

        def mock_encode(texts, **kwargs):
            if isinstance(texts, str):
                return {"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": torch.tensor([[1, 1, 1]])}
            return {"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": torch.tensor([[1, 1, 1]])}

        tokenizer.side_effect = mock_encode

        def mock_batch_decode(tokens, **kwargs):
            return ["generated text"]

        tokenizer.batch_decode = mock_batch_decode
        return tokenizer

    @pytest.fixture
    def config(self):
        """Create a minimal config."""
        from omegaconf import OmegaConf
        return OmegaConf.create({
            "evaluation": {
                "metrics": ["perplexity"],
                "generation": {
                    "max_new_tokens": 32,
                    "do_sample": False,
                    "temperature": 0.7,
                    "top_p": 0.9,
                    "top_k": 50,
                    "repetition_penalty": 1.1,
                    "num_beams": 1,
                },
            },
            "training": {"output_dir": "./outputs"},
        })

    def test_init(self, config, mock_model, mock_tokenizer):
        """Test initialization."""
        evaluator = Evaluator(config, mock_model, mock_tokenizer)
        assert evaluator is not None
        assert evaluator._model is not None

    def test_generate(self, config, mock_model, mock_tokenizer):
        """Test text generation."""
        # Configure the tokenizer mock
        mock_tokenizer.return_value = {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        }

        evaluator = Evaluator(config, mock_model, mock_tokenizer)
        results = evaluator.generate(["test prompt"])

        assert len(results) > 0

    def test_save_results(self, config, mock_model, mock_tokenizer, tmp_path):
        """Test saving results."""
        evaluator = Evaluator(config, mock_model, mock_tokenizer)
        output = tmp_path / "eval_results.json"

        results = {
            "bleu": 0.5,
            "samples": [{"prompt": "test", "generated": "output"}],
        }
        saved_path = evaluator.save_results(results, str(output))

        assert Path(saved_path).exists()

    def test_clean_results(self):
        """Test cleaning results for JSON."""
        results = {
            "float_val": 0.5,
            "int_val": 42,
            "str_val": "hello",
            "dict_val": {"nested": "value"},
            "tensor_val": torch.tensor([1, 2, 3]),
        }
        cleaned = Evaluator._clean_results(results)
        assert cleaned["float_val"] == 0.5
        assert cleaned["int_val"] == 42
        assert cleaned["str_val"] == "hello"
        assert "tensor_val" in cleaned
        assert isinstance(cleaned["tensor_val"], str)

    def test_repr(self, config, mock_model, mock_tokenizer):
        """Test string representation."""
        evaluator = Evaluator(config, mock_model, mock_tokenizer)
        assert "Evaluator" in repr(evaluator)
