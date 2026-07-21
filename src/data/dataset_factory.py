"""Dataset factory implementing the Factory pattern for dataset creation.

Provides a clean interface for building train/validation/test datasets
from various sources with automatic preprocessing, tokenization, and
format detection.
"""

from typing import Any, Dict, List, Optional, Tuple, Union

from datasets import Dataset, DatasetDict, IterableDataset
from omegaconf import DictConfig
from transformers import PreTrainedTokenizerFast

from src.data.data_loader import DataLoader
from src.data.preprocessing import PromptBuilder, TokenizationPipeline
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class DatasetFactory:
    """Factory for creating preprocessed PEFT datasets.

    Implements the Factory pattern to abstract dataset creation.
    Handles loading, prompt formatting, tokenization, and splitting.

    Usage:
        >>> factory = DatasetFactory(config, tokenizer)
        >>> dataset = factory.create_dataset()
        >>> train_dataset = factory.get_train_dataset()
        >>> eval_dataset = factory.get_eval_dataset()
    """

    def __init__(
        self,
        config: DictConfig,
        tokenizer: Optional[PreTrainedTokenizerFast] = None,
    ) -> None:
        """Initialize the DatasetFactory.

        Args:
            config: OmegaConf configuration.
            tokenizer: Optional tokenizer. If not provided, one will not be
                created automatically (tokenization step will be skipped).
        """
        self._config = config
        self._tokenizer = tokenizer
        self._data_loader = DataLoader(config)

        self._train_dataset: Optional[Dataset] = None
        self._eval_dataset: Optional[Dataset] = None
        self._test_dataset: Optional[Dataset] = None

        self._tokenization_pipeline: Optional[TokenizationPipeline] = None
        if tokenizer is not None:
            self._tokenization_pipeline = TokenizationPipeline(tokenizer, config)

        self._prompt_builder = PromptBuilder(config)

    def create_dataset(
        self,
        tokenize: bool = True,
        train_split: str = "train",
        validation_split: Optional[str] = None,
        test_split: Optional[str] = None,
    ) -> "DatasetFactory":
        """Load and preprocess all dataset splits.

        Args:
            tokenize: Whether to apply tokenization.
            train_split: Name of the training split.
            validation_split: Name of the validation split. Uses config value
                if not provided.
            test_split: Name of the test split. Uses config value if not provided.

        Returns:
            Self for chaining.
        """
        data_cfg = self._config.get("data", {})

        # Resolve split names
        validation_split = validation_split or data_cfg.get(
            "validation_split", "validation"
        )
        test_split = test_split or data_cfg.get("test_split", "test")

        # Try loading as DatasetDict first
        try:
            dataset_dict = self._data_loader.load_all_splits()
            self._train_dataset = dataset_dict.get(train_split)
            self._eval_dataset = dataset_dict.get(validation_split)
            self._test_dataset = dataset_dict.get(test_split)
            logger.info(
                "Loaded DatasetDict with splits: %s",
                list(dataset_dict.keys()),
            )
        except (ValueError, FileNotFoundError):
            # Fall back to single dataset load
            logger.info("DatasetDict not available; loading single split")
            dataset = self._data_loader.load(split=train_split)
            self._train_dataset = dataset

        # Apply tokenization if requested
        if tokenize and self._tokenization_pipeline is not None:
            self._apply_tokenization()

        # Apply sampling limits
        self._apply_sampling_limits()

        # Log dataset statistics
        self._log_statistics()

        return self

    def get_train_dataset(self) -> Optional[Dataset]:
        """Get the preprocessed training dataset.

        Returns:
            Tokenized training dataset or ``None``.
        """
        return self._train_dataset

    def get_eval_dataset(self) -> Optional[Dataset]:
        """Get the preprocessed evaluation dataset.

        Returns:
            Tokenized evaluation dataset or ``None``.
        """
        return self._eval_dataset

    def get_test_dataset(self) -> Optional[Dataset]:
        """Get the preprocessed test dataset.

        Returns:
            Tokenized test dataset or ``None``.
        """
        return self._test_dataset

    def get_dataset_splits(
        self,
    ) -> Dict[str, Optional[Dataset]]:
        """Get all dataset splits as a dictionary.

        Returns:
            Dict with keys ``"train"``, ``"validation"``, ``"test"``.
        """
        return {
            "train": self._train_dataset,
            "validation": self._eval_dataset,
            "test": self._test_dataset,
        }

    def _apply_tokenization(self) -> None:
        """Apply tokenization to all loaded splits."""
        num_proc = self._config.get("data", {}).get(
            "preprocessing_num_workers", 4
        )

        if self._train_dataset is not None:
            logger.info("Tokenizing training dataset...")
            self._train_dataset = self._tokenization_pipeline.tokenize_dataset(
                self._train_dataset, num_proc=num_proc
            )

        if self._eval_dataset is not None:
            logger.info("Tokenizing evaluation dataset...")
            self._eval_dataset = self._tokenization_pipeline.tokenize_dataset(
                self._eval_dataset, num_proc=num_proc
            )

        if self._test_dataset is not None:
            logger.info("Tokenizing test dataset...")
            self._test_dataset = self._tokenization_pipeline.tokenize_dataset(
                self._test_dataset, num_proc=num_proc
            )

    def _apply_sampling_limits(self) -> None:
        """Apply dataset sampling limits from config."""
        data_cfg = self._config.get("data", {})
        max_train = data_cfg.get("max_train_samples")
        max_eval = data_cfg.get("max_eval_samples")

        if max_train is not None and self._train_dataset is not None:
            self._train_dataset = self._train_dataset.select(
                range(min(max_train, len(self._train_dataset)))
            )
            logger.info("Limited training dataset to %d samples", max_train)

        if max_eval is not None and self._eval_dataset is not None:
            self._eval_dataset = self._eval_dataset.select(
                range(min(max_eval, len(self._eval_dataset)))
            )
            logger.info("Limited evaluation dataset to %d samples", max_eval)

    def _log_statistics(self) -> None:
        """Log dataset size and statistics."""
        for name, ds in [
            ("train", self._train_dataset),
            ("validation", self._eval_dataset),
            ("test", self._test_dataset),
        ]:
            if ds is None:
                continue
            logger.info(
                "Dataset split '%s': %d examples, columns: %s",
                name,
                len(ds),
                list(ds.column_names),
            )

    def get_sample_batch(
        self,
        split: str = "train",
        n: int = 3,
    ) -> List[Dict[str, Any]]:
        """Get a sample of records for inspection.

        Args:
            split: Split name.
            n: Number of records.

        Returns:
            List of example dictionaries.
        """
        dataset = self._data_loader.get_sample(split, n)
        return dataset

    @classmethod
    def from_config(
        cls,
        config: DictConfig,
        tokenizer: PreTrainedTokenizerFast,
    ) -> "DatasetFactory":
        """Create a DatasetFactory from a configuration object.

        Args:
            config: OmegaConf configuration.
            tokenizer: Pre-configured tokenizer.

        Returns:
            Configured DatasetFactory instance.
        """
        return cls(config, tokenizer=tokenizer)

    def __repr__(self) -> str:
        return (
            f"DatasetFactory("
            f"train={len(self._train_dataset) if self._train_dataset else 0}, "
            f"eval={len(self._eval_dataset) if self._eval_dataset else 0}, "
            f"test={len(self._test_dataset) if self._test_dataset else 0})"
        )
