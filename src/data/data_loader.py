"""Flexible data loader supporting multiple input formats.

Supports JSON, CSV, Parquet, and Hugging Face Datasets with
streaming capabilities for large-scale data.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd
import pyarrow.parquet as pq
from datasets import Dataset, DatasetDict, IterableDataset, load_dataset
from omegaconf import DictConfig

from src.utils.logging_utils import get_logger, LoggerMixin

logger = get_logger(__name__)

# Type alias for supported dataset types
DatasetType = Union[Dataset, DatasetDict, IterableDataset, pd.DataFrame]


class DataLoader(LoggerMixin):
    """Unified data loader for PEFT fine-tuning.

    Supports loading from multiple sources with automatic format detection,
    streaming for large datasets, and configurable splits.

    Usage:
        >>> loader = DataLoader(config)
        >>> dataset = loader.load("yahma/alpaca-cleaned")
        >>> train_data = loader.get_split("train")
    """

    SUPPORTED_FORMATS = {"json", "csv", "parquet", "jsonl", "txt"}

    def __init__(self, config: DictConfig) -> None:
        """Initialize the DataLoader.

        Args:
            config: OmegaConf configuration with a ``data`` section.
        """
        self._config = config
        self._data_config = config.get("data", {})
        self._train_file: Optional[str] = self._data_config.get("train_file")
        self._validation_file: Optional[str] = self._data_config.get("validation_file")
        self._test_file: Optional[str] = self._data_config.get("test_file")
        self._dataset_id: Optional[str] = self._data_config.get("dataset_id")
        self._dataset_config: Optional[str] = self._data_config.get("dataset_config")
        self._streaming: bool = self._data_config.get("streaming", False)
        self._shuffle_buffer: int = self._data_config.get("shuffle_buffer_size", 10000)
        self._preprocessing_num_workers: int = self._data_config.get(
            "preprocessing_num_workers", 4
        )

        self._dataset: Optional[DatasetType] = None
        self._dataset_dict: Optional[DatasetDict] = None

    def load(
        self,
        source: Optional[str] = None,
        split: Optional[str] = None,
    ) -> DatasetType:
        """Load a dataset from a source path or Hugging Face dataset ID.

        Args:
            source: File path, Hugging Face dataset ID, or ``None`` to use
                config value.
            split: Dataset split to load (e.g. ``"train"``, ``"validation"``).

        Returns:
            Loaded dataset.

        Raises:
            ValueError: If the source format is unsupported or source is missing.
            FileNotFoundError: If a file path does not exist.
        """
        source = source or self._dataset_id or self._train_file
        if not source:
            raise ValueError(
                "No data source provided. Set 'data.dataset_id' or 'data.train_file' "
                "in configuration."
            )

        # Check if it's a Hugging Face dataset ID (no file extension)
        if not self._has_file_extension(source):
            self.logger.info(
                "Loading Hugging Face dataset: %s (streaming=%s)",
                source,
                self._streaming,
            )
            self._dataset = load_dataset(
                source,
                name=self._dataset_config,
                split=split,
                streaming=self._streaming,
                num_proc=self._preprocessing_num_workers if not self._streaming else None,
            )
        else:
            # File-based loading
            self._dataset = self._load_from_file(source, split=split)

        return self._dataset

    def load_all_splits(self) -> DatasetDict:
        """Load all dataset splits (train, validation, test) into a DatasetDict.

        Returns:
            DatasetDict with available splits loaded.

        Raises:
            ValueError: If the source cannot be loaded as a multi-split dataset.
        """
        source = self._dataset_id or self._train_file
        if not source:
            raise ValueError(
                "No data source specified. Set 'data.dataset_id' in config."
            )

        if not self._has_file_extension(source):
            # Hugging Face dataset with multiple splits
            self.logger.info(
                "Loading all splits for dataset: %s (streaming=%s)",
                source,
                self._streaming,
            )
            self._dataset_dict = load_dataset(
                source,
                name=self._dataset_config,
                streaming=self._streaming,
                num_proc=self._preprocessing_num_workers if not self._streaming else None,
            )
            return self._dataset_dict
        else:
            # File-based: load train file as main, look for validation/test files
            datasets: Dict[str, Dataset] = {}
            train_data = self._load_from_file(source, split="train")
            datasets["train"] = train_data

            if self._validation_file:
                val_path = self._resolve_path(self._validation_file)
                if val_path.exists():
                    datasets["validation"] = self._load_from_file(
                        self._validation_file, split="validation"
                    )

            if self._test_file:
                test_path = self._resolve_path(self._test_file)
                if test_path.exists():
                    datasets["test"] = self._load_from_file(
                        self._test_file, split="test"
                    )

            self._dataset_dict = DatasetDict(datasets)
            return self._dataset_dict

    def get_split(self, split: str = "train") -> Optional[DatasetType]:
        """Get a specific split from the loaded dataset.

        Args:
            split: Split name (``"train"``, ``"validation"``, ``"test"``).

        Returns:
            The requested split or ``None`` if not available.
        """
        if self._dataset_dict is not None and split in self._dataset_dict:
            return self._dataset_dict[split]
        if self._dataset is not None:
            return self._dataset
        return None

    def get_sample(self, split: str = "train", n: int = 5) -> List[Dict[str, Any]]:
        """Get a small sample of records for inspection.

        Args:
            split: Dataset split name.
            n: Number of records to return.

        Returns:
            List of record dictionaries.
        """
        dataset = self.get_split(split)
        if dataset is None:
            return []

        if isinstance(dataset, pd.DataFrame):
            return dataset.head(n).to_dict("records")

        # Hugging Face Dataset
        if self._streaming:
            sample = []
            for i, example in enumerate(dataset):
                if i >= n:
                    break
                sample.append(example)
            return sample
        return [dataset[i] for i in range(min(n, len(dataset)))]

    def _load_from_file(
        self,
        file_path: str,
        split: Optional[str] = None,
    ) -> Dataset:
        """Load a dataset from a local file.

        Args:
            file_path: Path to the file.
            split: Optional split name (informational only).

        Returns:
            Hugging Face Dataset.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file format is unsupported.
        """
        resolved_path = self._resolve_path(file_path)
        if not resolved_path.exists():
            raise FileNotFoundError(f"Data file not found: {resolved_path}")

        suffix = resolved_path.suffix.lower()
        self.logger.info(
            "Loading from file: %s (format=%s, split=%s)",
            resolved_path,
            suffix,
            split or "unknown",
        )

        if suffix == ".json":
            with open(resolved_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return Dataset.from_list(data) if isinstance(data, list) else Dataset.from_dict(data)

        elif suffix == ".jsonl":
            return load_dataset("json", data_files=str(resolved_path), split="train")

        elif suffix == ".csv":
            return load_dataset("csv", data_files=str(resolved_path), split="train")

        elif suffix == ".parquet":
            table = pq.read_table(str(resolved_path))
            return Dataset.from_parquet(str(resolved_path), split="train")

        elif suffix == ".txt":
            with open(resolved_path, "r", encoding="utf-8") as f:
                lines = f.readlines()
            data = [{"text": line.strip()} for line in lines if line.strip()]
            return Dataset.from_list(data)

        else:
            raise ValueError(
                f"Unsupported file format: '{suffix}'. "
                f"Supported formats: {', '.join(sorted(self.SUPPORTED_FORMATS))}"
            )

    def _resolve_path(self, path: str) -> Path:
        """Resolve a file path, checking relative and absolute locations.

        Args:
            path: File path string.

        Returns:
            Resolved Path object.
        """
        p = Path(path)
        if p.is_absolute():
            return p
        # Check relative from config location
        config_dir = Path(self._config.get("project", {}).get("output_dir", "./"))
        candidate = config_dir.parent / p
        if candidate.exists():
            return candidate
        return p

    @staticmethod
    def _has_file_extension(path: str) -> bool:
        """Check if a path has a recognized file extension."""
        return any(f".{ext}" in path.lower() for ext in DataLoader.SUPPORTED_FORMATS)

    def __len__(self) -> int:
        """Get the total size of the training dataset."""
        dataset = self.get_split("train")
        if dataset is None:
            return 0
        if hasattr(dataset, "__len__"):
            return len(dataset)  # type: ignore[arg-type]
        return 0

    def __repr__(self) -> str:
        source = self._dataset_id or self._train_file or "None"
        return f"DataLoader(source={source}, streaming={self._streaming})"
