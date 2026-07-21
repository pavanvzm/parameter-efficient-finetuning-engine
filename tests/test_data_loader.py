"""Tests for the data loader module."""

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from omegaconf import DictConfig, OmegaConf

from src.data.data_loader import DataLoader


@pytest.fixture
def sample_json_data() -> list:
    """Sample instruction data in JSON format."""
    return [
        {"instruction": "What is 2+2?", "output": "4"},
        {"instruction": "What is the capital of France?", "output": "Paris"},
        {"instruction": "Explain gravity", "output": "Gravity is a force..."},
    ]


@pytest.fixture
def sample_jsonl_data() -> str:
    """Sample data in JSONL format."""
    lines = [
        json.dumps({"instruction": "Hello", "output": "Hi there!"}),
        json.dumps({"instruction": "How are you?", "output": "I'm good!"}),
    ]
    return "\n".join(lines)


@pytest.fixture
def temp_json_file(sample_json_data) -> str:
    """Create a temporary JSON file."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(sample_json_data, f)
        return f.name


@pytest.fixture
def temp_jsonl_file(sample_jsonl_data) -> str:
    """Create a temporary JSONL file."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        f.write(sample_jsonl_data)
        return f.name


@pytest.fixture
def config() -> DictConfig:
    """Create a minimal config for testing."""
    return OmegaConf.create({
        "data": {
            "train_file": None,
            "validation_file": None,
            "test_file": None,
            "dataset_id": "yahma/alpaca-cleaned",
            "dataset_config": None,
            "streaming": False,
            "shuffle_buffer_size": 10000,
            "preprocessing_num_workers": 1,
        },
        "project": {"output_dir": "./outputs"},
    })


class TestDataLoader:
    """Test suite for DataLoader."""

    def test_init(self, config: DictConfig):
        """Test initialization from config."""
        loader = DataLoader(config)
        assert loader is not None

    def test_has_file_extension(self):
        """Test file extension detection."""
        assert DataLoader._has_file_extension("data.json")
        assert DataLoader._has_file_extension("data.csv")
        assert DataLoader._has_file_extension("data.parquet")
        assert DataLoader._has_file_extension("data.jsonl")
        assert not DataLoader._has_file_extension("yahma/alpaca-cleaned")
        assert not DataLoader._has_file_extension("meta-llama/Llama-2-7b-hf")

    @patch("src.data.data_loader.load_dataset")
    def test_load_hf_dataset(self, mock_load_dataset, config: DictConfig):
        """Test loading from Hugging Face dataset ID."""
        mock_dataset = MagicMock()
        mock_load_dataset.return_value = mock_dataset

        loader = DataLoader(config)
        dataset = loader.load("yahma/alpaca-cleaned")

        mock_load_dataset.assert_called_once()
        assert dataset is not None

    def test_load_json_file(self, config: DictConfig, temp_json_file: str):
        """Test loading from a JSON file."""
        config.data.train_file = temp_json_file
        config.data.dataset_id = None

        loader = DataLoader(config)
        dataset = loader.load(temp_json_file)

        assert dataset is not None
        assert len(dataset) == 3

    def test_load_jsonl_file(self, config: DictConfig, temp_jsonl_file: str):
        """Test loading from a JSONL file."""
        config.data.train_file = temp_jsonl_file
        config.data.dataset_id = None

        loader = DataLoader(config)
        dataset = loader.load(temp_jsonl_file)

        assert dataset is not None

    def test_load_no_source(self, config: DictConfig):
        """Test error when no source is provided."""
        config.data.dataset_id = None
        config.data.train_file = None

        loader = DataLoader(config)
        with pytest.raises(ValueError, match="No data source provided"):
            loader.load()

    def test_load_invalid_file(self, config: DictConfig):
        """Test error for invalid file path."""
        loader = DataLoader(config)
        with pytest.raises(FileNotFoundError):
            loader.load("nonexistent_file.xyz")

    def test_load_unsupported_format(self, config: DictConfig):
        """Test error for unsupported file format."""
        loader = DataLoader(config)
        with pytest.raises((FileNotFoundError, ValueError)):
            loader.load("data.xlsx")

    def test_get_sample(self, config: DictConfig, temp_json_file: str):
        """Test getting sample records."""
        config.data.train_file = temp_json_file
        config.data.dataset_id = None

        loader = DataLoader(config)
        loader.load(temp_json_file)
        sample = loader.get_sample("train", n=2)

        assert len(sample) == 2
        assert "instruction" in sample[0]

    def test_len_empty(self, config: DictConfig):
        """Test length when no dataset loaded."""
        loader = DataLoader(config)
        assert len(loader) == 0

    def test_get_split_none(self, config: DictConfig):
        """Test get_split returns None when no dataset."""
        loader = DataLoader(config)
        assert loader.get_split("train") is None

    def test_repr(self, config: DictConfig):
        """Test string representation."""
        loader = DataLoader(config)
        assert "DataLoader" in repr(loader)
        assert "yahma/alpaca-cleaned" in repr(loader)

    def test_load_custom_source_overrides_config(self, config: DictConfig, temp_json_file: str):
        """Test that explicit source overrides config."""
        loader = DataLoader(config)
        dataset = loader.load(temp_json_file)
        assert dataset is not None
