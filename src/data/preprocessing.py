"""Text preprocessing and tokenization for PEFT fine-tuning.

Handles format-specific prompt construction (Alpaca, ChatML, ShareGPT),
tokenization with configurable padding/truncation, and dataset
preprocessing pipelines.
"""

from typing import Any, Callable, Dict, Iterator, List, Optional, Union

import torch
from datasets import Dataset, IterableDataset
from omegaconf import DictConfig
from transformers import AutoTokenizer, BatchEncoding, PreTrainedTokenizerFast

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Prompt Format Templates
# ---------------------------------------------------------------------------

ALPACA_TEMPLATE = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input}

### Response:
{output}"""

ALPACA_TEMPLATE_NO_INPUT = """Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Response:
{output}"""

CHATML_TEMPLATE = """<|im_start|>system
{system}<|im_end|>
<|im_start|>user
{user}<|im_end|>
<|im_start|>assistant
{assistant}<|im_end|>"""

SHAREGPT_TEMPLATE = """<|im_start|>system
{system}<|im_end|>
{history}
<|im_start|>user
{user}<|im_end|>
<|im_start|>assistant
{assistant}<|im_end|>"""

DEFAULT_SYSTEM_PROMPT = "You are a helpful, respectful and honest assistant."


class PromptBuilder:
    """Build prompt strings from structured data using format templates.

    Supports Alpaca, ChatML, and ShareGPT instruction formats.
    """

    FORMATS = {"alpaca", "chatml", "sharegpt"}

    def __init__(self, config: DictConfig) -> None:
        """Initialize the PromptBuilder.

        Args:
            config: Configuration with a ``data`` section containing
                ``format`` and ``columns``.
        """
        data_cfg = config.get("data", {})
        self._format: str = data_cfg.get("format", "alpaca")
        self._columns = data_cfg.get("columns", {})

        if self._format not in self.FORMATS:
            raise ValueError(
                f"Unknown format '{self._format}'. Must be one of: {self.FORMATS}"
            )

        self._system_prompt = data_cfg.get("system_prompt", DEFAULT_SYSTEM_PROMPT)

    def build(self, example: Dict[str, Any]) -> str:
        """Build a prompt string from a single data example.

        Args:
            example: Dictionary with fields matching the format template.

        Returns:
            Formatted prompt string.
        """
        builder = getattr(self, f"_build_{self._format}")
        return builder(example)

    def build_text_only(self, example: Dict[str, Any]) -> Dict[str, str]:
        """Build both the full prompt and extract the target text.

        Returns:
            Dict with ``"text"`` (full prompt) and optionally
            ``"labels"`` (target portion for language modeling).
        """
        text = self.build(example)
        return {"text": text}

    def _build_alpaca(self, example: Dict[str, Any]) -> str:
        """Build an Alpaca-format prompt."""
        instruction = example.get(self._columns.get("instruction", "instruction"), "")
        inp = example.get(self._columns.get("input", "input"), "")
        output = example.get(self._columns.get("output", "output"), "")

        if inp:
            return ALPACA_TEMPLATE.format(
                instruction=instruction.strip(),
                input=inp.strip(),
                output=output.strip(),
            )
        return ALPACA_TEMPLATE_NO_INPUT.format(
            instruction=instruction.strip(),
            output=output.strip(),
        )

    def _build_chatml(self, example: Dict[str, Any]) -> str:
        """Build a ChatML-format prompt."""
        system = example.get(
            self._columns.get("system", "system"), self._system_prompt
        )
        # ChatML can have multi-turn; use the last user/assistant pair
        messages = example.get(self._columns.get("messages", "messages"), [])

        if messages:
            # Extract from messages list
            user_content = ""
            assistant_content = ""
            for msg in messages:
                role = msg.get("role", "")
                content = msg.get("content", "")
                if role == "user":
                    user_content = content
                elif role == "assistant":
                    assistant_content = content
            return CHATML_TEMPLATE.format(
                system=system,
                user=user_content,
                assistant=assistant_content,
            )
        else:
            user = example.get(self._columns.get("input", "input"), "")
            assistant = example.get(self._columns.get("output", "output"), "")
            return CHATML_TEMPLATE.format(
                system=system,
                user=user,
                assistant=assistant,
            )

    def _build_sharegpt(self, example: Dict[str, Any]) -> str:
        """Build a ShareGPT-format prompt."""
        system = example.get(
            self._columns.get("system", "system"), self._system_prompt
        )
        conversations = example.get("conversations", [])

        history_parts = []
        user_message = ""
        assistant_message = ""

        for i, conv in enumerate(conversations):
            role = conv.get("from", conv.get("role", ""))
            content = conv.get("value", conv.get("content", ""))
            if role in ("human", "user"):
                if i == len(conversations) - 2:
                    user_message = content
                else:
                    history_parts.append(
                        f"<|im_start|>user\n{content}<|im_end|>"
                    )
            elif role in ("gpt", "assistant"):
                if i == len(conversations) - 1:
                    assistant_message = content
                else:
                    history_parts.append(
                        f"<|im_start|>assistant\n{content}<|im_end|>"
                    )

        history = "\n".join(history_parts)

        return SHAREGPT_TEMPLATE.format(
            system=system,
            history=history,
            user=user_message,
            assistant=assistant_message,
        )


class TokenizationPipeline:
    """Tokenization pipeline with configurable truncation, padding, and format support.

    Handles both standard and chat-format tokenization with
    efficient batched preprocessing.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerFast,
        config: DictConfig,
    ) -> None:
        """Initialize the tokenization pipeline.

        Args:
            tokenizer: Hugging Face tokenizer instance.
            config: OmegaConf configuration.
        """
        self.tokenizer = tokenizer
        model_cfg = config.get("model", {})
        tokenizer_cfg = model_cfg.get("tokenizer", {})
        self._max_length: int = tokenizer_cfg.get("max_length", 2048)
        self._padding: Union[bool, str] = tokenizer_cfg.get("padding", False)
        self._truncation: bool = tokenizer_cfg.get("truncation", True)
        self._add_special_tokens: bool = tokenizer_cfg.get(
            "add_special_tokens", True
        )

        # Set tokenizer properties
        self.tokenizer.padding_side = tokenizer_cfg.get("padding_side", "right")
        self.tokenizer.truncation_side = tokenizer_cfg.get("truncation_side", "right")

        # Ensure pad token is set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            logger.info(
                "Pad token not set; using eos_token as pad_token"
            )

        self._prompt_builder = PromptBuilder(config)

    def tokenize_example(self, example: Dict[str, Any]) -> BatchEncoding:
        """Tokenize a single example into model inputs.

        Args:
            example: Dictionary with text or structured fields.

        Returns:
            BatchEncoding with ``input_ids``, ``attention_mask``, and ``labels``.
        """
        # Build text from structured data if needed
        if "text" not in example:
            text = self._prompt_builder.build_text_only(example)["text"]
        else:
            text = example["text"]

        # Tokenize
        encoded = self.tokenizer(
            text,
            max_length=self._max_length,
            padding=self._padding,
            truncation=self._truncation,
            add_special_tokens=self._add_special_tokens,
            return_tensors=None,  # Return lists for Dataset storage
        )

        # For language modeling, labels = input_ids
        encoded["labels"] = encoded["input_ids"].copy()

        return encoded

    def tokenize_dataset(
        self,
        dataset: Dataset,
        remove_columns: Optional[List[str]] = None,
        num_proc: int = 4,
        batched: bool = True,
        batch_size: int = 1000,
    ) -> Dataset:
        """Tokenize an entire dataset.

        Args:
            dataset: Hugging Face Dataset to tokenize.
            remove_columns: Columns to remove after tokenization.
                If ``None``, all original text columns are removed.
            num_proc: Number of preprocessing processes.
            batched: Whether to apply tokenization in batches (faster).
            batch_size: Batch size for batched processing.

        Returns:
            Tokenized dataset with ``input_ids``, ``attention_mask``, and ``labels``.
        """
        # Determine columns to remove
        if remove_columns is None:
            remove_columns = list(dataset.column_names)

        # Remove unnecessary text columns to save memory
        keep_columns = {"input_ids", "attention_mask", "labels"}
        remove_columns = [c for c in remove_columns if c not in keep_columns]

        # Apply tokenization
        if batched:
            tokenized = dataset.map(
                self._tokenize_batch,
                batched=True,
                batch_size=batch_size,
                remove_columns=remove_columns,
                num_proc=num_proc,
                desc="Tokenizing dataset",
            )
        else:
            tokenized = dataset.map(
                self.tokenize_example,
                remove_columns=remove_columns,
                num_proc=num_proc,
                desc="Tokenizing dataset",
            )

        logger.info(
            "Tokenized dataset: %d examples, max_length=%d",
            len(tokenized),
            self._max_length,
        )
        return tokenized

    def _tokenize_batch(self, batch: Dict[str, List]) -> Dict[str, List]:
        """Tokenize a batch of examples efficiently.

        Args:
            batch: Dictionary of batched example fields.

        Returns:
            Dictionary with tokenization outputs.
        """
        # Build texts for the batch
        texts = []
        # Determine number of examples
        first_key = next(iter(batch.keys()))
        batch_size = len(batch[first_key])

        for i in range(batch_size):
            example = {k: batch[k][i] for k in batch}
            if "text" in example:
                texts.append(example["text"])
            else:
                texts.append(self._prompt_builder.build(example))

        # Batched tokenization (much faster)
        encoded = self.tokenizer(
            texts,
            max_length=self._max_length,
            padding=False,  # Don't pad during map; let DataLoader handle
            truncation=self._truncation,
            add_special_tokens=self._add_special_tokens,
        )

        encoded["labels"] = encoded["input_ids"].copy()
        return encoded

    def __call__(self, example: Dict[str, Any]) -> Dict[str, Any]:
        """Callable interface for ``dataset.map()``."""
        return self.tokenize_example(example)

    @property
    def vocab_size(self) -> int:
        """Vocabulary size of the tokenizer."""
        return self.tokenizer.vocab_size


def get_tokenizer(config: DictConfig) -> PreTrainedTokenizerFast:
    """Factory function to load and configure a tokenizer from config.

    Args:
        config: Configuration with a ``model`` section containing
            ``model_id`` and ``tokenizer`` settings.

    Returns:
        Configured tokenizer.
    """
    model_id = config.model.model_id
    tokenizer_kwargs = {
        "trust_remote_code": config.model.get("trust_remote_code", False),
        "use_fast": config.model.tokenizer.get("use_fast", True),
        "padding_side": config.model.tokenizer.get("padding_side", "right"),
        "truncation_side": config.model.tokenizer.get("truncation_side", "right"),
    }

    logger.info("Loading tokenizer: %s", model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id, **tokenizer_kwargs)

    # Ensure special tokens
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer
