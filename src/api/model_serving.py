"""Model serving utilities for PEFT fine-tuned models.

Provides model loading, LoRA weight merging, and device management
for deployment scenarios.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
from omegaconf import DictConfig
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerFast,
)

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class ModelServer:
    """Production model server for PEFT fine-tuned models.

    Handles model loading, adapter management, device placement,
    and optional LoRA weight merging for deployment.

    Usage:
        >>> server = ModelServer(model_id="meta-llama/Llama-2-7b-hf")
        >>> server.load_adapter("path/to/lora-weights")
        >>> outputs = server.generate(["Hello, world!"])
    """

    def __init__(
        self,
        model_id: str,
        adapter_path: Optional[str] = None,
        device_map: Optional[str] = None,
        torch_dtype: Optional[torch.dtype] = None,
        load_in_4bit: bool = False,
        load_in_8bit: bool = False,
        use_unsloth: bool = True,
        max_seq_length: int = 2048,
    ) -> None:
        """Initialize the model server.

        Args:
            model_id: Base model ID from Hugging Face Hub.
            adapter_path: Optional path to LoRA adapter weights.
            device_map: Device mapping strategy (default: ``"auto"``).
            torch_dtype: Model dtype.
            load_in_4bit: Whether to load in 4-bit.
            load_in_8bit: Whether to load in 8-bit.
            use_unsloth: Whether to use Unsloth for fast inference.
            max_seq_length: Maximum sequence length for Unsloth.
        """
        self._model_id = model_id
        self._adapter_path = adapter_path
        self._device_map = device_map or ("auto" if torch.cuda.is_available() else "cpu")
        self._torch_dtype = torch_dtype or (
            torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            else torch.float16
        )
        self._load_in_4bit = load_in_4bit
        self._load_in_8bit = load_in_8bit
        self._use_unsloth = use_unsloth
        self._max_seq_length = max_seq_length

        self._model: Optional[PreTrainedModel] = None
        self._tokenizer: Optional[PreTrainedTokenizerFast] = None
        self._loaded: bool = False

    def load(self) -> None:
        """Load the base model and tokenizer.

        Raises:
            RuntimeError: If model loading fails.
        """
        logger.info("Loading model: %s", self._model_id)

        try:
            if self._use_unsloth:
                self._load_with_unsloth()
            else:
                self._load_standard()
            self._loaded = True
            logger.info("Model loaded successfully")
        except Exception as exc:
            raise RuntimeError(f"Failed to load model: {exc}") from exc

    def _load_with_unsloth(self) -> None:
        """Load model using Unsloth for optimized inference."""
        try:
            from unsloth import FastLanguageModel
        except ImportError as exc:
            logger.warning(
                "Unsloth not available, falling back to standard loading: %s", exc
            )
            self._load_standard()
            return

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=self._model_id,
            max_seq_length=self._max_seq_length,
            dtype=self._torch_dtype,
            load_in_4bit=self._load_in_4bit,
            load_in_8bit=self._load_in_8bit,
            device_map=self._device_map,
        )

        # Enable fast inference
        FastLanguageModel.for_inference(model)

        self._model = model
        self._tokenizer = tokenizer

    def _load_standard(self) -> None:
        """Load model using standard Transformers."""
        self._tokenizer = AutoTokenizer.from_pretrained(self._model_id)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        self._model = AutoModelForCausalLM.from_pretrained(
            self._model_id,
            torch_dtype=self._torch_dtype,
            device_map=self._device_map,
            load_in_4bit=self._load_in_4bit,
            load_in_8bit=self._load_in_8bit,
        )

    def load_adapter(self, adapter_path: str) -> None:
        """Load LoRA adapter weights.

        Args:
            adapter_path: Path to adapter weights directory.

        Raises:
            RuntimeError: If model is not loaded or loading fails.
        """
        if self._model is None:
            raise RuntimeError("Model must be loaded before loading adapters")

        logger.info("Loading adapter from: %s", adapter_path)
        try:
            if self._use_unsloth:
                from unsloth import FastLanguageModel
                model, tokenizer = FastLanguageModel.from_pretrained(
                    model_name=self._model_id,
                    max_seq_length=self._max_seq_length,
                    dtype=self._torch_dtype,
                    load_in_4bit=self._load_in_4bit,
                    load_in_8bit=self._load_in_8bit,
                    device_map=self._device_map,
                    adapter_name=adapter_path,
                )
                FastLanguageModel.for_inference(model)
                self._model = model
                self._tokenizer = tokenizer
            else:
                self._model = PeftModel.from_pretrained(self._model, adapter_path)
                self._model.eval()

            self._adapter_path = adapter_path
            logger.info("Adapter loaded successfully")
        except Exception as exc:
            raise RuntimeError(f"Failed to load adapter: {exc}") from exc

    def merge_and_unload(self) -> PreTrainedModel:
        """Merge LoRA adapter weights into the base model.

        Returns:
            Model with merged weights.
        """
        if self._model is None:
            raise RuntimeError("No model loaded")

        logger.info("Merging LoRA adapters...")
        if self._use_unsloth:
            from unsloth import FastLanguageModel
            merged = FastLanguageModel.merge_and_unload(self._model)
        else:
            merged = self._model.merge_and_unload()

        logger.info("Adapters merged successfully")
        return merged

    @torch.no_grad()
    def generate(
        self,
        prompts: Union[str, List[str]],
        **gen_kwargs: Any,
    ) -> Union[str, List[str]]:
        """Generate text completions.

        Args:
            prompts: Single prompt string or list of prompts.
            **gen_kwargs: Generation parameters overriding defaults.

        Returns:
            Generated text string or list of strings.
        """
        if not self._loaded or self._model is None or self._tokenizer is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        single_input = isinstance(prompts, str)
        prompt_list = [prompts] if single_input else prompts

        # Default generation config
        defaults = {
            "max_new_tokens": 256,
            "do_sample": True,
            "temperature": 0.7,
            "top_p": 0.9,
            "repetition_penalty": 1.1,
            "pad_token_id": self._tokenizer.pad_token_id,
            "eos_token_id": self._tokenizer.eos_token_id,
        }
        defaults.update(gen_kwargs)

        # Tokenize
        encoded = self._tokenizer(
            prompt_list,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048,
        ).to(self._model.device)

        # Generate
        outputs = self._model.generate(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
            **defaults,
        )

        # Decode
        generations = self._tokenizer.batch_decode(
            outputs[:, encoded["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )
        generations = [g.strip() for g in generations]

        return generations[0] if single_input else generations

    @torch.no_grad()
    def generate_streaming(self, prompt: str, **gen_kwargs: Any):
        """Generate text with token-by-token streaming.

        Args:
            prompt: Input prompt.
            **gen_kwargs: Generation parameters.

        Yields:
            Generated tokens one at a time.
        """
        if not self._loaded or self._model is None or self._tokenizer is None:
            raise RuntimeError("Model not loaded")

        encoded = self._tokenizer(
            prompt, return_tensors="pt",
            truncation=True, max_length=2048,
        ).to(self._model.device)

        defaults = {
            "max_new_tokens": 256,
            "do_sample": True,
            "temperature": 0.7,
            "pad_token_id": self._tokenizer.pad_token_id,
            "eos_token_id": self._tokenizer.eos_token_id,
        }
        defaults.update(gen_kwargs)

        input_len = encoded["input_ids"].shape[1]

        for _ in range(defaults["max_new_tokens"]):
            outputs = self._model.generate(
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
                max_new_tokens=1,
                **{k: v for k, v in defaults.items() if k != "max_new_tokens"},
            )
            new_token = outputs[0, -1:]

            if new_token.item() == self._tokenizer.eos_token_id:
                break

            yield self._tokenizer.decode(new_token, skip_special_tokens=True)
            encoded["input_ids"] = torch.cat(
                [encoded["input_ids"], new_token.unsqueeze(0)], dim=-1
            )
            attention_pad = torch.ones(
                1, 1, dtype=encoded["attention_mask"].dtype,
                device=self._model.device,
            )
            encoded["attention_mask"] = torch.cat(
                [encoded["attention_mask"], attention_pad], dim=-1
            )

    def save_pretrained(self, save_path: str, merge_adapters: bool = True) -> str:
        """Save the model for deployment.

        Args:
            save_path: Directory to save the model.
            merge_adapters: Whether to merge LoRA weights first.

        Returns:
            Path to saved model.
        """
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("No model loaded")

        save_dir = Path(save_path)
        save_dir.mkdir(parents=True, exist_ok=True)

        if merge_adapters and self._adapter_path:
            model_to_save = self.merge_and_unload()
        else:
            model_to_save = self._model

        model_to_save.save_pretrained(str(save_dir))
        self._tokenizer.save_pretrained(str(save_dir))

        logger.info("Model saved to %s", save_dir)
        return str(save_dir)

    def unload(self) -> None:
        """Free model from memory."""
        if self._model is not None:
            del self._model
            self._model = None
        if self._tokenizer is not None:
            del self._tokenizer
            self._tokenizer = None
        self._loaded = False
        torch.cuda.empty_cache()
        logger.info("Model unloaded from memory")

    @property
    def model(self) -> Optional[PreTrainedModel]:
        """The loaded model."""
        return self._model

    @property
    def tokenizer(self) -> Optional[PreTrainedTokenizerFast]:
        """The loaded tokenizer."""
        return self._tokenizer

    @property
    def is_loaded(self) -> bool:
        """Whether a model is loaded."""
        return self._loaded

    def __repr__(self) -> str:
        return (
            f"ModelServer(model_id={self._model_id}, "
            f"adapter={self._adapter_path}, "
            f"loaded={self._loaded})"
        )
