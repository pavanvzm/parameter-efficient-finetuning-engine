"""Parameter-Efficient Fine-Tuning Engine.

A modular, production-ready system for fine-tuning large language models
using parameter-efficient techniques (LoRA, QLoRA, AdaLoRA, Prefix Tuning).
"""

__version__ = "0.1.0"

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)
