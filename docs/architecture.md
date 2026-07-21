# Architecture Documentation

## Overview

The Parameter-Efficient Fine-Tuning (PEFT) Engine is a modular, production-ready system for fine-tuning large language models using parameter-efficient techniques. It supports LoRA, QLoRA, AdaLoRA, and Prefix Tuning with BitsAndBytes quantization and Unsloth optimization.

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                        CLI / API Layer                        │
│  ┌─────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────┐  │
│  │ train.py│  │evaluate.py│  │inference │  │convert_to_hf │  │
│  │         │  │ .py       │  │ .py      │  │ .py          │  │
│  └────┬────┘  └─────┬────┘  └────┬─────┘  └──────┬───────┘  │
└───────┼─────────────┼───────────┼───────────────┼──────────┘
        │             │           │               │
┌───────▼─────────────▼───────────▼───────────────▼──────────┐
│                     Orchestration Layer                      │
│  ┌──────────────────────────────────────────────────────┐   │
│  │              PEFTTrainer (src/training/)              │   │
│  └──────────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────┘
        │             │           │               │
┌───────▼─────┐ ┌────▼────┐ ┌───▼────┐ ┌───────▼────────┐
│ Data Pipeline│ │ Models  │ │Training│ │  Evaluation     │
│              │ │         │ │        │ │                 │
│ • DataLoader │ │•ModelLdr│ │•Trainer│ │ •MetricsCalc    │
│ • Preprocess │ │•PEFTConf│ │•Callbk │ │ •Evaluator      │
│ • DatasetFtry│ │•QuantMgr│ │•Unsloth│ │                 │
└──────────────┘ └─────────┘ └────────┘ └─────────────────┘
        │             │           │               │
┌───────▼─────────────▼───────────▼───────────────▼──────────┐
│                    Utilities / Infra Layer                   │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌───────────┐  │
│  │Logging   │  │Config    │  │W&B Logger│  │API Server │  │
│  │Utils     │  │Parser    │  │          │  │           │  │
│  └──────────┘  └──────────┘  └──────────┘  └───────────┘  │
└─────────────────────────────────────────────────────────────┘
```

## Module Descriptions

### 1. Data Pipeline (`src/data/`)
- **DataLoader**: Unified interface for loading datasets from Hugging Face Hub, JSON, CSV, Parquet, and JSONL files. Supports streaming for large datasets.
- **Preprocessing**: Tokenization pipeline with Alpaca, ChatML, and ShareGPT format support. Configurable padding/truncation.
- **DatasetFactory**: Factory pattern implementation for building train/validation/test splits with automatic preprocessing.

### 2. Models (`src/models/`)
- **ModelLoader**: Dynamic model loading from Hugging Face Hub with BitsAndBytes quantization, Unsloth patching, and gradient checkpointing.
- **PEFTConfigurator**: Strategy pattern for PEFT method selection. Supports LoRA, QLoRA (LoraConfig + k-bit preparation), AdaLoRA, and Prefix Tuning.
- **QuantizationManager**: Fine-grained control over 4-bit/8-bit quantization parameters with hardware validation and memory estimation.

### 3. Training Engine (`src/training/`)
- **Trainer** (PEFTTrainer): Main orchestrator connecting all components. Uses Hugging Face Trainer under the hood with custom callbacks.
- **UnslothOptimizer**: Wraps Unsloth's FastLanguageModel for 2x speed and 50% memory reduction through custom Triton kernels.
- **Callbacks**: Early stopping, GPU memory monitoring, progress tracking, and checkpoint management.

### 4. Evaluation (`src/evaluation/`)
- **MetricsCalculator**: Computes perplexity, BLEU, ROUGE, exact match, and generation statistics.
- **Evaluator**: Evaluation harness with batch generation, metric computation, result serialization, and W&B reporting.

### 5. API (`src/api/`)
- **ModelServer**: Production model serving with adapter management, LoRA merging, and device placement.
- **InferenceServer**: FastAPI REST API with single/batch/streaming endpoints, health checks, and model management.

### 6. Utilities (`src/utils/`)
- **LoggingUtils**: Structured logging with Rich console output and rotating file handlers.
- **ConfigParser**: YAML-based configuration with OmegaConf merging, env var resolution, and CLI override support.
- **WandbLogger**: Production-grade W&B integration with artifact tracking, metric logging, and report generation.

## Data Flow

1. **Configuration** → ConfigParser loads and merges YAML configs
2. **Data** → DatasetFactory loads → PromptBuilder formats → TokenizationPipeline tokenizes
3. **Model** → ModelLoader loads base model → QuantizationManager configures → PEFTConfigurator applies adapters
4. **Training** → PEFTTrainer orchestrates → HuggingFace Trainer trains → Callbacks monitor
5. **Evaluation** → Evaluator generates → MetricsCalculator computes → Results logged to W&B
6. **Deployment** → ModelServer loads → InferenceServer serves REST API

## Design Patterns

| Pattern | Usage |
|---------|-------|
| **Factory** | DatasetFactory creates preprocessed datasets |
| **Strategy** | PEFTConfigurator selects PEFT method |
| **Singleton** | WandbLogger global instance |
| **Observer** | Callbacks observe training events |
| **Facade** | PEFTTrainer provides unified training interface |
| **Builder** | TrainingArguments built from config |
