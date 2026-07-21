# API Reference

## Python API

### PEFTTrainer

The main training orchestrator.

```python
from src.training.trainer import PEFTTrainer

trainer = PEFTTrainer(config)
trainer.prepare()
result = trainer.train()
trainer.save_model("outputs/my-model")
```

| Method | Description |
|--------|-------------|
| `prepare()` | Load model, tokenizer, dataset, and configure PEFT |
| `train()` | Run the training loop |
| `evaluate()` | Run evaluation on eval dataset |
| `save_model(path, push_to_hub, merge_adapters)` | Save fine-tuned model |

### DatasetFactory

Creates preprocessed datasets from various sources.

```python
from src.data.dataset_factory import DatasetFactory

factory = DatasetFactory(config, tokenizer)
factory.create_dataset(tokenize=True)
train_data = factory.get_train_dataset()
eval_data = factory.get_eval_dataset()
```

### ModelLoader

Loads and configures models with quantization and Unsloth.

```python
from src.models.model_loader import ModelLoader

loader = ModelLoader(config)
model = loader.load_model()
loader.print_model_summary()
```

### PEFTConfigurator

Configures and applies PEFT methods.

```python
from src.models.peft_configurator import PEFTConfigurator

configurator = PEFTConfigurator(config)
peft_config = configurator.get_config()
model = configurator.apply_peft(base_model)
```

### Evaluator

Evaluates fine-tuned models.

```python
from src.evaluation.evaluator import Evaluator

evaluator = Evaluator(config, model, tokenizer)
results = evaluator.evaluate_dataset(dataset)
evaluator.print_results(results)
```

### ModelServer

Serves models for inference.

```python
from src.api.model_serving import ModelServer

server = ModelServer(model_id="meta-llama/Llama-2-7b-hf")
server.load()
server.load_adapter("path/to/adapter")
output = server.generate(["Hello, world!"])
```

### WandbLogger

Logs experiments to Weights & Biases.

```python
from src.utils.wandb_logger import WandbLogger

logger = WandbLogger(config)
logger.init()
logger.log_metrics({"loss": 0.12})
logger.log_model_artifact("path/to/model", "my-model")
logger.finish()
```

---

## CLI API

### Training

```bash
# Basic training
python scripts/train.py --model_id meta-llama/Llama-2-7b-hf --dataset yahma/alpaca-cleaned

# With custom config
python scripts/train.py --config config/model_configs/mistral_7b.yaml

# Override parameters
python scripts/train.py --learning_rate 1e-4 --num_epochs 5 --batch_size 2

# Multi-GPU
python scripts/train.py --num_processes 4

# Resume from checkpoint
python scripts/train.py --resume_from_checkpoint outputs/checkpoint-500
```

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--config` | str | None | Path to YAML config file |
| `--model_id` | str | None | Hugging Face model ID |
| `--peft_method` | str | None | lora, qlora, adalora, prefix_tuning |
| `--learning_rate` | float | None | Learning rate |
| `--batch_size` | int | None | Per-device train batch size |
| `--num_epochs` | int | None | Number of training epochs |
| `--dataset` | str | None | Hugging Face dataset ID |
| `--bf16` | flag | None | Use bfloat16 precision |
| `--quantization` | str | None | 4bit, 8bit, none |
| `--no_wandb` | flag | False | Disable W&B logging |

### Evaluation

```bash
python scripts/evaluate.py --model_path outputs/my-model --dataset yahma/alpaca-cleaned
```

### Inference

```bash
# Single prompt
python scripts/inference.py --model_path outputs/my-model --prompt "What is deep learning?"

# Interactive mode
python scripts/inference.py --model_path outputs/my-model --interactive

# Start API server
python scripts/inference.py --model_path outputs/my-model --serve --port 8000
```

### Convert to HF

```bash
python scripts/convert_to_hf.py --model_path outputs/my-model --push_to_hub --repo_id my-org/my-model
```

---

## REST API

### Health Check

```http
GET /health
```

Response:
```json
{"status": "ok", "model_loaded": true, "gpu_available": true}
```

### Generate Text

```http
POST /generate
Content-Type: application/json

{
  "prompt": "What is deep learning?",
  "max_new_tokens": 256,
  "temperature": 0.7,
  "stream": false
}
```

### Batch Generate

```http
POST /generate/batch
Content-Type: application/json

{
  "prompts": ["Prompt 1", "Prompt 2"],
  "max_new_tokens": 256,
  "temperature": 0.7
}
```

### Model Info

```http
GET /model/info
```

### Load Model

```http
POST /model/load?model_id=meta-llama/Llama-2-7b-hf
```

---

## Configuration Reference

The engine uses YAML configuration files. See `config/default_config.yaml` for the full schema.

### Key Sections

| Section | Description |
|---------|-------------|
| `project` | Project name, output directory, seed |
| `model` | Model ID, type, tokenizer settings |
| `peft` | PEFT method and parameters |
| `quantization` | BitsAndBytes quantization settings |
| `unsloth` | Unsloth optimization settings |
| `training` | Training hyperparameters |
| `data` | Dataset configuration |
| `wandb` | W&B logging configuration |
| `evaluation` | Evaluation metrics and generation settings |
| `api` | API server configuration |
| `hardware` | Hardware/resource limits |
