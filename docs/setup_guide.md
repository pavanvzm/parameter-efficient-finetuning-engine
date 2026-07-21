# Setup Guide

## Parameter-Efficient Fine-Tuning Engine

*A comprehensive guide for installing, configuring, and running the PEFT Engine.*

---

## 1. System Requirements

### Minimum Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| **GPU** | NVIDIA RTX 3090 (24GB) | NVIDIA A100 (80GB) or H100 |
| **GPU Memory** | 8GB (with QLoRA 4-bit) | 24GB+ |
| **RAM** | 16GB | 32GB+ |
| **Storage** | 50GB free | 100GB+ (SSD) |
| **CPU** | 8 cores | 16+ cores |

### Supported GPUs

- **Consumer**: RTX 3090, RTX 4090, RTX 4080
- **Professional**: A100, H100, V100, A10G, A6000
- **Datacenter**: A100 80GB, H100 80GB, H200

### Software Requirements

| Software | Version | Notes |
|----------|---------|-------|
| **OS** | Ubuntu 22.04+ / macOS 14+ / Windows WSL2 | Linux recommended |
| **Python** | 3.10 - 3.12 | 3.10 recommended |
| **CUDA** | 12.1+ | Required for GPU training |
| **cuDNN** | 8.9+ | CUDA Deep Neural Network library |
| **NVIDIA Driver** | 545+ | Latest recommended |
| **Docker** | 24.0+ | Optional, for containerized deployment |

---

## 2. Installation

### Option A: pip Install (Recommended)

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/macOS
# .\venv\Scripts\activate  # Windows

# Upgrade pip
pip install --upgrade pip setuptools wheel

# Install PyTorch with CUDA 12.1
pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu121

# Install PEFT Engine with all dependencies
pip install -r requirements.txt

# Install in development mode
pip install -e ".[dev,api,eval]"
```

### Option B: Docker Installation

```bash
# Build the image
docker build -t peft-engine .

# Run training
docker run --gpus all -v $(pwd):/workspace peft-engine train --model_id meta-llama/Llama-2-7b-hf

# Run API server
docker run --gpus all -p 8000:8000 peft-engine serve

# Or use docker-compose
docker compose up -d api
```

### Option C: Conda Installation

```bash
conda create -n peft-engine python=3.10
conda activate peft-engine
conda install pytorch torchvision cudatoolkit=12.1 -c pytorch -c nvidia
pip install -r requirements.txt
pip install -e .
```

---

## 3. CUDA / cuDNN Setup

### Ubuntu 22.04

```bash
# Check NVIDIA driver
nvidia-smi

# Install CUDA 12.1
wget https://developer.download.nvidia.com/compute/cuda/12.1.0/local_installers/cuda_12.1.0_530.30.02_linux.run
sudo sh cuda_12.1.0_530.30.02_linux.run

# Add to ~/.bashrc
echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc

# Verify
nvcc --version
```

### macOS (Apple Silicon)

- CUDA is not supported on macOS. Training runs on CPU or Metal Performance Shaders (MPS).
- Use `--no_cuda` flag or set `hardware.fallback_to_cpu: true` in config.

### Windows WSL2

```bash
# Install WSL2 with Ubuntu
wsl --install -d Ubuntu-22.04

# Inside WSL2, install CUDA toolkit
wget https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.0-1_all.deb
sudo dpkg -i cuda-keyring_1.0-1_all.deb
sudo apt-get update
sudo apt-get install -y cuda-toolkit-12-1
```

---

## 4. W&B Account Configuration

1. Create account at [wandb.ai](https://wandb.ai)
2. Get your API key from Settings → API Keys
3. Configure:

```bash
# Login
wandb login

# Or set environment variable
export WANDB_API_KEY="your-api-key-here"

# Optional: configure project
export WANDB_PROJECT="peft-finetuning-engine"
```

### Offline Mode

Set `wandb.mode: "offline"` in config or `export WANDB_MODE=offline` to log experiments locally without internet.

---

## 5. Hugging Face Authentication

For gated models (Llama-2, etc.):

```bash
# Login
huggingface-cli login

# Or set token
export HF_TOKEN="your-hf-token"

# Accept model license at https://huggingface.co/meta-llama/Llama-2-7b-hf
```

---

## 6. First Training Run

### Quick Start with QLoRA

```bash
# 5-minute quickstart
python scripts/train.py \
    --model_id meta-llama/Llama-2-7b-hf \
    --dataset yahma/alpaca-cleaned \
    --peft_method qlora \
    --quantization 4bit \
    --num_epochs 1 \
    --max_train_samples 1000 \
    --batch_size 2 \
    --bf16 \
    --output_dir ./outputs/quickstart
```

### Expected Output

```
============================================================
Training completed: loss=0.8542, steps=500
Evaluation metrics: {'eval_loss': 0.8123, 'perplexity': 2.25}
Model saved to: ./outputs/quickstart
============================================================
```

### Verify the Model

```bash
python scripts/inference.py \
    --model_path ./outputs/quickstart \
    --prompt "What is the capital of France?"
```

---

## 7. Directory Structure After First Run

```
outputs/
├── quickstart/
│   ├── checkpoint-500/
│   ├── adapter_model.safetensors
│   ├── adapter_config.json
│   ├── tokenizer.json
│   ├── training_config.yaml
│   └── training_metrics.json
├── logs/
│   └── peft_engine.log
└── wandb/
    └── run-*/...
```

---

## 8. Troubleshooting

### Common Issues

#### CUDA Out of Memory

```
RuntimeError: CUDA out of memory
```

**Solutions:**
1. Reduce `per_device_train_batch_size` (try 1)
2. Increase `gradient_accumulation_steps` (to 16+)
3. Enable 4-bit quantization (`--quantization 4bit`)
4. Enable gradient checkpointing
5. Reduce `max_seq_length` (try 1024)
6. Use Unsloth (`--use_unsloth`)

#### BitsAndBytes Import Error

```
ImportError: bitsandbytes is not installed
```

**Solutions:**
```bash
pip install bitsandbytes
# Or for Windows:
pip install https://github.com/jllllll/bitsandbytes-windows-webui/releases/download/0.41.0/bitsandbytes-0.41.0-py3-none-win_amd64.whl
```

#### Unsloth Import Error

```
ImportError: Unsloth is not installed
```

**Solutions:**
```bash
pip install unsloth
# Or for maximum speed:
pip install "unsloth[cu121] @ git+https://github.com/unslothai/unsloth.git"
```

#### HF Token Required

```
OSError: meta-llama/Llama-2-7b-hf is a gated repository
```

**Solutions:**
```bash
huggingface-cli login
# Enter your Hugging Face token with read access
```

#### W&B Connection Error

```
wandb: Network error (Connection aborted)
```

**Solutions:**
```bash
export WANDB_MODE=offline
# Or set in config: wandb.mode: "offline"
```

### Performance Issues

#### Training is Slow

1. **Enable Unsloth**: `--use_unsloth` (2x speed)
2. **Use bf16**: `--bf16` (requires Ampere+ GPU)
3. **Increase batch size**: if GPU memory allows
4. **Enable tf32**: `training.tf32: true`
5. **Use flash attention**: `pip install flash-attn`
6. **Reduce logging**: `--logging_steps 50`

#### GPU Utilization Low

1. Increase `dataloader_num_workers` (try 8)
2. Increase `per_device_train_batch_size`
3. Disable `group_by_length`
4. Use `--ddp_find_unused_parameters false` for multi-GPU

---

## 9. Best Practices for Hyperparameter Tuning

### LoRA Hyperparameters

| Parameter | Range | Recommendation |
|-----------|-------|---------------|
| `r` (rank) | 8-64 | 16 for 7B models, 32 for 13B+ |
| `lora_alpha` | 16-64 | 32 (twice the rank) |
| `lora_dropout` | 0.0-0.2 | 0.05 for most cases |
| `target_modules` | auto | All linear layers for best results |

### Training Hyperparameters

| Parameter | Range | Recommendation |
|-----------|-------|---------------|
| `learning_rate` | 1e-5 to 5e-4 | 2e-4 for LoRA, 1e-4 for full |
| `batch_size` (total) | 16-128 | 32-64 recommended |
| `num_epochs` | 1-5 | 3 for most datasets |
| `warmup_ratio` | 0.0-0.1 | 0.03 |
| `weight_decay` | 0.0-0.1 | 0.01 |
| `lr_scheduler` | cosine, linear | cosine preferred |

### Quantization Settings

| Setting | 4-bit | 8-bit |
|---------|-------|-------|
| Memory (7B model) | ~4GB | ~8GB |
| Quality retention | 99.5% | 99.9% |
| Speed | ~1x | ~1.1x |
| Recommended rank | 16-32 | 8-16 |

---

## 10. Cost Optimization Strategies

### Spot Instances (AWS/GCP/Azure)

```bash
# Use spot instances for up to 70% cost reduction
python scripts/train.py \
    --model_id mistralai/Mistral-7B-v0.3 \
    --save_steps 100 \
    --save_total_limit 5 \
    --resume_from_checkpoint outputs/checkpoint-latest
```

### Gradient Accumulation

Instead of large batch sizes (which require more GPU memory):

```yaml
training:
  per_device_train_batch_size: 2  # Small per GPU
  gradient_accumulation_steps: 16  # Accumulate to effective batch of 32
```

### Mixed Precision Training

- **bf16**: Recommended for Ampere+ GPUs (A100, RTX 3090+)
- **fp16**: For older GPUs (V100, RTX 2080)
- **tf32**: Enable on Ampere+ (free speedup)

```yaml
training:
  bf16: true  # or fp16: true
  tf32: true  # Ampere+ only
```

### Memory Optimization Checklist

- [ ] Enable QLoRA (4-bit quantization)
- [ ] Enable gradient checkpointing
- [ ] Use Unsloth (50% memory reduction)
- [ ] Reduce max_seq_length to fit your data
- [ ] Use packing for better throughput
- [ ] Enable `gradient_checkpointing_kwargs.use_reentrant: false`

---

## 11. Multi-GPU Training

### Distributed Data Parallel (DDP)

```bash
# 4 GPUs on a single node
python scripts/train.py --num_processes 4 --model_id meta-llama/Llama-2-7b-hf

# Or use torchrun directly
torchrun --nproc_per_node=4 scripts/train.py --model_id meta-llama/Llama-2-7b-hf
```

### FSDP (Fully Sharded Data Parallel)

```yaml
training:
  fsdp: "full_shard auto_wrap"
  fsdp_config:
    fsdp_offload_params: "false"
    fsdp_transformer_layer_cls_to_wrap: ["LlamaDecoderLayer"]
```

### DeepSpeed

```yaml
training:
  deepspeed: "config/ds_config.json"
```

---

## 12. Environment Variables Reference

| Variable | Description | Default |
|----------|-------------|---------|
| `HF_TOKEN` | Hugging Face API token | - |
| `WANDB_API_KEY` | W&B API key | - |
| `WANDB_PROJECT` | W&B project name | peft-finetuning-engine |
| `WANDB_MODE` | W&B mode (online/offline/disabled) | online |
| `CUDA_VISIBLE_DEVICES` | GPU devices to use | all |
| `PEFT_LOG_LEVEL` | Logging level | INFO |
| `PEFT_OVERRIDE_*` | Any config override | - |
| `TORCH_CUDNN_V8_API_ENABLED` | cuDNN v8 API | 1 |
| `HF_HUB_ENABLE_HF_TRANSFER` | HF transfer acceleration | 1 |

---

## 13. Next Steps

1. **Run the quickstart** to verify your setup
2. **Explore the notebooks** in `notebooks/` directory
3. **Customize configs** for your model and dataset
4. **Run evaluations** to compare PEFT methods
5. **Deploy the API** for production serving

### Useful Commands

```bash
# Run quickstart notebook
jupyter notebook notebooks/01_quickstart.ipynb

# Run tests
pytest tests/ -v --cov=src

# Format code
black src/ scripts/
isort src/ scripts/

# Type check
mypy src/

# Generate docs
mkdocs serve

# Convert setup guide to PDF
pandoc docs/setup_guide.md -o docs/setup_guide.pdf --pdf-engine=xelatex
```

---

*For issues, feature requests, or contributions, please open an issue on GitHub.*
