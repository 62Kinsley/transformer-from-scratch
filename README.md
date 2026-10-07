# Transformer from Scratch

A PyTorch implementation of a small decoder-only language model, with an ASCII BPE tokenizer and a reproducible training workflow. Five configurations were trained and evaluated on the assignment's supplied, GPT-2-tokenized C4 data. The best 3.32M-parameter model reached **415.47 validation perplexity**, a **63.54% reduction** from the baseline.

## Implementation

- **Tokenizer:** ASCII BPE vocabulary learning, deterministic pair merging, encoding/decoding, and JSON serialization.
- **Model:** causal multi-head self-attention, learned positional embeddings, pre-layer normalization, residual connections, GELU feed-forward layers, and tied input/output embeddings.
- **Training:** next-token cross-entropy, AdamW, warmup and cosine learning-rate scheduling, gradient accumulation, and sequential validation.
- **Experiment workflow:** memory-mapped token caches, model/optimizer/random-state checkpoints, resume checks, estimated training-FLOP accounting, local metrics, and optional Weights & Biases logging.

The custom ASCII BPE is a separate implementation exercise. The reported language-model experiments use the supplied C4 token IDs and the **GPT-2 vocabulary through tiktoken**.

## Measured results

| Configuration | Parameters | Optimizer updates | Validation PPL | Estimated training FLOPs |
| --- | ---: | ---: | ---: | ---: |
| GPT-tiny (baseline) | 1,637,792 | 2,000 | 1,139.54 | 8.13 × 10¹³ |
| GPT-tiny-lr1e-3 | 1,637,792 | 2,000 | 803.03 | 8.13 × 10¹³ |
| GPT-tiny-depth4 | 1,663,200 | 2,000 | 782.75 | 8.34 × 10¹³ |
| GPT-tiny-width64 | 3,324,736 | 2,000 | 593.26 | 1.65 × 10¹⁴ |
| **GPT-tuned-4000** | **3,324,736** | **4,000** | **415.47** | **3.30 × 10¹⁴** |

All five runs used model seed **42**, Apple MPS, and FP32. Validation used identical sequence boundaries and **4,958,080 scored next-token targets**. The best configuration has 2 layers, 4 attention heads, hidden width 64, and a 128-token context. It was trained afresh for 4,000 updates, using approximately **330 trillion estimated training FLOPs**; all five runs together used 7.41 × 10¹⁴.

These are single-seed measurements selected by validation perplexity, without an independent test-set result or repeated-seed uncertainty estimates. Exact measurements are in [results.csv](reports/github/results.csv).

![Training loss versus optimizer updates and estimated training FLOPs](reports/github/training-curves.png)

![Validation perplexity comparison](reports/github/validation-comparison.png)

## Setup

Run commands from the repository root with Python 3.11:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

For a small educational example that does not require the C4 dataset:

```bash
python demo_transformer.py
```

The first use of tiktoken may download its encoding data.

## Reproduce training

Download the original assignment dataset and prepare the memory-mapped cache:

```bash
curl -L --fail https://huggingface.co/datasets/yimingzhang/llms-hw2/resolve/main/tokens.npz -o data/tokens.npz
python scripts/prepare_training_data.py
```

The compressed download is approximately 570 MB; the cache requires approximately 2.1 GB of additional disk space. Start a baseline run with external experiment logging disabled:

```bash
python scripts/run_training_experiment.py --config configs/GPT-tiny.yaml --device auto --seed 42 --wandb-mode disabled --eval-batch-size 32
```

`--device auto` selects CUDA, MPS, or CPU according to availability. CPU training can be slow. Use `configs/GPT-tuned-4000.yaml` to reproduce the best configuration. Results are written to the configuration's `outputs/` directory, which must be new for a fresh run.

Resume an existing run using the same configuration and seed:

```bash
python scripts/run_training_experiment.py --config configs/GPT-tiny.yaml --device auto --seed 42 --wandb-mode disabled --eval-batch-size 32 --resume
```

Checkpoints are saved every 250 optimizer updates by default. Resume restores the model, optimizer, and random states and checks the saved configuration and provenance. For W&B logging, use `--wandb-mode offline` to keep local logs, or authenticate with `wandb login` and use `--wandb-mode online`.

## Checks and reports

Run the focused tokenizer, model, and training tests:

```bash
python -m pytest tests/test_tokenizer.py tests/test_model.py tests/test_train.py
```

The tokenizer suite downloads Tiny Shakespeare for one test. These commands cover the implemented core; generation and external-model evaluation exercises are outside the reported scope.

After completing training, regenerate local reports and plots:

```bash
python -m pip install -r requirements-reporting.txt
python scripts/summarize_training_experiments.py --root outputs
```

The script writes detailed artifacts under `reports/training/`; the public summaries and charts are under `reports/github/`.

## Repository contents

- `src/tokenizer/`, `src/lm/`: tokenizer and language-model code.
- `tests/`, `configs/`, `scripts/`: checks, experiment configurations, and training/reporting utilities.
- `data/`: small tokenizer and text fixtures; download large training data separately.
- `reports/github/`: selected experiment results and figures.

Datasets, memory-mapped caches, model weights, resumable checkpoints, local experiment logs, and virtual environments are excluded from version control. Training creates these artifacts locally.

## Attribution

This project builds on the **CMU 11-667 Homework 2: Transformers from Scratch (2024.1.3)** starter. Its original instructions are preserved in [ASSIGNMENT_README.md](ASSIGNMENT_README.md).

The starter contains adaptations from [nanoGPT](https://github.com/karpathy/nanoGPT) and [PyTorch](https://pytorch.org/). Their original notices are retained in [copyright/nanoGPT](copyright/nanoGPT) and [copyright/pytorch](copyright/pytorch).
