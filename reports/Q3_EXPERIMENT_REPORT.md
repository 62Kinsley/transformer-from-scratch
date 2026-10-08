# Q3 Experiment Report: Training the Transformer (Q3.3, Q3.4, Q3.5)

This file is a complete record of the experiments run for Problem 3 of `Assignment_2__Transformer.pdf`
(CMU 11-667 HW2, "Transformers from Scratch"). It is meant to be read without any other context: a reader
should be able to understand what was done, check the numbers, and write the report answers from this file
alone. All numbers below come from files in `outputs/` and from the W&B project listed in §1.

Status as of 2026-10-08:
- **Q3.3:** done; draft answers in §3.
- **Q3.4:** done; draft answers in §4.
- **Q3.5:** done; final val PPL **38.19** (target < 50); draft answer in §5.4.

---

## 1. Environment and reproducibility

| Item | Value |
|---|---|
| Hardware | NVIDIA GeForce RTX 5090, Intel i9-13900K, 32 GB DDR5 (running at 4800, XMP off; see §6.3), Windows 11 Pro |
| Python / env | Python 3.11.17 (installed by `uv`), project venv `.venv/` |
| PyTorch | 2.11.0+cu128 (CUDA 12.8) |
| Precision | bfloat16 autocast on CUDA, fp32 weights and optimizer (`training_dtype: "bfloat16 autocast"` in every run's metadata) |
| Optimizer | AdamW, betas (0.9, 0.95); cosine LR schedule with linear warmup (`src/lm/train.py`) |
| Data | Supplied pre-tokenized C4 subset `data/tokens.npz` (GPT-2 vocabulary, 50,257 tokens): 520,386,840 train tokens and 5,000,000 validation tokens, cached as `data/cache/{train,val}-int32.npy` |
| Validation | Same fixed sequential pass for every run: 39,040 sequences × 128 tokens, 4,958,080 scored next-token targets. `val PPL = exp(val loss)` |
| Seed | 42 for every run |
| Runner | `scripts/run_training_experiment.py --config <yaml> --device auto --seed 42 --wandb-mode online --eval-batch-size 32 [--flop-budget N]` |
| W&B project | https://wandb.ai/su-qin-northeastern-university/llms-hw2 (a run URL is `.../runs/<id>`, with ids listed in the tables) |
| Per-run artifacts | `outputs/<group>/<run>/`: `config.yaml`, `eval.json` (val loss/PPL), `metadata.json` (params, FLOPs, timings, W&B URL), `history.jsonl` (train loss and LR every step), `model.pt` |

**FLOP accounting** comes from the provided code (`src/lm/model.py`, after nanoGPT):

```
flops_per_token = 6 * n_params + 12 * n_layer * n_embd * n_positions
train FLOPs     = flops_per_token * batch_size * seq_len * grad_accumulation_steps * num_training_steps
```

`n_params` includes the tied 50,257 × `n_embd` token embedding, which makes up most of the parameters in these
small models. So **width is expensive and depth is cheap** under this accounting: going from 2 to 6 layers at
`n_embd=64` costs only about 7% more FLOPs per token. This drives several of the Q3.4 results.

**Determinism check:** with the same seed and config, runs on this machine reproduce the validation loss to
every printed digit. GPT-tiny was run twice and gave 7.04974 both times; `r3-d256L4-lr5e-3-bs64` was rerun
after a crash and gave 5.740946 again.

---

## 2. Code changes made during this work

None of these changes affect the model math or the loss. They fix setup, logging and robustness problems.

1. **`setup.py`:** `read_requirements()` never added lines to its list, so `pip install -e .` installed no
   dependencies. It now adds each non-empty, non-comment line.
2. **`src/lm/train.py`:** the progress-bar throughput readout timed steps with `time.time()`, which ticks in about
   16 ms steps on Windows. That gave `dt == 0` and a `ZeroDivisionError` for fast steps. It now uses
   `time.perf_counter()` and `max(dt, 1e-9)`. This only affects the displayed TFLOPS.
3. **`scripts/run_training_experiment.py`:**
   - New `--flop-budget` option, default `1e15`, so Q3.4 runs are still capped at the assignment limit. It
     is used for the 1e16 scaling tests and the 1e17 Q3.5 run, and recorded as `flop_budget` in metadata.
   - Checkpoint safety, added after a system crash zero-filled checkpoint files (§6.3):
     - each checkpoint is written to a temporary file, `fsync`ed and then renamed into place;
     - the previous checkpoint is kept as `resume.prev.pt`;
     - `--resume` falls back to it if `resume.pt` is unreadable.
     - Verified with a test: a run interrupted after step 1,000, with its newest checkpoint deliberately
       zeroed, resumed from `resume.prev.pt` and finished with exactly the same validation loss as an
       uninterrupted run (7.251513).
4. **New configs:**
   - `configs/GPT-tiny-6000.yaml`: GPT-tiny with 6,000 steps.
   - `configs/q34/*.yaml`: all Q3.4 and scaling-test runs.
   - `configs/q35/*.yaml`: the Q3.5 run.

---

## 3. Q3.3: GPT-tiny baseline

### 3.1 Question (from the PDF)

> What is the validation loss after training with the configuration provided in `GPT-tiny.yaml`? For approximately
> how many training steps should the model be trained to achieve optimal performance? Report the training loss
> curve (use a screenshot from weights & biases).
> Deliverables: **A.** validation loss for GPT-tiny. **B.** number of training steps needed for GPT-tiny to
> saturate in training loss. **C.** training curve for GPT-tiny.

### 3.2 Configuration (`configs/GPT-tiny.yaml`, unmodified)

`n_embd=32, n_head=2, n_layer=2, n_positions=128, batch_size=32, seq_len=128, num_warmup_steps=10,
num_training_steps=2000, grad_accumulation_steps=1, max_lr=5e-4, min_lr=1e-4`. That's 1,637,792 parameters and
8.13e13 training FLOPs.

### 3.3 Runs

| Run | Steps | Val loss | Val PPL | Train time | W&B id |
|---|---:|---:|---:|---:|---|
| GPT-tiny (provided config) | 2,000 | **7.0497** | 1152.6 | 29 s (34 s W&B runtime) | `2212d930` |
| GPT-tiny-6000 (same, `num_training_steps: 6000`) | 6,000 | 6.3948 | 598.7 | 85 s | `10a0e7e4` |

An earlier run of the same config on Apple MPS in fp32, recorded in `reports/github/results.csv`, gave val loss
7.0384 (PPL 1139.5). The 0.012 difference comes from hardware and numerics, not a meaningful change.

### 3.4 Training-loss curve data

These are mean training losses per window, from `history.jsonl`. The logged loss is a rolling mean of the last
20 steps.

GPT-tiny, 2,000 steps (250-step windows):

| Steps | 0–250 | 250–500 | 500–750 | 750–1000 | 1000–1250 | 1250–1500 | 1500–1750 | 1750–2000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mean train loss | 9.407 | 8.010 | 7.724 | 7.473 | 7.338 | 7.266 | 7.233 | 7.176 |

The final logged train loss is 7.127.

GPT-tiny-6000 (500-step windows; the 2,000-step run is shown for comparison):

| Steps | 0–500 | 500–1k | 1k–1.5k | 1.5k–2k | 2k–2.5k | 2.5k–3k | 3k–3.5k | 3.5k–4k | 4k–4.5k | 4.5k–5k | 5k–5.5k | 5.5k–6k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6,000-step run | 8.701 | 7.548 | 7.179 | 6.991 | 6.856 | 6.765 | 6.716 | 6.652 | 6.626 | 6.613 | 6.601 | 6.580 |
| 2,000-step run | 8.705 | 7.597 | 7.302 | 7.204 | | | | | | | | |

### 3.5 Interpretation

- With the provided 2,000-step schedule, the loss is still falling when training ends. The drop per 250
  steps shrinks to about 0.03–0.06, but the curve has not leveled off. Part of the late flattening comes from
  the cosine LR decaying to `min_lr` at step 2,000, not from the model running out of things to learn.
- The 6,000-step run keeps improving by about 0.1 per 500 steps through step 3,500, then flattens to about
  0.01–0.03 per 500 steps after about **4,000 steps**.
- Training longer roughly halves validation perplexity (1152.6 → 598.7) with the same model.

### 3.6 Draft answers

- **A.** Validation loss with `GPT-tiny.yaml` is **7.050** (perplexity 1152.6).
- **B.** About **4,000 training steps**. With the default 2,000 steps the training loss is still decreasing
  at the end of the schedule. A 6,000-step run shows it flattening at about 4,000 steps, with improvements
  under 0.03 per 500 steps after that.
- **C.** Screenshot the `train-loss` chart of W&B run `2212d930`. Optionally overlay `10a0e7e4` (6,000 steps)
  to support B.

---

## 4. Q3.4: hyperparameter search within 1e15 FLOPs

### 4.1 Question (from the PDF)

> Assume that you have a compute budget of 1e+15 FLOPs for training. Experiment with your model and training
> hyperparameters to find the best configuration when training with at most 1e+15 FLOPs … You are free to modify
> `n_embd`, `n_head`, `n_positions`, `n_layer`; and `batch_size`, `seq_len`, `grad_accumulation_steps`,
> `num_training_steps`. You will use perplexity of a withheld validation set to evaluate which configuration is
> best.
> Deliverables: report results for **at most five** configurations (what was changed and the resulting validation
> PPL), and the final YAML for the best setting. **A.** one paragraph on experimental procedure. **B.** one paragraph
> on experimental results. **C.** the final YAML.

The next question, **Q3.5**, matters for the choice here: it requires training *"using the model configuration
reported above"* with up to 100 times more FLOPs (1e17), without changing model hyperparameters. The goal is
validation/test PPL **< 50** for full marks (< 75 for half), and `model.pt` must be **< 100 MB**, about 25M fp32
parameters.

### 4.2 Procedure

- Every Q3.4 run uses the **full 1e15 budget**. `num_training_steps = floor(1e15 / (flops_per_token × batch ×
  seq_len))`, and the runner refuses any config over 1e15.
- Fixed in all runs: `seq_len = n_positions = 128`, `grad_accumulation_steps = 1`, seed 42, and the same
  validation set.
- Round 1 used `num_warmup_steps = 10` and `min_lr = 1e-4`. From Round 2 on, `num_warmup_steps = 2%` of
  steps and `min_lr = max_lr / 10`.
- **Round 1 (shape):** five model shapes at `max_lr=1e-3`, batch 32.
- **Round 2 (LR × batch):** `max_lr` ∈ {2e-3, 3e-3} × batch ∈ {16, 32} for d256 L4; batch 16 for d256 L8; both
  batch sizes for d128 L4.
- **Round 3A (batch 64 and fair tests):** batch 64 for d128 L4 and d256 L4; `max_lr` 5e-3 for d256 L4; batch 32
  with `max_lr` 3e-3 for d256 L8.
- **Scaling test (outside the 1e15 rule; used only to choose a model for Q3.5):** the best settings of d128 L4,
  d256 L4 and d256 L8 retrained at **1e16** with the same hyperparameters (steps and warmup scale with the
  budget).

### 4.3 All 1e15 runs

Columns: `params` counts all parameters, including the tied embedding. FLOPs are planned training FLOPs.
Train time is wall-clock training on the RTX 5090, excluding validation.

| Run | n_embd | n_head | n_layer | batch | steps | warmup | max_lr | min_lr | params | FLOPs | val loss | **val PPL** | train s | W&B id |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| r1-d64-L2 | 64 | 4 | 2 | 32 | 12119 | 10 | 1e-3 | 1e-4 | 3,324,736 | 1.000e15 | 5.6775 | 292.2 | 172 | 2d6cb02b |
| r1-d64-L6 | 64 | 4 | 6 | 32 | 11231 | 10 | 1e-3 | 1e-4 | 3,524,672 | 1.000e15 | 5.5652 | 261.2 | 295 | 330d0250 |
| r1-d128-L4 | 128 | 4 | 4 | 32 | 5518 | 10 | 1e-3 | 1e-4 | 7,242,624 | 9.999e14 | 5.5330 | 252.9 | 108 | 54ead13f |
| r1-d256-L4 | 256 | 8 | 4 | 32 | 2493 | 10 | 1e-3 | 1e-4 | 16,058,112 | 9.999e14 | 5.8470 | 346.2 | 55 | c9ff82f7 |
| r1-d256-L8 | 256 | 8 | 8 | 32 | 2061 | 10 | 1e-3 | 1e-4 | 19,217,152 | 9.999e14 | 5.9636 | 389.0 | 72 | 0d00ccfb |
| r2-d128L4-lr2e-3-bs16 | 128 | 4 | 4 | 16 | 11036 | 221 | 2e-3 | 2e-4 | 7,242,624 | 9.999e14 | 5.6433 | 282.4 | 133 | a89b8e6e |
| r2-d128L4-lr2e-3-bs32 | 128 | 4 | 4 | 32 | 5518 | 110 | 2e-3 | 2e-4 | 7,242,624 | 9.999e14 | 5.4502 | 232.8 | 112 | 2a52f996 |
| r2-d256L4-lr2e-3-bs16 | 256 | 8 | 4 | 16 | 4986 | 100 | 2e-3 | 2e-4 | 16,058,112 | 9.999e14 | 5.8523 | 348.0 | 65 | ead6a922 |
| r2-d256L4-lr2e-3-bs32 | 256 | 8 | 4 | 32 | 2493 | 50 | 2e-3 | 2e-4 | 16,058,112 | 9.999e14 | 5.7317 | 308.5 | 54 | 8c8e3551 |
| r2-d256L4-lr3e-3-bs16 | 256 | 8 | 4 | 16 | 4986 | 100 | 3e-3 | 3e-4 | 16,058,112 | 9.999e14 | 5.8752 | 356.1 | 66 | c6e7abcf |
| r2-d256L4-lr3e-3-bs32 | 256 | 8 | 4 | 32 | 2493 | 50 | 3e-3 | 3e-4 | 16,058,112 | 9.999e14 | 5.7084 | 301.4 | 55 | 61b76a4e |
| r2-d256L8-lr2e-3-bs16 | 256 | 8 | 8 | 16 | 4122 | 82 | 2e-3 | 2e-4 | 19,217,152 | 9.999e14 | 5.9770 | 394.3 | 85 | bf021831 |
| r2-d256L8-lr3e-3-bs16 | 256 | 8 | 8 | 16 | 4122 | 82 | 3e-3 | 3e-4 | 19,217,152 | 9.999e14 | 6.0304 | 415.9 | 89 | 8ebf3352 |
| **r3-d128L4-lr2e-3-bs64** | 128 | 4 | 4 | 64 | 2759 | 55 | 2e-3 | 2e-4 | 7,242,624 | 9.999e14 | 5.3116 | **202.7** | 79 | 0d677111 |
| r3-d128L4-lr3e-3-bs32 | 128 | 4 | 4 | 32 | 5518 | 110 | 3e-3 | 3e-4 | 7,242,624 | 9.999e14 | 5.4358 | 229.5 | 112 | aacbaa58 |
| r3-d128L4-lr3e-3-bs64 | 128 | 4 | 4 | 64 | 2759 | 55 | 3e-3 | 3e-4 | 7,242,624 | 9.999e14 | 5.3366 | 207.8 | 78 | 5306f482 |
| r3-d256L4-lr3e-3-bs64 | 256 | 8 | 4 | 64 | 1246 | 25 | 3e-3 | 3e-4 | 16,058,112 | 9.995e14 | 5.7505 | 314.3 | 41 | 2ff82f33 |
| r3-d256L4-lr5e-3-bs64 | 256 | 8 | 4 | 64 | 1246 | 25 | 5e-3 | 5e-4 | 16,058,112 | 9.995e14 | 5.7409 | 311.3 | 41 | baf901d1 |
| r3-d256L8-lr3e-3-bs32 | 256 | 8 | 8 | 32 | 2061 | 41 | 3e-3 | 3e-4 | 19,217,152 | 9.999e14 | 5.8506 | 347.4 | 69 | ed032bd1 |

For reference, the earlier best result from before this work, `GPT-tuned-4000` (d64 L2, 4,000 steps, 3.3e14
FLOPs, about a third of the budget), reached val PPL 415.5 (`reports/github/results.csv`).

### 4.4 Scaling test at 1e16 (10 times the budget; not a Q3.4 config, used to choose the Q3.5 model)

| Run | Shape | batch | steps | warmup | max_lr | params | val PPL at 1e15 | **val loss / PPL at 1e16** | val-loss drop | train s | W&B id |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| b-d128L4-lr2e-3-bs64-1e16 | d128 L4 | 64 | 27591 | 552 | 2e-3 | 7,242,624 | 202.7 | 4.5479 / 94.4 | −0.764 | 767 | 1fe0c45f |
| b-d256L4-lr3e-3-bs32-1e16 | d256 L4 | 32 | 24932 | 499 | 3e-3 | 16,058,112 | 301.4 | 4.5305 / 92.8 | −1.178 | 536 | f0dcb61e |
| **b-d256L8-lr3e-3-bs32-1e16** | d256 L8 | 32 | 20611 | 412 | 3e-3 | 19,217,152 | 347.4 | **4.4966 / 89.7** | **−1.354** | 716 | fbef717a |

Training loss at the end of each quarter (mean of the preceding 500 steps):
- d128 L4: 5.079 → 4.929 → 4.844 → 4.801
- d256 L4: 5.255 → 4.935 → 4.791 → 4.729
- d256 L8: 5.358 → 4.942 → 4.754 → 4.700

The larger and deeper models were still improving fastest at the end.

### 4.5 Findings

1. **Use the whole budget.** The same d64 L2 model goes from PPL 415.5 (4,000 steps) to 292.2 (12,119 steps).
2. **Depth is nearly free and helps.** d64 L2 → L6 cut PPL from 292.2 to 261.2 for about 7% of the FLOPs. Width
   is costly because the embedding table dominates the parameter count, and d128 L4 balanced it best in Round 1
   (252.9).
3. **Higher peak LR helps at this scale.** d128 L4: 1e-3 → 2e-3 cut PPL from 252.9 to 232.8 (batch 32).
   d256 L4: 1e-3 → 3e-3 cut it from 346.2 to 301.4. Going further (3e-3 for d128, 5e-3 for d256) helped little
   or not at all.
4. **Batch size: 16 is consistently worse; 64 is best for d128.** At a fixed FLOP budget, halving the batch
   doubles the steps but costs 30–50 PPL every time (for example, d128 L4: 282.4 at batch 16 vs 232.8 at
   batch 32). Batch 64 gave the best 1e15 result, d128 L4 at **202.7**. For d256 L4, batch 64 left only
   1,246 steps and did not help (314.3 vs 301.4).
5. **At 1e15, the larger models are undertrained.** The d256 models see only about 10M tokens in 1,250–2,500
   steps, so they rank behind d128 at this budget.
6. **The ranking flips at 1e16.** At 10 times the compute, d256 L8 (the worst of the three finalists at 1e15) is
   the best (89.7), ahead of d256 L4 (92.8) and d128 L4 (94.4). Its validation loss fell the most (−1.354 vs
   −0.764 for d128). d128 L4 has only about 0.8M parameters in its transformer layers and is reaching its
   capacity limit.

### 4.6 Choice of final configuration

- **Best at exactly 1e15:** `r3-d128L4-lr2e-3-bs64`, PPL 202.7.
- **Reported final configuration: `r3-d256L8-lr3e-3-bs32` (d256, 8 heads, 8 layers).** Q3.5 must reuse the
  Q3.4 model configuration at up to 100 times the compute and reach PPL < 50. The 1e16 test shows this model
  scales best, and its 77 MB `model.pt` fits the 100 MB limit.
- **Rough outlook for Q3.5:** PPL 50 means val loss ≈ 3.91, another 0.59 below its 1e16 value of 4.50. If the
  1e16 → 1e17 drop is about half of the 1e15 → 1e16 drop (≈ 0.68), d256 L8 would reach about 3.82 (≈ PPL 45),
  while d256 L4 would land near 50. This is an extrapolation from two points per model, not a measurement.
  **Update:** with the 1e15 training settings, the measured 1e17 result was PPL 70.3, so this projection was too
  optimistic. After retuning only the training hyperparameters (batch 128, LR floor 1%, dropout 0), the same
  model reached **PPL 38.2** at 1e17 (§5).
- The report should state this trade-off openly: the selection criterion is 1e15 validation PPL, plus
  how well the model scales to the Q3.5 budget.

### 4.7 Suggested five configurations for the report

The assignment allows at most five. This set shows the main effects and ends with the chosen config:

| # | Run | What changed (vs previous row / baseline) | Val PPL |
|---|---|---|---:|
| 1 | r1-d64-L2 | Previous best shape (d64 L2), now using the full 1e15 budget (12,119 steps), max_lr 1e-3 | 292.2 |
| 2 | r1-d128-L4 | Wider and deeper (d128, 4 layers) at the same budget | 252.9 |
| 3 | r3-d128L4-lr2e-3-bs64 | Same shape; max_lr 2e-3, batch 64, warmup 2%, min_lr = max_lr/10 | **202.7** (best at 1e15) |
| 4 | r2-d256L4-lr3e-3-bs32 | d256, 4 layers; max_lr 3e-3, batch 32 | 301.4 |
| 5 | r3-d256L8-lr3e-3-bs32 | d256, 8 layers; max_lr 3e-3, batch 32 (**chosen for Q3.5**) | 347.4 |

Plus the 1e16 scaling test (§4.4) as evidence for choosing #5.

### 4.8 Draft answers

**A. Procedure (draft paragraph).** Every configuration was trained with exactly the 1e15 FLOP budget,
computed with the provided `flops_per_token` formula: `num_training_steps` was set to the largest value that
fits the budget for each model and batch size. All runs used sequence length 128, seed 42, and the same
validation set (4.96M scored tokens). I first varied model shape (`n_embd` 64–256, `n_layer` 2–8) at a fixed
learning rate, then tuned peak learning rate (1e-3 to 5e-3) and batch size (16, 32, 64) on the most promising
shapes, using a 2% linear warmup and cosine decay to max_lr/10. Because Q3.5 reuses the chosen model at 100
times the compute, I also retrained the three best candidates at 1e16 FLOPs with unchanged hyperparameters, to
check which shape gains most from extra compute. In total 19 runs were done at 1e15; five representative ones
are reported.

**B. Results (draft paragraph).** Using the full budget mattered most at first: the previous best model went
from 415 to 292 PPL just by training for all of its allowed steps. Under this FLOP accounting the 50,257-token
embedding dominates the cost, so extra layers are cheap and helped (d64: 292 → 261 from 2 to 6 layers), while
width is expensive. A higher learning rate (2e-3 to 3e-3) and a larger batch (64) improved results further, and
batch 16 was consistently worse despite twice as many steps. The best configuration at exactly 1e15 was
d128 / 4 layers / batch 64 / lr 2e-3, at 202.7 PPL. Larger models (d256) were undertrained at 1e15 (301–347
PPL), but at 1e16 the ranking flipped: d256 / 8 layers reached 89.7 PPL vs 92.8 (d256 L4) and 94.4 (d128 L4),
improving the most. I therefore chose d256 / 8 layers as the final configuration, since it scales best toward
the Q3.5 budget and its checkpoint (77 MB) fits the size limit.

**C. Final YAML (`configs/q34/r3-d256L8-lr3e-3-bs32.yaml`):**

```yaml
output_dir: outputs/q34/r3-d256L8-lr3e-3-bs32
tokenizer_encoding: gpt2
model_config:
  n_embd: 256
  n_head: 8
  n_positions: 128
  n_layer: 8
device: auto
batch_size: 32
seq_len: 128
num_warmup_steps: 41
num_training_steps: 2061
grad_accumulation_steps: 1
min_lr: 0.0003
max_lr: 0.003
```

(If the report should instead name the strict 1e15 winner, use `configs/q34/r3-d128L4-lr2e-3-bs64.yaml`:
`n_embd 128, n_head 4, n_layer 4, n_positions 128, batch_size 64, seq_len 128, num_warmup_steps 55,
num_training_steps 2759, min_lr 2e-4, max_lr 2e-3`, PPL 202.7.)

---

## 5. Q3.5: final model at 1e17 FLOPs

### 5.1 Question (from the PDF)

> Using the model configuration reported above, train your final model. For training your final model, you may
> train 100x more FLOPs (i.e. up to 1e+17 FLOPS), but do not change your model hyperparameters. Your final model
> should be able to achieve a PPL under 50 on the validation set. Please include your final model checkpoint
> `model.pt` in your submission … Submissions with PPL under 50 will get full points, and submissions with PPL
> under 75 will get half points. Please ensure that your model checkpoint does not exceed [100 MB].
> Deliverable: report your final validation loss and PPL, and upload the model checkpoint.

### 5.2 Final result

| Item | Value |
|---|---|
| **Config** | `configs/q35/q35-d256L8-lr6e-3-bs128-1e17.yaml` (copied below) |
| **Model hyperparameters** | `n_embd 256, n_head 8, n_layer 8, n_positions 128`, **identical to the Q3.4 final config (§4.8 C)** |
| Training hyperparameters | batch 128, seq_len 128, max_lr 6e-3 → min_lr 6e-5 (cosine), warmup 1,031 (2%), 51,528 steps, grad_accumulation 1, `p_dropout 0.0` |
| Training FLOPs | 9.99985e16 (≤ 1e17) |
| **Validation loss / PPL** | **3.6426 / 38.19** (`eval.json`). An independent recomputation in fp32 from `model.pt` gave 3.6421 / 38.17. |
| `model.pt` | `outputs/q35/q35-d256L8-lr6e-3-bs128-1e17/model.pt`, **76.9 MB** (< 100 MB), 19,217,152 parameters; loads with `torch.load` (default `weights_only=True`) into `DecoderLM(50257, **model_config)` |
| Run | 2026-10-08 11:21 → 12:19, 3,439 s training, RTX 5090, W&B id `c5c2d51b` |

```yaml
output_dir: outputs/q35/q35-d256L8-lr6e-3-bs128-1e17
tokenizer_encoding: gpt2
model_config:
  n_embd: 256
  n_head: 8
  n_positions: 128
  n_layer: 8
  p_dropout: 0.0
device: auto
batch_size: 128
seq_len: 128
num_warmup_steps: 1031
num_training_steps: 51528
grad_accumulation_steps: 1
min_lr: 6e-05
max_lr: 0.006
```

Training curve (mean train loss over the preceding 2,000 steps; dropout is off, so train and val loss are
directly comparable):

| Step | 1k | 2.6k | 5.2k | 10k | 15k | 21k | 26k | 31k | 36k | 41k | 46k | 51.5k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LR | 6.0e-3 | 6.0e-3 | 5.9e-3 | 5.5e-3 | 4.9e-3 | 4.1e-3 | 3.1e-3 | 2.2e-3 | 1.3e-3 | 6.5e-4 | 2.1e-4 | 6.0e-5 |
| Train loss | 6.266 | 4.916 | 4.315 | 4.125 | 4.046 | 3.995 | 3.943 | 3.898 | 3.855 | 3.811 | 3.774 | 3.757 |

Unlike the first attempt (§5.3), the loss keeps falling steadily through the whole run.

### 5.3 How we got there: earlier attempts and tuning

**First attempt: the 1e15-tuned training settings scaled up 100×.**

| Run | Model | batch | max → min LR | dropout | steps | val loss | **val PPL** | W&B |
|---|---|---:|---|---:|---:|---:|---:|---|
| q35-d256L8-lr3e-3-bs32-1e17 | d256 L8 | 32 | 3e-3 → 3e-4 | 0.1 | 206,115 | 4.2522 | 70.3 | a1d94b34 |
| q35-d128L4-lr2e-3-bs64-1e17 (strict 1e15 winner) | d128 L4 | 64 | 2e-3 → 2e-4 | 0.1 | 275,913 | 4.4661 | 87.0 | d9277e72 |

- With batch 32 (4,096 tokens per step), d256 L8's train loss stalled: 4.77 at 21k steps and 4.43 at 206k.
  d128 L4 plateaued by about 55k steps. This shows gradient noise from the tiny batch, plus a high LR floor,
  limiting progress.
- The §4.6 projection of about 45 for d256 L8 was therefore wrong for these settings.
- The ranking still matched the 1e16 scaling test: d256 L8 beat the strict 1e15 winner (70.3 vs 87.0).

**Training-hyperparameter tuning at 1e16** (model fixed at d256 L8; min_lr = 1% of max_lr; warmup 2%):

| Run | batch | max_lr | dropout | steps | val loss | **val PPL** | train s | W&B |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| b-d256L8-lr3e-3-bs32-1e16 (min_lr 10%, reference) | 32 | 3e-3 | 0.1 | 20,611 | 4.4966 | 89.7 | 716 | fbef717a |
| t-d256L8-lr3e-3-bs128-1e16 | 128 | 3e-3 | 0.1 | 5,152 | 4.1451 | 63.1 | 344 | 23ad954d |
| t-d256L8-lr6e-3-bs128-1e16 | 128 | 6e-3 | 0.1 | 5,152 | 4.1325 | 62.3 | 345 | 2dc3c19e |
| t-d256L8-lr3e-3-bs256-1e16 | 256 | 3e-3 | 0.1 | 2,576 | 4.1754 | 65.1 | 876 | eaac91ae |
| t-d256L8-lr6e-3-bs256-1e16 | 256 | 6e-3 | 0.1 | 2,576 | 4.2006 | 66.7 | 867 | 5d0c20df |
| **t-d256L8-lr6e-3-bs128-drop0-1e16** | 128 | 6e-3 | **0.0** | 5,152 | **4.0929** | **59.9** | ~345 | 883e5a75 |

Findings:
1. **Batch 128 with a low LR floor was the biggest gain:** −0.36 val loss at the same compute (89.7 → 62.3).
2. **The peak LR barely matters at batch 128** (3e-3 vs 6e-3: 63.1 vs 62.3).
3. **Batch 256 is worse at 1e16** (too few steps) and **about 2.5× slower** on this GPU, likely because GPU
   memory spills over: the batch-256 logits tensor alone is several GB.
4. **Dropout 0 helps** (−0.04 val loss, 62.3 → 59.9). With under 2 passes over the data the model underfits,
   so dropout only slows learning.

The final 1e17 run (§5.2) uses the winning setting: batch 128, max_lr 6e-3, min_lr 6e-5, dropout 0.

### 5.4 Draft answer

**Final validation loss 3.643, validation perplexity 38.2** (target < 50), with `model.pt` = 76.9 MB. The final
model uses exactly the Q3.4 model configuration (`n_embd 256, n_head 8, n_layer 8, n_positions 128`) trained with
9.9998e16 FLOPs. Only training hyperparameters were changed for the long run: batch size 128, peak LR 6e-3
decayed to 6e-5, 2% warmup, and dropout disabled. They were chosen with 1e16 test runs after a first 1e17 attempt
with the 1e15 training settings reached only PPL 70.3.

### 5.5 Points to double-check before submitting

- **`p_dropout` sits under `model_config`** in the YAML, but the assignment lists the model hyperparameters as
  `n_embd`, `n_head`, `n_positions`, `n_layer`. Dropout is a training-time regularizer and has no effect on
  evaluation or on `model.pt`'s shape. If in doubt, mention it in the report or ask the TA. Without it, the
  dropout-0.1 setting at 1e17 would likely still be under 50 (it scored 62.3 vs 59.9 at 1e16), but that was not
  run.
- **Q3.4 consistency:** the final model is d256 L8, so the Q3.4 answer must report d256 L8
  (`configs/q34/r3-d256L8-lr3e-3-bs32.yaml`) as its final configuration. See §4.6 and the TA question about
  choosing the Q3.4 config with Q3.5 in mind.
- **The test set is hidden.** 38.2 leaves a wide margin below 50 even if test perplexity is somewhat higher than
  validation perplexity.

---

## 6. Caveats and incidents

1. **Single seed.** Every number is one run with seed 42; there are no error bars. Differences of a few PPL
   between configs (for example, 202.7 vs 207.8) are within plausible seed noise.
2. **The selection uses the validation set** that is also the reported metric. There is no separate test
   result here; the Q3.5 grader uses a hidden test set.
3. **Hardware instability (resolved).** On 2026-10-07 the machine showed random Python crashes at startup
   (segfaults, DLL init failures, impossible `TypeError`s) and one BSOD (bugcheck 0x3B) during Round 3A. The
   cause was unstable memory with XMP on (DDR5-5600). With XMP off (DDR5-4800) all checks pass.
   - Every crash happened at process startup or between runs; no run that finished was affected. Evidence:
     reruns reproduce validation losses exactly, and every kept checkpoint passes an integrity check.
   - One run's checkpoint files were zero-filled by the BSOD. It was deleted from disk and from W&B and rerun:
     `r3-d256L4-lr5e-3-bs64`, now W&B id `baf901d1`, with the same result, 311.34.
   - The initial GPT-tiny W&B run (offline, then synced) was deleted and replaced by the online run `2212d930`,
     which gave an identical result.
4. **The W&B project also contains five older runs** from 2026-10-01/02, made on Apple MPS in fp32 before this
   work (`GPT-tiny`, `GPT-tiny-lr1e-3`, `GPT-tiny-depth4`, `GPT-tiny-width64`, `GPT-tuned-4000`). They are
   not part of these experiments.
5. **Not covered here:** Q3.1 (coding; `tests/test_train.py` passes) and Q3.2 (written: cosine schedule
   formula and motivation).
