"""Benchmark one optimizer update per synthetic batch without saving artifacts."""

import argparse
import json
import math
import platform
import time

import torch

from lm.model import DecoderLM
from lm.train import compute_language_modeling_loss, random_batch_sampler


def synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-embd", type=int, default=32)
    parser.add_argument("--n-layer", type=int, default=2)
    args = parser.parse_args()

    if min(args.steps, args.batch_size, args.n_embd, args.n_layer) <= 0:
        parser.error("steps, batch-size, n-embd, and n-layer must be positive")
    n_head = 2 if args.n_embd == 32 else 4
    if args.n_embd % n_head:
        parser.error(f"n-embd must be divisible by {n_head} attention heads")

    device = torch.device(args.device)
    if device.type == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable in this process")
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this process")

    torch.manual_seed(0)
    n_vocab, seq_len = 50257, 128
    model = DecoderLM(
        n_vocab=n_vocab,
        n_embd=args.n_embd,
        n_head=n_head,
        n_positions=seq_len,
        n_layer=args.n_layer,
    ).to(device=device, dtype=torch.float32)
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=5e-4, betas=(0.9, 0.95)
    )
    corpus = torch.randint(n_vocab, (131072,), dtype=torch.long)
    sampler = random_batch_sampler(corpus, args.device, args.batch_size, seq_len)

    def run_step() -> dict[str, float]:
        synchronize(device)
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        input_ids = next(sampler)
        synchronize(device)
        after_sampling = time.perf_counter()

        logits = model(input_ids)
        loss = compute_language_modeling_loss(input_ids, logits)
        synchronize(device)
        after_forward = time.perf_counter()

        loss.backward()
        synchronize(device)
        after_backward = time.perf_counter()

        optimizer.step()
        synchronize(device)
        after_optimizer = time.perf_counter()

        return {
            "loss": loss.detach().item(),
            "sampling_and_zero_grad_seconds": after_sampling - start,
            "forward_and_loss_seconds": after_forward - after_sampling,
            "backward_seconds": after_backward - after_forward,
            "optimizer_seconds": after_optimizer - after_backward,
            "step_seconds": after_optimizer - start,
        }

    warmup = run_step()
    measurements = [run_step() for _ in range(args.steps)]
    mean_timings = {
        key: sum(step[key] for step in measurements) / args.steps
        for key in measurements[0]
        if key != "loss"
    }
    finite_loss = all(
        math.isfinite(step["loss"]) for step in [warmup, *measurements]
    )
    hardware = {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "torch_version": torch.__version__,
        "device": str(device),
        "cpu_threads": torch.get_num_threads(),
    }
    if device.type == "cuda":
        hardware["device_name"] = torch.cuda.get_device_name(device)

    output = {
        "hardware": hardware,
        "config": {
            "n_vocab": n_vocab,
            "seq_len": seq_len,
            "batch_size": args.batch_size,
            "n_embd": args.n_embd,
            "n_head": n_head,
            "n_layer": args.n_layer,
            "dtype": "float32",
            "p_dropout": model.p_dropout,
            "optimizer": "AdamW",
            "learning_rate": 5e-4,
            "betas": [0.9, 0.95],
            "grad_accumulation_steps": 1,
            "parameters": sum(p.numel() for p in model.parameters()),
            "warmup_steps": 1,
            "measured_steps": args.steps,
        },
        "finite_loss": finite_loss,
        "warmup": {
            key: value if math.isfinite(value) else None
            for key, value in warmup.items()
        },
        "measured_losses": [
            step["loss"] if math.isfinite(step["loss"]) else None
            for step in measurements
        ],
        "total_measured_seconds": sum(step["step_seconds"] for step in measurements),
        "mean_timings": mean_timings,
        "projected_2000_steps_seconds": mean_timings["step_seconds"] * 2000,
        "projected_2000_steps_hours": mean_timings["step_seconds"] * 2000 / 3600,
    }
    if device.type == "mps":
        output["mps_memory_bytes"] = {
            name: getattr(torch.mps, name)()
            for name in ("current_allocated_memory", "driver_allocated_memory")
            if hasattr(torch.mps, name)
        }
    print(json.dumps(output, indent=2, allow_nan=False))
    if not finite_loss:
        raise SystemExit("Benchmark encountered a non-finite loss")


if __name__ == "__main__":
    main()
