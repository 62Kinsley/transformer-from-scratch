"""Run a reproducible training experiment with resumable local checkpoints."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np
from omegaconf import OmegaConf
import tiktoken
import torch
import wandb

from lm.model import DecoderLM
from lm.train import cosine_lr_schedule, evaluate, sequential_batch_sampler, train
from lm.utils import count_params, determine_device, enable_tf32


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_text(path: Path, contents: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as handle:
        handle.write(contents)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_json(path: Path, contents: dict) -> None:
    atomic_text(path, json.dumps(contents, indent=2, allow_nan=False) + "\n")


def atomic_torch_save(path: Path, contents: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    torch.save(contents, temporary)
    os.replace(temporary, path)


def summarize(output_dir: Path, metadata: dict, results: dict) -> None:
    print(json.dumps({
        "output_dir": str(output_dir),
        "model": str(output_dir / "model.pt"),
        "history": str(output_dir / "history.jsonl"),
        "evaluation": str(output_dir / "eval.json"),
        "wandb_url": metadata.get("wandb_url"),
        "val-loss": results["val-loss"],
        "val-perplexity": results["val-perplexity"],
        "optimizer_steps_completed": metadata["optimizer_steps_completed"],
        "elapsed_seconds": metadata["elapsed_seconds"],
    }, allow_nan=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    parser.add_argument("--checkpoint-every", type=int, default=250)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.checkpoint_every <= 0:
        parser.error("checkpoint-every must be positive")
    if args.eval_batch_size <= 0 or 32 % args.eval_batch_size:
        parser.error("eval-batch-size must be a positive divisor of 32")

    config = OmegaConf.load(args.config)
    config_dict = OmegaConf.to_container(config, resolve=True)
    total_steps = int(config.num_training_steps)
    if total_steps < 0 or int(config.seq_len) < 2:
        parser.error("num_training_steps must be nonnegative and seq_len at least 2")
    if int(config.batch_size) <= 0 or int(config.grad_accumulation_steps) <= 0:
        parser.error("batch_size and grad_accumulation_steps must be positive")
    if int(config.seq_len) > int(config.model_config.n_positions):
        parser.error("seq_len exceeds model_config.n_positions")
    output_dir = Path(config.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir = output_dir.resolve()
    has_artifacts = output_dir.exists() and any(output_dir.iterdir())
    if has_artifacts and not args.resume:
        parser.error(f"{output_dir} already contains artifacts; use --resume")
    if args.resume and not has_artifacts:
        parser.error("--resume requires an existing experiment directory")

    metadata_path = output_dir / "metadata.json"
    config_path = output_dir / "config.yaml"
    checkpoint_path = output_dir / "resume.pt"
    history_path = output_dir / "history.jsonl"
    eval_path = output_dir / "eval.json"
    old_metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    if args.resume:
        if not config_path.exists() or OmegaConf.to_container(
            OmegaConf.load(config_path), resolve=True
        ) != config_dict:
            parser.error("resume configuration differs from the saved configuration")
        if old_metadata.get("seed", args.seed) != args.seed:
            parser.error("resume seed differs from the saved seed")
        if (
            eval_path.exists()
            and old_metadata.get("status") == "completed"
            and old_metadata.get("optimizer_steps_completed") == total_steps
            and (output_dir / "model.pt").exists()
        ):
            summarize(output_dir, old_metadata, json.loads(eval_path.read_text()))
            return
        if not checkpoint_path.exists():
            parser.error("resume.pt is missing; no valid checkpoint is available")

    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_text(config_path, OmegaConf.to_yaml(config, resolve=True))
    started_at = time.monotonic()
    elapsed_before = float(old_metadata.get("elapsed_seconds", 0.0))
    completed_steps = 0
    executed_steps = int(old_metadata.get("executed_optimizer_steps", 0))
    checkpoint_steps = 0
    flops_per_step = 0
    run = None
    run_finished = False
    metadata = dict(old_metadata)
    metadata.update({
        "status": "initializing", "seed": args.seed,
        "total_planned_steps": total_steps, "torch_version": torch.__version__,
        "wandb_mode": args.wandb_mode,
        "source_sha256": {
            name: sha256(ROOT / name) for name in ("src/lm/model.py", "src/lm/train.py")
        },
        "resume_loss_window_note": "The training loss rolling window restarts after resume.",
    })

    def elapsed() -> float:
        return elapsed_before + time.monotonic() - started_at

    def save_metadata(status: str) -> None:
        metadata.update({
            "status": status, "elapsed_seconds": elapsed(),
            "optimizer_steps_completed": completed_steps,
            "checkpoint_steps_completed": checkpoint_steps,
            "completed_training_flops": completed_steps * flops_per_step,
            "executed_optimizer_steps": executed_steps,
            "executed_training_flops": executed_steps * flops_per_step,
        })
        atomic_json(metadata_path, metadata)

    try:
        requested_device = args.device
        if requested_device == "auto":
            requested_device = str(config.get("device", "auto"))
        device = determine_device() if requested_device == "auto" else requested_device
        device_type = torch.device(device).type
        if device_type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS is unavailable; refusing to change devices silently")
        if device_type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; refusing to change devices silently")
        if args.resume and old_metadata.get("device", device) != device:
            raise ValueError("resume device differs from the saved device")
        metadata["device"] = device
        cache_dir = ROOT / "data" / "cache"
        manifest_path = cache_dir / "manifest.json"
        manifest_hash = sha256(manifest_path) if manifest_path.exists() else None
        metadata["data_cache_manifest_sha256"] = manifest_hash
        if args.resume:
            for key in ("source_sha256", "data_cache_manifest_sha256"):
                if key in old_metadata and old_metadata[key] != metadata[key]:
                    raise ValueError(f"resume provenance differs: {key}")
        save_metadata("initializing")

        train_array = np.load(cache_dir / "train-int32.npy", mmap_mode="c")
        val_array = np.load(cache_dir / "val-int32.npy", mmap_mode="c")
        if train_array.ndim != 1 or val_array.ndim != 1:
            raise ValueError("token caches must be one-dimensional arrays")
        train_tokens, val_tokens = torch.from_numpy(train_array), torch.from_numpy(val_array)
        seq_len = int(config.seq_len)
        canonical_tokens = (val_tokens.numel() // (32 * seq_len)) * 32 * seq_len
        if train_tokens.numel() < seq_len or canonical_tokens == 0:
            raise ValueError("token caches do not contain enough tokens")
        metadata.update({
            "train_tokens": train_tokens.numel(), "validation_available_tokens": val_tokens.numel(),
            "validation_tokens": canonical_tokens,
            "validation_sequences": canonical_tokens // seq_len,
            "validation_targets": (canonical_tokens // seq_len) * (seq_len - 1),
            "eval_batch_size": args.eval_batch_size,
        })

        enable_tf32()
        torch.manual_seed(args.seed)
        sampler_generator = torch.Generator(device="cpu").manual_seed(args.seed + 1)
        tokenizer = tiktoken.get_encoding(config.tokenizer_encoding)
        model = DecoderLM(tokenizer.n_vocab, **config.model_config)
        flops_per_step = (
            model.flops_per_token * int(config.batch_size) * seq_len
            * int(config.grad_accumulation_steps)
        )
        planned_flops = total_steps * flops_per_step
        if planned_flops > 1e15:
            raise ValueError(f"planned training FLOPs {planned_flops:.3e} exceed 1e15")
        metadata.update({
            "parameters": count_params(model), "flops_per_step": flops_per_step,
            "planned_training_flops": planned_flops,
            "training_dtype": "bfloat16 autocast" if device_type == "cuda" and torch.cuda.is_bf16_supported() else "float32",
        })

        checkpoint = None
        if args.resume:
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            if checkpoint["config"] != config_dict or checkpoint["seed"] != args.seed:
                raise ValueError("checkpoint configuration or seed differs")
            completed_steps = checkpoint_steps = int(checkpoint["completed_steps"])
            if not 0 <= completed_steps <= total_steps:
                raise ValueError("checkpoint step count is outside the configured training schedule")
            executed_steps = max(executed_steps, int(checkpoint.get("executed_steps", completed_steps)))
            elapsed_before = max(elapsed_before, float(checkpoint.get("elapsed_seconds", 0.0)))
            model.load_state_dict(checkpoint["model_state"])
            if history_path.exists():
                kept, tail = [], []
                lines = history_path.read_text().splitlines(keepends=True)
                for index, line in enumerate(lines):
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        if index != len(lines) - 1:
                            raise ValueError("history.jsonl contains a malformed interior line")
                        tail.append(line)
                        continue
                    executed_steps = max(executed_steps, int(row.get("executed_optimizer_steps", 0)))
                    elapsed_before = max(elapsed_before, float(row.get("elapsed_seconds", 0.0)))
                    (kept if row["optimizer_steps_completed"] <= completed_steps else tail).append(line)
                if tail:
                    atomic_text(output_dir / f"history-uncheckpointed-{time.time_ns()}.jsonl", "".join(tail))
                    atomic_text(history_path, "".join(kept))
        if (executed_steps + total_steps - completed_steps) * flops_per_step > 1e15:
            raise ValueError("resuming would exceed the 1e15 FLOP budget including repeated updates")

        # Budget checks above precede allocation of the model on the accelerator.
        model = model.to(device=device, dtype=torch.float32)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=0.0, betas=(0.9, 0.95), fused=device_type == "cuda"
        )
        if checkpoint is not None:
            optimizer.load_state_dict(checkpoint["optimizer_state"])
        schedule = cosine_lr_schedule(
            config.num_warmup_steps, total_steps, config.min_lr, config.max_lr
        )
        autocast = (
            torch.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32)
            if device_type == "cuda" else nullcontext()
        )
        offsets = torch.arange(seq_len)

        def batches():
            while True:
                starts = torch.randint(
                    train_tokens.numel() - seq_len + 1, (int(config.batch_size),),
                    generator=sampler_generator,
                )
                yield train_tokens[starts[:, None] + offsets].to(device=device, dtype=torch.long)

        def save_checkpoint() -> dict:
            nonlocal checkpoint_steps
            state = {
                "config": config_dict, "seed": args.seed, "device": device,
                "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                "completed_steps": completed_steps, "executed_steps": executed_steps,
                "elapsed_seconds": elapsed(), "cpu_rng_state": torch.get_rng_state(),
                "sampler_rng_state": sampler_generator.get_state(),
            }
            if device_type == "mps":
                state["mps_rng_state"] = torch.mps.get_rng_state()
            elif device_type == "cuda":
                state["cuda_rng_states"] = torch.cuda.get_rng_state_all()
            atomic_torch_save(checkpoint_path, state)
            checkpoint_steps = completed_steps
            save_metadata("training")
            return state

        # Save before W&B initialization so authentication failures are resumable.
        initial_state = checkpoint if checkpoint is not None else save_checkpoint()
        run_id = old_metadata.get("wandb_run_id") or uuid.uuid4().hex[:8]
        metadata["wandb_run_id"] = run_id
        save_metadata("initializing")
        run = wandb.init(
            project="llms-hw2", name=output_dir.name, config=config_dict,
            dir=str(output_dir), mode=args.wandb_mode, id=run_id,
            resume="allow" if args.wandb_mode == "online" else None,
        )
        if args.wandb_mode == "online" and run.settings.mode != "online":
            raise RuntimeError("online W&B logging was requested but is not active")
        metadata["wandb_url"] = run.url if args.wandb_mode == "online" else None
        torch.set_rng_state(initial_state["cpu_rng_state"])
        sampler_generator.set_state(initial_state["sampler_rng_state"])
        if device_type == "mps":
            torch.mps.set_rng_state(initial_state["mps_rng_state"])
        elif device_type == "cuda":
            torch.cuda.set_rng_state_all(initial_state["cuda_rng_states"])

        offset = completed_steps
        original_log = wandb.log

        def log_training(data, step=None, **kwargs):
            nonlocal completed_steps, executed_steps
            loss = float(data["train-loss"])
            lr = float(data["learning-rate"])
            if not math.isfinite(loss) or not math.isfinite(lr):
                raise FloatingPointError("training logged a non-finite loss or learning rate")
            global_step = offset + int(step)
            completed_steps = global_step + 1
            executed_steps += 1
            row = {
                "optimizer_steps_completed": completed_steps, "step": global_step,
                "train-loss": loss, "learning-rate": lr, "elapsed_seconds": elapsed(),
                "total_planned_steps": total_steps, "executed_optimizer_steps": executed_steps,
            }
            with history_path.open("a") as handle:
                handle.write(json.dumps(row, allow_nan=False) + "\n")
            if completed_steps == 1 or completed_steps % 100 == 0:
                print(
                    f"{output_dir.name}: step {completed_steps}/{total_steps}, "
                    f"loss={loss:.5f}, lr={lr:.7f}, elapsed={elapsed():.1f}s",
                    flush=True,
                )
            if completed_steps % args.checkpoint_every == 0 or completed_steps == total_steps:
                save_checkpoint()
            original_log(data, step=global_step, **kwargs)

        save_metadata("training")
        training_started = time.monotonic()
        wandb.log = log_training
        try:
            train(
                model, batches(), optimizer, lambda step: schedule(offset + step), autocast,
                total_steps - offset, int(config.grad_accumulation_steps),
            )
        finally:
            wandb.log = original_log
        metadata["training_seconds"] = float(old_metadata.get("training_seconds", 0.0)) + time.monotonic() - training_started
        save_checkpoint()
        atomic_torch_save(output_dir / "model.pt", model.state_dict())
        save_metadata("evaluating")
        model.eval()
        validation_sampler = sequential_batch_sampler(
            val_tokens[:canonical_tokens], device, args.eval_batch_size, seq_len
        )
        validation_batch_count = canonical_tokens // (args.eval_batch_size * seq_len)

        def validation_batches():
            for index, batch in enumerate(validation_sampler):
                if index % 200 == 0:
                    print(f"{output_dir.name}: validation batch {index}/{validation_batch_count}", flush=True)
                yield batch

        evaluation_started = time.monotonic()
        results = evaluate(model, validation_batches(), autocast)
        metadata["evaluation_seconds"] = time.monotonic() - evaluation_started
        if not all(math.isfinite(float(value)) for value in results.values()):
            raise FloatingPointError("evaluation produced non-finite loss or perplexity")
        results.update({
            "validation_tokens": canonical_tokens,
            "validation_sequences": metadata["validation_sequences"],
            "validation_targets": metadata["validation_targets"],
            "eval_batch_size": args.eval_batch_size,
        })
        atomic_json(eval_path, results)
        run.finish()
        run_finished = True
        metadata.pop("error", None)
        save_metadata("completed")
        summarize(output_dir, metadata, results)
    except BaseException as error:
        metadata["error"] = f"{type(error).__name__}: {error}"
        save_metadata("failed")
        raise
    finally:
        if run is not None and not run_finished:
            try:
                run.finish(exit_code=1)
            except Exception as error:
                print(f"W&B finish failed: {error}", file=sys.stderr)


if __name__ == "__main__":
    main()
