"""Finish the width and optional longer-training trials, then select measured best."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import subprocess
import sys

from omegaconf import OmegaConf
from summarize_training_experiments import differences, load_runs, result_row

ROOT = Path(__file__).resolve().parents[1]
FIRST_THREE = ["GPT-tiny", "GPT-tiny-lr1e-3", "GPT-tiny-depth4"]
WIDTH, LONGER = "GPT-tiny-width64", "GPT-tuned-4000"
REPORT_DIR = ROOT / "reports" / "training"


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def write_json(path: Path, data: dict) -> None:
    write_text(path, json.dumps(data, indent=2, allow_nan=False) + "\n")


def completed(required: list[str]) -> dict:
    runs = {run["name"]: run for run in load_runs(ROOT / "outputs")}
    missing = set(required) - runs.keys()
    if missing:
        raise RuntimeError(f"Required runs are not completed: {sorted(missing)}")
    if set(runs) - set(FIRST_THREE + [WIDTH, LONGER]):
        raise RuntimeError("Unexpected completed runs found; review the experiment set")
    if any(not run["budget_ok"] for run in runs.values()):
        raise RuntimeError("A completed run exceeds the per-run 1e15 training-FLOP cap")
    # load_runs also checks finite metrics, exact step histories, and shared
    # validation sequence coverage, tokenizer, and dataset provenance.
    return runs


def launch(config_path: Path, expected_name: str) -> None:
    config = OmegaConf.load(config_path)
    output = Path(config.output_dir)
    output = output.resolve() if output.is_absolute() else (ROOT / output).resolve()
    if output != ROOT / "outputs" / expected_name:
        raise ValueError(f"Unexpected output directory in {config_path}")
    command = [sys.executable, str(ROOT / "scripts" / "run_training_experiment.py"),
               "--config", str(config_path), "--device", "mps", "--eval-batch-size", "32"]
    if output.exists() and any(output.iterdir()):
        command.append("--resume")
    print(f"Running {expected_name}; resume={'--resume' in command}", flush=True)
    subprocess.run(command, cwd=ROOT, check=True)
    print(f"Finished {expected_name}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Require the baseline, LR, and depth trials to be completed; "
        "run width64 and, if its best candidate's recent loss still decreases, "
        "a fresh 4000-update trial on MPS with online W&B. Save the measured best. "
        "Existing identical experiments are resumed; conflicting configurations are refused."
    )
    parser.parse_args()
    print("Checking the first three completed experiments...", flush=True)
    completed(FIRST_THREE)
    launch(ROOT / "configs" / f"{WIDTH}.yaml", WIDTH)
    runs = completed(FIRST_THREE + [WIDTH])
    first_four = [runs[name] for name in FIRST_THREE + [WIDTH]]
    winner = min(first_four, key=lambda run: run["evaluation"]["val-perplexity"])
    history = winner["history"]
    if len(history) < 400:
        raise ValueError("The length-trial decision requires at least 400 logged updates")
    previous = statistics.fmean(row["train-loss"] for row in history[-400:-200])
    final = statistics.fmean(row["train-loss"] for row in history[-200:])
    decreasing = final < previous
    decision = {
        "selected_from_first_four": winner["name"],
        "selection_rule": "Lowest validation perplexity among the first four completed runs.",
        "selected_validation_perplexity": winner["evaluation"]["val-perplexity"],
        "previous_200_update_mean": previous, "final_200_update_mean": final,
        "later_minus_earlier": final - previous, "run_fifth": decreasing,
        "reason": "The final 200-update mean decreases." if decreasing else "The final 200-update mean does not decrease; the optional fifth run is skipped.",
        "limitations": "Means use logged rolling training losses; this is descriptive, not a significance test. A fresh 4000-update run changes the cosine horizon and leaves the 10-step warmup fixed.",
    }
    write_json(REPORT_DIR / "fifth-trial-decision.json", decision)
    print(json.dumps(decision), flush=True)
    if decreasing:
        longer = OmegaConf.create(winner["config"])
        longer.output_dir = f"outputs/{LONGER}"
        longer.num_training_steps = 4000
        path = ROOT / "configs" / f"{LONGER}.yaml"
        if path.exists():
            if OmegaConf.to_container(OmegaConf.load(path), resolve=True) != OmegaConf.to_container(longer, resolve=True):
                raise ValueError(f"Refusing to overwrite conflicting configuration: {path}")
        else:
            write_text(path, OmegaConf.to_yaml(longer, resolve=True))
        launch(path, LONGER)
        runs = completed(FIRST_THREE + [WIDTH, LONGER])
    elif LONGER in runs or (ROOT / "outputs" / LONGER).exists():
        raise RuntimeError("A fifth-run directory already exists despite the skip decision; review it manually")

    best = min(runs.values(), key=lambda run: run["evaluation"]["val-perplexity"])
    best_config_path = ROOT / "configs" / "GPT-best.yaml"
    write_text(best_config_path, (best["directory"] / "config.yaml").read_text())
    baseline = runs["GPT-tiny"]
    summary = {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection_rule": "Lowest full canonical validation perplexity among completed runs within the per-run 1e15 FLOP cap.",
        "best_run": best["name"], "best_metrics": best["evaluation"],
        "best_config_path": str(best_config_path), "best_config": best["config"],
        "best_artifact_paths": {name: str(best["directory"] / name) for name in
                                ("config.yaml", "model.pt", "resume.pt", "eval.json", "history.jsonl", "metadata.json")},
        "changes_from_baseline": differences(best, baseline),
        "best_durations_seconds": {name: best["metadata"].get(name) for name in
                                   ("training_seconds", "evaluation_seconds", "elapsed_seconds")},
        "total_executed_training_flops": sum(run["metadata"]["executed_training_flops"] for run in runs.values()),
        "total_elapsed_seconds": sum(run["metadata"]["elapsed_seconds"] for run in runs.values()),
        "fifth_trial_decision": decision,
        "candidates": [result_row(runs[name]) for name in FIRST_THREE + [WIDTH, LONGER] if name in runs],
        "limitations": "Exploratory single-seed validation tuning; the best observed candidate is not a global optimum or an independent test result.",
    }
    write_json(REPORT_DIR / "best-run.json", summary)
    print(f"Selected {best['name']}: validation PPL={best['evaluation']['val-perplexity']:.6f}; "
          f"config={best_config_path}; report={REPORT_DIR / 'best-run.json'}", flush=True)


if __name__ == "__main__":
    main()
