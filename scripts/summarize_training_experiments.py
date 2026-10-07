"""Summarize completed training runs without running models or contacting W&B.

Usage: .venv/bin/python scripts/summarize_training_experiments.py --root outputs
Only report artifacts under reports/training are written. Configuration files,
checkpoints, and experiment logs are read without modification.
"""

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import sys

from omegaconf import OmegaConf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BUDGET = 10**15
WINDOW = 200


def load_runs(root: Path) -> list[dict]:
    runs = []
    for metadata_path in sorted(root.rglob("metadata.json")):
        directory = metadata_path.parent
        if any(part in {"logs", "wandb"} for part in directory.relative_to(root).parts):
            continue
        metadata = json.loads(metadata_path.read_text())
        if metadata.get("status") != "completed":
            continue
        required = [directory / name for name in ("eval.json", "config.yaml", "history.jsonl")]
        if not all(path.is_file() for path in required):
            print(f"Skipping incomplete artifact set: {directory}", file=sys.stderr)
            continue
        evaluation = json.loads(required[0].read_text())
        config = OmegaConf.to_container(OmegaConf.load(required[1]), resolve=True)
        history = [json.loads(line) for line in required[2].read_text().splitlines() if line.strip()]
        steps = int(config["num_training_steps"])
        if not history or [row["optimizer_steps_completed"] for row in history] != list(range(1, steps + 1)):
            raise ValueError(f"{directory}: history must contain exactly one row per completed update")
        if int(metadata["optimizer_steps_completed"]) != steps:
            raise ValueError(f"{directory}: completed steps disagree with configuration")
        for value in [evaluation["val-loss"], evaluation["val-perplexity"]] + [
            value for row in history for value in (row["train-loss"], row["learning-rate"])
        ]:
            if not math.isfinite(float(value)):
                raise ValueError(f"{directory}: nonfinite metric")
        if not math.isclose(math.exp(evaluation["val-loss"]), evaluation["val-perplexity"], rel_tol=1e-8):
            raise ValueError(f"{directory}: perplexity does not match exp(validation loss)")
        planned = int(metadata["planned_training_flops"])
        completed = int(metadata["completed_training_flops"])
        executed = int(metadata["executed_training_flops"])
        if planned != steps * int(metadata["flops_per_step"]) or completed != planned:
            raise ValueError(f"{directory}: inconsistent training FLOP accounting")
        if executed < completed:
            raise ValueError(f"{directory}: executed FLOPs cannot be below completed FLOPs")
        for field in ("validation_tokens", "validation_sequences", "validation_targets", "eval_batch_size"):
            if evaluation[field] != metadata[field]:
                raise ValueError(f"{directory}: validation metadata mismatch for {field}")
        runs.append({
            "name": directory.name, "directory": directory, "metadata": metadata,
            "evaluation": evaluation, "config": config, "history": history,
            "baseline": directory.name == "GPT-tiny",
            "budget_ok": max(planned, completed, executed) <= BUDGET,
        })
    if not runs:
        raise ValueError(f"No completed experiments with all required artifacts under {root}")
    if len(runs) > 5:
        raise ValueError(f"Found {len(runs)} completed configurations; the report permits at most five")
    runs.sort(key=lambda run: (not run["baseline"], run["name"]))
    if len({run["name"] for run in runs}) != len(runs):
        raise ValueError("Experiment directory names must be unique")
    signatures = {
        (run["config"]["seq_len"], run["config"]["tokenizer_encoding"],
         run["metadata"]["validation_tokens"], run["metadata"]["validation_targets"],
         run["metadata"].get("data_cache_manifest_sha256"))
        for run in runs
    }
    if len(signatures) != 1:
        raise ValueError("Experiments have different validation coverage, tokenizers, or dataset provenance")
    return runs


def result_row(run: dict) -> dict:
    config, metadata, evaluation = run["config"], run["metadata"], run["evaluation"]
    model = config["model_config"]
    return {
        "run": run["name"], "baseline": run["baseline"], "seed": metadata["seed"],
        "device": metadata["device"], "dtype": metadata["training_dtype"],
        "n_embd": model["n_embd"], "n_head": model["n_head"], "n_layer": model["n_layer"],
        "n_positions": model["n_positions"], "seq_len": config["seq_len"],
        "batch_size": config["batch_size"], "grad_accumulation_steps": config["grad_accumulation_steps"],
        "optimizer_steps": metadata["optimizer_steps_completed"],
        "executed_optimizer_steps": metadata["executed_optimizer_steps"],
        "num_warmup_steps": config["num_warmup_steps"], "min_lr": config["min_lr"], "max_lr": config["max_lr"],
        "parameters": metadata["parameters"], "final_train_moving_loss": run["history"][-1]["train-loss"],
        "val_loss": evaluation["val-loss"], "val_perplexity": evaluation["val-perplexity"],
        "planned_training_flops": metadata["planned_training_flops"],
        "completed_training_flops": metadata["completed_training_flops"],
        "executed_training_flops": metadata["executed_training_flops"], "within_1e15_budget": run["budget_ok"],
        "training_seconds": metadata.get("training_seconds", ""),
        "evaluation_seconds": metadata.get("evaluation_seconds", ""), "elapsed_seconds": metadata["elapsed_seconds"],
        "validation_tokens": metadata["validation_tokens"], "validation_targets": metadata["validation_targets"],
        "eval_batch_size": metadata["eval_batch_size"], "wandb_url": metadata.get("wandb_url") or "",
        "configuration_path": str(run["directory"] / "config.yaml"),
        "configuration_json": json.dumps(config, sort_keys=True),
        "source_sha256_json": json.dumps(metadata.get("source_sha256", {}), sort_keys=True),
        "data_cache_manifest_sha256": metadata.get("data_cache_manifest_sha256") or "",
    }


def plateau_analysis(run: dict | None) -> tuple[list[dict], str]:
    if run is None:
        return [], "A completed GPT-tiny baseline is unavailable; no baseline saturation claim can be made."
    history = run["history"]
    windows = []
    for start in range(0, len(history), WINDOW):
        rows = history[start:start + WINDOW]
        windows.append({"start": start + 1, "end": start + len(rows), "count": len(rows),
                        "mean": statistics.fmean(row["train-loss"] for row in rows)})
    full = [window for window in windows if window["count"] == WINDOW]
    if len(full) < 2:
        return windows, "There are fewer than two complete 200-update windows; saturation cannot be assessed by this exploratory method."
    previous, last = full[-2:]
    delta = last["mean"] - previous["mean"]
    text = (f"The final two complete 200-update window means are {previous['mean']:.6f} and "
            f"{last['mean']:.6f}; their change (later minus earlier) is {delta:+.6f} nats.")
    if delta < -0.02:
        text += (f" The decrease exceeds 0.02 nats, so there is no clear saturation by "
                 f"{last['end']:,} updates under this exploratory check.")
    elif abs(delta) <= 0.02:
        text += " This is a small endpoint change under a 0.02-nat heuristic, but it does not establish an exact saturation step."
    else:
        text += " The final window increases by more than 0.02 nats, which does not establish a stable plateau."
    if windows[-1]["count"] != WINDOW:
        text += " The final partial window is listed separately and excluded from that comparison."
    text += " This is a descriptive training-curve check, not an estimate of the optimal stopping point or a significance test."
    return windows, text


def plot_results(runs: list[dict], baseline: dict | None, destination: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    colors = plt.get_cmap("tab10").colors
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.6), constrained_layout=True)
    for index, run in enumerate(runs):
        steps = [row["optimizer_steps_completed"] for row in run["history"]]
        losses = [row["train-loss"] for row in run["history"]]
        label = run["name"] + (" (baseline)" if run["baseline"] else "")
        axes[0].plot(steps, losses, label=label, color=colors[index], linewidth=1.2)
        axes[1].plot([step * run["metadata"]["flops_per_step"] / 1e12 for step in steps], losses,
                     label=label, color=colors[index], linewidth=1.2)
    for axis in axes:
        axis.set_ylabel("Training cross-entropy (logged rolling mean)")
        axis.grid(alpha=0.2)
    axes[0].set_xlabel("Completed optimizer updates")
    axes[1].set_xlabel("Completed training FLOPs (trillions)")
    axes[0].legend(fontsize=8)
    figure.suptitle("Training loss: completed experiments")
    figure.savefig(destination / "training-curves.png", dpi=180)
    figure.savefig(destination / "training-curves.pdf")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(max(7, len(runs) * 1.5), 4.8), constrained_layout=True)
    values = [run["evaluation"]["val-perplexity"] for run in runs]
    bars = axis.bar(range(len(runs)), values, color=[colors[i] for i in range(len(runs))])
    axis.bar_label(bars, labels=[f"{value:.3f}" for value in values], padding=4)
    axis.set_xticks(range(len(runs)), [run["name"] + ("\n(baseline)" if run["baseline"] else "") for run in runs], rotation=15)
    axis.set_ylabel("Validation perplexity (lower is better)")
    axis.set_title("Same validation sequences and targets for every run")
    axis.set_ylim(0, max(values) * 1.16)
    figure.savefig(destination / "validation-comparison.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    if baseline is None:
        axis.text(0.5, 0.5, "No completed GPT-tiny baseline", transform=axis.transAxes, ha="center")
    else:
        axis.plot([row["optimizer_steps_completed"] for row in baseline["history"]],
                  [row["train-loss"] for row in baseline["history"]], linewidth=1.4)
    axis.set(xlabel="Completed optimizer updates", ylabel="Training cross-entropy (logged rolling mean)",
             title="GPT-tiny baseline training loss")
    axis.grid(alpha=0.2)
    figure.savefig(destination / "baseline-training.png", dpi=180)
    figure.savefig(destination / "baseline-training.pdf")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 4), constrained_layout=True)
    if baseline is None:
        axis.text(0.5, 0.5, "No completed GPT-tiny baseline", transform=axis.transAxes, ha="center")
    else:
        axis.plot([row["step"] for row in baseline["history"]],
                  [row["learning-rate"] for row in baseline["history"]], linewidth=1.5)
    axis.set(xlabel="Schedule step t (zero-based)", ylabel="Learning rate", title="GPT-tiny baseline learning-rate schedule")
    axis.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    axis.grid(alpha=0.2)
    figure.savefig(destination / "baseline-learning-rate.png", dpi=180)
    plt.close(figure)


def md_table(headers: list[str], rows: list[list]) -> str:
    def cell(value):
        return str(value).replace("|", "\\|").replace("\n", " ")
    return "\n".join(["| " + " | ".join(map(cell, headers)) + " |",
                      "| " + " | ".join("---" for _ in headers) + " |"] +
                     ["| " + " | ".join(map(cell, row)) + " |" for row in rows])


def differences(run: dict, baseline: dict | None) -> str:
    if baseline is None:
        return "Baseline unavailable; see the exact configuration."
    changes = []
    for key, value in run["config"].items():
        if key in {"output_dir", "model_config"}:
            continue
        if baseline["config"].get(key) != value:
            changes.append(f"{key}: {baseline['config'].get(key)} -> {value}")
    for key, value in run["config"]["model_config"].items():
        if baseline["config"]["model_config"].get(key) != value:
            changes.append(f"{key}: {baseline['config']['model_config'].get(key)} -> {value}")
    return "; ".join(changes) or "Baseline hyperparameters."


def write_reports(runs: list[dict], baseline: dict | None, best: dict | None, destination: Path) -> None:
    windows, plateau_text = plateau_analysis(baseline)
    rows = [result_row(run) for run in runs]
    with (destination / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    first = runs[0]["metadata"]
    seeds = sorted({run["metadata"]["seed"] for run in runs})
    devices = sorted({run["metadata"]["device"] for run in runs})
    dtypes = sorted({run["metadata"]["training_dtype"] for run in runs})
    provenance = (
        f"These {len(runs)} completed runs use the assignment's supplied C4 token data, "
        f"seed(s) {seeds}, device(s) {', '.join(devices)}, and precision {', '.join(dtypes)}. "
        f"The common canonical validation prefix contains {first['validation_tokens']:,} input tokens, "
        f"{first['validation_sequences']:,} sequences, and {first['validation_targets']:,} scored next-token targets "
        f"out of {first['validation_available_tokens']:,} available input tokens. "
        "All runs evaluate this complete canonical prefix, rather than a short validation sample; "
        "the final dataset remainder is omitted consistently."
    )
    caveats = (
        ("Each configuration was measured at one seed; these results do not establish robustness across seeds. "
         if len(seeds) == 1 else "The runs use different seeds, so configuration effects are confounded with seed variation. ") +
        "The sampler uses a separate CPU generator seeded at model seed + 1. "
        "Training loss is the recorded moving average over at most 20 optimizer updates' microbatch losses, "
        "not a separate full-training-set evaluation; its rolling window restarts after resume. "
        "FLOPs are the assignment's training estimate and exclude evaluation, checkpointing, and data preparation. "
        "Executed FLOPs include recorded repeated updates after interruptions; the compliance check uses the maximum "
        "of planned, completed, and executed training FLOPs against the per-run limit of 1e15. "
        "Reported durations are recorded wall-clock values; elapsed time includes setup/checkpointing, and a resumed "
        "run's training_seconds may omit an interrupted segment not finalized in metadata. "
        "The same validation set guided the sequential search and selected the winner, so its final score is "
        "a tuning result rather than an independent test result; it does not establish a globally optimal configuration."
    )
    if best is None:
        selection = "No completed run is within the 1e15 FLOP limit; no eligible best configuration is selected."
    else:
        configuration_reference = best["directory"] / "config.yaml"
        if configuration_reference.is_relative_to(PROJECT_ROOT):
            configuration_reference = configuration_reference.relative_to(PROJECT_ROOT)
        best_config_path = PROJECT_ROOT / "configs" / "GPT-best.yaml"
        best_config_matches = (
            best_config_path.is_file()
            and OmegaConf.to_container(OmegaConf.load(best_config_path), resolve=True) == best["config"]
        )
        if best_config_matches:
            configuration_status = "The matching selected configuration has already been saved to configs/GPT-best.yaml. "
        elif best_config_path.is_file():
            configuration_status = "The existing configs/GPT-best.yaml does not match this observed winner and must be reviewed before submission. "
        else:
            configuration_status = "The recommended submission configuration path is configs/GPT-best.yaml; it has not yet been written. "
        selection = (
            f"The best observed eligible configuration is {best['name']} with validation loss "
            f"{best['evaluation']['val-loss']:.6f} and perplexity {best['evaluation']['val-perplexity']:.6f}. "
            f"It is selected by the lowest validation perplexity among the completed, budget-compliant runs, "
            f"not by the lowest training loss. Its exact configuration is {configuration_reference}. "
            + configuration_status +
            "This is the best measured candidate in this search, not a claim of global optimality."
        )
    procedure_parts = [
        f"I compared {len(runs)} completed configurations (at most five in the search) using the supplied "
        f"C4 training tokens and the same canonical validation sequences, with model seed(s) {seeds}, "
        f"device(s) {', '.join(devices)}, and precision {', '.join(dtypes)}."
    ]
    by_name = {run["name"]: run for run in runs}
    lr_trial = by_name.get("GPT-tiny-lr1e-3")
    if baseline is not None and lr_trial is not None:
        lr_winner = min((baseline, lr_trial), key=lambda run: run["evaluation"]["val-perplexity"])
        selected_lr = lr_winner["config"]["max_lr"]
        procedure_parts.append(
            f"I first compared peak learning rates {baseline['config']['max_lr']:g} and "
            f"{lr_trial['config']['max_lr']:g}; {selected_lr:g} gave the lower validation perplexity."
        )
        architecture_runs = [by_name[name] for name in ("GPT-tiny-depth4", "GPT-tiny-width64") if name in by_name]
        transferred = [run for run in architecture_runs if run["config"]["max_lr"] == selected_lr]
        if transferred:
            descriptions = [f"{run['config']['model_config']['n_layer']}-layer" if run["name"] == "GPT-tiny-depth4"
                            else f"width-{run['config']['model_config']['n_embd']}" for run in transferred]
            procedure_parts.append("I transferred that learning rate to the " + " and ".join(descriptions) + " trial(s).")
    width_trial = by_name.get("GPT-tiny-width64")
    if width_trial is not None:
        width_model = width_trial["config"]["model_config"]
        head_dim = width_model["n_embd"] // width_model["n_head"]
        preserving = (baseline is not None and head_dim ==
                      baseline["config"]["model_config"]["n_embd"] // baseline["config"]["model_config"]["n_head"])
        procedure_parts.append(
            f"The width-{width_model['n_embd']} trial also used {width_model['n_head']} attention heads, "
            + ("preserving" if preserving else "giving") + f" a per-head dimension of {head_dim}."
        )
    first_four_names = ("GPT-tiny", "GPT-tiny-lr1e-3", "GPT-tiny-depth4", "GPT-tiny-width64")
    first_four = [by_name[name] for name in first_four_names if name in by_name]
    if len(first_four) == 4:
        update_counts = {run["config"]["num_training_steps"] for run in first_four}
        token_counts = {run["config"]["num_training_steps"] * run["config"]["batch_size"] *
                        run["config"]["grad_accumulation_steps"] * run["config"]["seq_len"] for run in first_four}
        if len(update_counts) == len(token_counts) == 1:
            comparison_note = (
                f"The first four trials each used {next(iter(update_counts)):,} updates and "
                f"{next(iter(token_counts)):,} input-token exposures, but their model sizes gave different FLOP costs."
            )
            procedure_parts.append(comparison_note)
            caveats += " " + comparison_note
    longer_trial = by_name.get("GPT-tuned-4000")
    if longer_trial is not None and len(first_four) == 4:
        first_four_winner = min(first_four, key=lambda run: run["evaluation"]["val-perplexity"])
        previous = statistics.fmean(row["train-loss"] for row in first_four_winner["history"][-400:-200])
        final = statistics.fmean(row["train-loss"] for row in first_four_winner["history"][-200:])
        if final < previous:
            procedure_parts.append(
                f"Because the first-four winner ({first_four_winner['name']}) still had a decreasing final "
                "200-update mean logged loss, I used the fifth trial for longer training."
            )
        longer_note = (
            f"The fifth trial trained afresh for {longer_trial['config']['num_training_steps']:,} updates, "
            f"using that longer cosine horizon while leaving warmup at {longer_trial['config']['num_warmup_steps']} updates; "
            "it did not continue the weights from the 2,000-update run."
        )
        procedure_parts.append(longer_note)
        caveats += " " + longer_note + " Consequently, this trial changes the learning-rate trajectory as well as training duration."
    procedure_parts.append(
        f"I checked each run against the 1e15 estimated training-FLOP limit; "
        f"{sum(run['budget_ok'] for run in runs)} of {len(runs)} completed runs passed this check. "
        "The selection rule is lowest validation perplexity among completed configurations satisfying that limit, "
        "with one measurement per configuration and no independent test-set claim."
    )
    procedure = " ".join(procedure_parts)
    baseline_metrics = "A completed GPT-tiny baseline is unavailable."
    if baseline is not None:
        baseline_metrics = (
            f"The measured baseline validation loss is {baseline['evaluation']['val-loss']:.6f} nats "
            f"and validation perplexity is {baseline['evaluation']['val-perplexity']:.6f}, "
            f"after {baseline['metadata']['optimizer_steps_completed']:,} optimizer updates. "
            f"The final logged moving training loss is {baseline['history'][-1]['train-loss']:.6f}."
        )
    metric_rows = [[row["run"], f"{row['parameters']:,}", f"{row['final_train_moving_loss']:.6f}",
                    f"{row['val_loss']:.6f}", f"{row['val_perplexity']:.6f}",
                    row["planned_training_flops"], row["executed_training_flops"], row["within_1e15_budget"]] for row in rows]
    config_rows = [[row[key] for key in ("run", "n_embd", "n_head", "n_layer", "n_positions", "seq_len", "batch_size",
                                        "grad_accumulation_steps", "optimizer_steps", "num_warmup_steps", "min_lr", "max_lr")] for row in rows]
    timing_rows = [[row["run"], row["training_seconds"], row["evaluation_seconds"], row["elapsed_seconds"],
                    row["wandb_url"] or "No online URL recorded"] for row in rows]
    lines = ["# Training experiment report", "", provenance, "", selection, "", "## Measured results", "",
             md_table(["Run", "Parameters", "Final moving train NLL", "Validation NLL", "Validation PPL", "Planned FLOPs", "Executed FLOPs", "Within 1e15"], metric_rows),
             "", "## Exact hyperparameters", "", "D = embedding dimension, H = heads, L = layers, P = positions, S = sequence length, B = microbatch size, A = accumulation.", "",
             md_table(["Run", "D", "H", "L", "P", "S", "B", "A", "Updates", "Warmup", "Min LR", "Max LR"], config_rows),
             "", "## Durations and W&B evidence", "", "All durations below are seconds.", "",
             md_table(["Run", "Training seconds", "Evaluation seconds", "Elapsed seconds", "W&B run"], timing_rows),
             "", "The local plots use the same train-loss and learning-rate values logged to W&B. If the assignment requests a W&B graph or screenshot, obtain it from the recorded online run URL; these local plots do not satisfy that source requirement by themselves.",
             "", "![Training curves](training-curves.png)", "", "![Validation comparison](validation-comparison.png)",
             "", "![Baseline learning rate](baseline-learning-rate.png)", "", "## Q3.3.A: measured baseline validation loss", "",
             baseline_metrics, "", "## Q3.3.B: observed saturation", "", plateau_text, "",
             "Exploratory method: divide the logged 20-update moving loss into nonoverlapping windows of 200 optimizer updates and average the logged values within each window. These averages are descriptive, correlated statistics; the 0.02-nat endpoint heuristic was not validated as an optimal stopping criterion.",
             "", md_table(["Updates", "Observations", "Mean logged training loss"], [[f"{w['start']}-{w['end']}", w["count"], f"{w['mean']:.6f}"] for w in windows]),
             "", "## Q3.3.C: baseline training graph", "", "![Baseline training loss](baseline-training.png)", "",
             "This graph contains only the baseline's recorded training loss. A W&B screenshot, if required by the assignment, must be obtained from the baseline's actual run URL listed above.",
             "", "## Q3.4.A: experimental procedure", "", procedure, "", "## Q3.4: changes from the baseline", ""]
    lines.extend(f"- **{run['name']}**: {differences(run, baseline)}" for run in runs)
    lines.extend(["", "## Interpretation and reproducibility limits", "", caveats, "",
                  "Only completed runs with their full saved artifact set are included in the comparisons; incomplete and failed runs are excluded. Exact resolved configuration JSON and source/data hashes are included in results.csv, alongside all full-precision metrics.", ""])
    for run in runs:
        lines.extend([f"### Saved configuration: {run['name']}", "", "```yaml", OmegaConf.to_yaml(OmegaConf.create(run["config"])).rstrip(), "```", ""])
    (destination / "training-report.md").write_text("\n".join(lines))
    write_latex(runs, baseline, windows, plateau_text, selection, provenance, caveats, procedure, destination)


def tex_escape(value) -> str:
    replacements = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
                    "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return r"\(\to\)".join(
        "".join(replacements.get(character, character) for character in part)
        for part in str(value).split("->")
    )


def write_latex(runs, baseline, windows, plateau_text, selection, provenance, caveats, procedure, destination):
    lines = [r"\documentclass[11pt]{article}", r"\usepackage[margin=1in]{geometry}",
             r"\usepackage{amsmath,booktabs,graphicx,longtable,hyperref}", r"\begin{document}",
             r"\section*{Question 3.2}", r"\paragraph{3.2.A.}",
             r"Let $a$ be the number of warmup steps, $b$ the total training steps, and $\mathrm{lr}_{\min},\mathrm{lr}_{\max}$ the learning-rate bounds. For $a>0$:",
             r"\[\mathrm{lr}(t)=\begin{cases}", r"\mathrm{lr}_{\max}\,t/a, & 0\leq t\leq a,\\",
             r"\mathrm{lr}_{\min}+\frac{\mathrm{lr}_{\max}-\mathrm{lr}_{\min}}{2}\left[1+\cos\left(\pi\frac{t-a}{b-a}\right)\right], & a<t<b,\\",
             r"\mathrm{lr}_{\min}, & t\geq b.", r"\end{cases}\]",
             r"When $a=0$, omit the warmup branch and apply cosine decay for $0\leq t<b$. The implementation evaluates $t=0,\ldots,b-1$, so the final applied rate approaches the endpoint; $\mathrm{lr}(b)=\mathrm{lr}_{\min}$.",
             r"\paragraph{3.2.B.} Cosine annealing permits larger updates early in training and smoothly reduces their size for finer adjustments later. Compared with a constant learning rate, it can avoid the slow initial learning of a small fixed rate and the late oscillation of a large fixed rate, although improved performance is not guaranteed.",
             r"\begin{figure}[ht]\centering", r"\includegraphics[width=0.85\linewidth]{baseline-learning-rate.png}",
             r"\caption{Actual applied learning rates for the completed baseline.}", r"\end{figure}",
             r"\section*{Question 3.3}", r"\paragraph{3.3.A.}"]
    if baseline is not None:
        metadata, evaluation = baseline["metadata"], baseline["evaluation"]
        lines.append(tex_escape(f"The measured GPT-tiny baseline validation loss is {evaluation['val-loss']:.6f} nats, "
                                f"and its validation perplexity is {evaluation['val-perplexity']:.6f}. "
                                f"The baseline completed {metadata['optimizer_steps_completed']:,} optimizer updates with "
                                f"{metadata['parameters']:,} parameters and {metadata['completed_training_flops']:,} estimated training FLOPs. "
                                f"Its final logged moving training loss is {baseline['history'][-1]['train-loss']:.6f}."))
    else:
        lines.append("A completed GPT-tiny baseline is unavailable; no validation result is reported for it.")
    lines.extend([tex_escape(provenance), r"\paragraph{3.3.B.}", tex_escape(plateau_text),
                  r"\paragraph{Exploratory method.} Nonoverlapping 200-update means are computed from the logged 20-update moving training loss. The 0.02-nat threshold is a descriptive endpoint heuristic, not a validated optimal stopping rule.",
                  r"\begin{center}\begin{tabular}{rr}\toprule Updates & Mean logged loss\\\midrule"])
    lines.extend(f"{w['start']}--{w['end']} & {w['mean']:.6f}" + r"\\" for w in windows)
    lines.extend([r"\bottomrule\end{tabular}\end{center}", r"\paragraph{3.3.C.}",
                  r"The following graph contains only the recorded baseline training loss. It uses the same metrics logged to W\&B, but a requested W\&B screenshot must be captured from the baseline's online run URL listed below.",
                  r"\begin{figure}[ht]\centering", r"\includegraphics[width=0.9\linewidth]{baseline-training.pdf}",
                  r"\caption{GPT-tiny baseline: actual logged moving training loss versus completed optimizer updates.}", r"\end{figure}",
                  r"\section*{Question 3.4}", r"\paragraph{3.4.A.}", tex_escape(procedure),
                  r"\paragraph{Observed result.}", tex_escape(selection),
                  r"\begin{center}\resizebox{\linewidth}{!}{\begin{tabular}{lrrrr}\toprule Run & Parameters & Val. NLL & Val. PPL & Executed FLOPs\\\midrule"])
    for run in runs:
        m, e = run["metadata"], run["evaluation"]
        lines.append(f"{tex_escape(run['name'])} & {m['parameters']:,} & {e['val-loss']:.6f} & {e['val-perplexity']:.6f} & {m['executed_training_flops']:.6e}" + r"\\")
    lines.extend([r"\bottomrule\end{tabular}}\end{center}",
                  r"\paragraph{Exact configurations.} $D$ is embedding dimension, $H$ attention heads, $L$ layers, $P$ positions, $S$ sequence length, $B$ microbatch size, and $A$ accumulation steps.",
                  r"\begin{center}\resizebox{\linewidth}{!}{\begin{tabular}{lrrrrrrrrrrr}\toprule Run & $D$ & $H$ & $L$ & $P$ & $S$ & $B$ & $A$ & Updates & Warmup & Min LR & Max LR\\\midrule"])
    for run in runs:
        row = result_row(run)
        values = [row[key] for key in ("run", "n_embd", "n_head", "n_layer", "n_positions", "seq_len", "batch_size",
                                      "grad_accumulation_steps", "optimizer_steps", "num_warmup_steps", "min_lr", "max_lr")]
        lines.append(" & ".join(tex_escape(value) for value in values) + r"\\")
    lines.extend([r"\bottomrule\end{tabular}}\end{center}", r"\begin{itemize}"])
    lines.extend(r"\item " + tex_escape(f"{run['name']}: {differences(run, baseline)}") for run in runs)
    lines.extend([r"\end{itemize}", r"\begin{figure}[ht]\centering", r"\includegraphics[width=\linewidth]{training-curves.pdf}",
                  r"\caption{Comparison of all completed experiments; GPT-tiny is marked as the baseline.}", r"\end{figure}", tex_escape(caveats),
                  r"\paragraph{W\&B graph requirement.} Local plots are provided for analysis. A requested W\&B screenshot must be captured from the actual online run; use the URLs below.", r"\begin{itemize}"])
    for run in runs:
        url = run["metadata"].get("wandb_url")
        lines.append(r"\item " + tex_escape(run["name"]) + ": " +
                     (r"\href{" + url + r"}{View the recorded online W\&B run}" if url else "No online URL recorded."))
    lines.extend([r"\end{itemize}", r"\end{document}", ""])
    (destination / "answers-q3.tex").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT / "outputs")
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_dir():
        parser.error(f"Experiment root does not exist: {root}")
    try:
        runs = load_runs(root)
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))
    baseline = next((run for run in runs if run["baseline"]), None)
    eligible = [run for run in runs if run["budget_ok"]]
    best = min(eligible, key=lambda run: run["evaluation"]["val-perplexity"]) if eligible else None
    destination = PROJECT_ROOT / "reports" / "training"
    destination.mkdir(parents=True, exist_ok=True)
    plot_results(runs, baseline, destination)
    write_reports(runs, baseline, best, destination)
    print(json.dumps({"completed_runs": len(runs), "report_directory": str(destination),
                      "best_observed": best["name"] if best else None}, indent=2))


if __name__ == "__main__":
    main()
