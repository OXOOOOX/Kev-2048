"""Render saved experiment histories without loading a model or retraining."""
import argparse
import json
import math
from pathlib import Path


def plot(run):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = json.loads((run / "result.json").read_text(encoding="utf-8"))
    trials = summary["trials"]
    improvement = "diagnostics" in summary
    descriptions = {"a-optimization": "A: Longer optimization", "b-stage-weight": "B: Stage weights",
                    "c-action-cost": "C: Stage weights and action cost"}
    columns = min(3 if improvement else 2, len(trials))
    figure, axes = plt.subplots(math.ceil(len(trials) / columns), columns,
                                figsize=(14.4, 4.8) if improvement else (12, 7.6),
                                squeeze=False, sharex=True, sharey=True,
                                layout="constrained")
    for axis, trial in zip(axes.flat, trials):
        history = json.loads((run / trial["trial"] / "history.json").read_text(encoding="utf-8"))
        epochs = [row["epoch"] for row in history]
        axis.plot(epochs, [row["train"]["teacher_loss"] for row in history], label="Train", color="#2876a8")
        axis.plot(epochs, [row["dev"]["teacher_loss"] for row in history], label="Development", color="#cf6437")
        best = next(row for row in history if row["epoch"] == trial["best_epoch"])
        axis.scatter([best["epoch"]], [best["dev"]["teacher_loss"]], color="#cf6437", zorder=4)
        axis.axvline(best["epoch"], color="#8b9198", linestyle=":", linewidth=1)
        parameters = trial["hyperparameters"]
        title = descriptions[trial["trial"]] if improvement else f"LR {parameters['lr']:g} / KL {parameters['kl_weight']:g}"
        axis.set_title(f"{title}\n"
                       f"Best epoch {best['epoch']} / stopped at {epochs[-1]}")
        axis.set_xlabel("Epoch (0 = official baseline)")
        axis.set_ylabel("Teacher loss")
        axis.grid(alpha=.2)
        axis.legend(frameon=False)
    for axis in list(axes.flat)[len(trials):]:
        axis.set_visible(False)
    note = ("Comparable unweighted teacher loss. Markers show the selected checkpoints."
            if improvement else "Teacher loss: lower is better; gameplay has not been evaluated")
    figure.suptitle(f"{summary['train_rows']:,} train / {summary['dev_rows']:,} development boards | FP32 head only\n"
                   f"{note}", fontsize=14)
    outputs = [run / "learning-curves.png", run / "learning-curves.svg"]
    for path in outputs:
        figure.savefig(path, dpi=170, facecolor="white")
    plt.close(figure)
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    arguments = parser.parse_args()
    for output in plot(arguments.run.resolve()):
        print(output)
