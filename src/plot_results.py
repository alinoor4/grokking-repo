"""
Generates the two result plots from the raw JSON logs saved by
sweep_wd.py and weight_norm_experiment.py.

Usage (run from repo root, after generating the JSON files with the
experiment scripts, or using the ones already committed under results/):
    python src/plot_results.py
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_weight_decay_sweep(json_path="results/v1/sweep_wd_all.json",
                             out_path="results/weight_decay_sweep.png"):
    data = json.load(open(json_path))
    wd_values = list(data.keys())
    colors = ["#d62728", "#ff7f0e", "#2ca02c", "#1f77b4", "#9467bd"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for wd, c in zip(wd_values, colors):
        h = data[wd]
        axes[0].plot(h["step"], h["train_acc"], color=c, label=f"wd={wd}")
        axes[1].plot(h["step"], h["val_acc"], color=c, label=f"wd={wd}")

    axes[0].set_title("Train accuracy")
    axes[1].set_title("Validation accuracy")
    for ax in axes:
        ax.set_xlabel("optimization step")
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0].set_ylabel("accuracy")
    fig.suptitle("Weight decay sweep — division mod 97, 50% train data, AdamW")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"saved {out_path}")


def plot_weight_norm_mechanism(json_path="results/v1/weight_norm_results.json",
                                out_path="results/weight_norm_mechanism.png",
                                wd_values=(0.0, 1.0), seeds=(0, 1, 2)):
    data = json.load(open(json_path))
    colors = {0.0: "#d62728", 1.0: "#2ca02c"}

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for wd in wd_values:
        steps = data[f"wd_{wd}_seed_{seeds[0]}"]["step"]
        val_accs = np.array([data[f"wd_{wd}_seed_{s}"]["val_acc"] for s in seeds])
        norms = np.array([data[f"wd_{wd}_seed_{s}"]["weight_norm"] for s in seeds])

        val_mean, val_std = val_accs.mean(0), val_accs.std(0)
        norm_mean, norm_std = norms.mean(0), norms.std(0)

        c = colors.get(wd, None)
        axes[0].plot(steps, val_mean, color=c, label=f"wd={wd}")
        axes[0].fill_between(steps, val_mean - val_std, val_mean + val_std, color=c, alpha=0.2)
        axes[1].plot(steps, norm_mean, color=c, label=f"wd={wd}")
        axes[1].fill_between(steps, norm_mean - norm_std, norm_mean + norm_std, color=c, alpha=0.2)

    axes[0].set_title("Validation accuracy (mean \u00b1 std, 3 seeds)")
    axes[0].set_ylabel("accuracy")
    axes[1].set_title("Total weight norm (mean \u00b1 std, 3 seeds)")
    axes[1].set_ylabel("||w||")
    for ax in axes:
        ax.set_xlabel("optimization step")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("Weight norm collapse coincides with generalization (div mod 97, 50% train)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"saved {out_path}")


if __name__ == "__main__":
    plot_weight_decay_sweep()
    plot_weight_norm_mechanism()
