import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

HERE = Path(__file__).resolve().parent
METHODS = [
    ("original_us", "Original", "o"),
    ("precomputed_projections_us", "First-layer tables", "s"),
    ("full_table_us", "Full logits table", "^"),
]

def plot():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
    for ax, device, title in zip(axes, ["cpu", "cuda"], ["CPU (Core i9-14900HX)", "GPU (RTX 4070 Ti SUPER)"]):
        path = HERE / f"results_{device}.json"
        rows = json.loads(path.read_text(encoding="utf-8"))["results"]
        rows.sort(key=lambda row: row["batch_size"])
        batches = [row["batch_size"] for row in rows]
        for key, label, marker in METHODS:
            ax.plot(batches, [r[key] for r in rows], marker=marker, label=label)

        ax.set_title(title)
        ax.set_xlabel("Batch size")
        ax.set_xscale("log", base=2)
        ax.set_xticks(batches, labels=batches)
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Time per batch (µs)")
    axes[0].set_yscale("log", base=2)
    ticks = [8, 16, 32, 64, 128, 256]
    axes[0].set_yticks(ticks, labels=ticks)
    axes[0].yaxis.set_minor_locator(NullLocator())
    axes[0].set_ylim(6.5, 280)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(HERE / "mlp_forward_time.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    plot()
