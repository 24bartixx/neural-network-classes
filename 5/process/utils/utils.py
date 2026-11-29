import numpy as np
import matplotlib.pyplot as plt


def pad_histories(histories):
    n = max(len(h) for h in histories)
    return np.array([np.pad(np.asarray(h, dtype=float), (0, n - len(h)), constant_values=np.nan)
                     for h in histories])


def plot_avg_loss_curves(results):

    fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True, sharey=True)

    for ax, (prefix, title) in zip(axes, (("manual", "Manual model"), ("pytorch", "PyTorch model"))):
        for kind, color in (("train", "#2a78d6"), ("dev", "#eb6834")):
            curves = pad_histories([r[f"{prefix}_{kind}_loss"] for r in results])
            mean, std = np.nanmean(curves, axis=0), np.nanstd(curves, axis=0)
            epochs = np.arange(1, curves.shape[1] + 1)

            for run in curves:
                ax.plot(epochs, run, color=color, alpha=0.2, linewidth=1)
            ax.plot(epochs, mean, color=color, linewidth=2, label=f"{kind.capitalize()} (mean)")
            ax.fill_between(epochs, mean - std, mean + std, color=color, alpha=0.15)

        best = [int(np.argmin(r[f"{prefix}_dev_loss"])) + 1 for r in results]
        ax.axvline(np.mean(best), color="gray", linestyle="--", linewidth=1)

        ax.set_title(f"{title} | best dev epoch {np.mean(best):.0f} ± {np.std(best):.0f}", loc="left")
        ax.set_ylabel("Loss (BCE)")
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)

    axes[-1].set_xlabel("Epoch")
    fig.tight_layout()
    plt.show()