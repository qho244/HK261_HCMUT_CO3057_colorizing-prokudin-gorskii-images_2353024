"""E3 - How robust is each method? One degradation is varied at a time; the others keep
their default value (shift <= 3 %, gain 0.8-1.2, offset +-0.05, noise 0.01, border 4 %)."""
from common import FIGURES, METHOD_LABELS, SERIES, TABLES, TEXT2, plot_style, read_csv, summarise, write_csv
from synthetic_runner import run_conditions

METHODS = ["ssd-int", "zncc-int", "zncc-grad", "phase-grad"]
VARIABLES = {
    "noise_sigma": ("noise sigma", [0.0, 0.02, 0.05, 0.1, 0.15, 0.2]),
    "gain_ratio": ("gain of G/R relative to B", [0.3, 0.5, 0.75, 1.0, 1.5, 2.0]),
    "gamma": ("gamma applied to G/R", [0.4, 0.6, 1.0, 1.5, 2.5, 4.0]),
    "shift_magnitude": ("shift magnitude (fraction of short side)", [0.01, 0.03, 0.05, 0.07, 0.09, 0.11]),
    "border_frac": ("black border width (fraction of short side)", [0.0, 0.04, 0.08, 0.12, 0.16, 0.20]),
}


def run():
    conds = [(var, val, {var: val}, {}) for var, (_, vals) in VARIABLES.items() for val in vals]
    rows = run_conditions(3, conds, METHODS)
    write_csv(TABLES / "e3_raw.csv", rows)
    summ = summarise(rows, ["variable", "value", "method"])
    write_csv(TABLES / "e3_summary.csv", summ)
    figure()


def figure():
    plt = plot_style()
    summ = read_csv(TABLES / "e3_summary.csv")
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.0))
    axes = axes.ravel()
    for ax, (var, (label, vals)) in zip(axes, VARIABLES.items()):
        for k, m in enumerate(METHODS):
            d = [x for x in summ if x["variable"] == var and x["method"] == m]
            d.sort(key=lambda x: float(x["value"]))
            ax.plot([float(x["value"]) for x in d], [100 * float(x["success_rate"]) for x in d], "o-",
                    color=SERIES[k], label=METHOD_LABELS[m], markersize=4)
        ax.set_title(label, fontsize=9)
        ax.set_ylim(-3, 103)
        ax.set_ylabel("success rate, %")
    axes[-1].axis("off")
    h, l = axes[0].get_legend_handles_labels()
    axes[-1].legend(h, l, loc="center", fontsize=9, title="method", title_fontsize=9)
    axes[-1].text(0.5, 0.08, "13 references x 3 seeds x 2 channels\nper point (n = 78)", ha="center",
                  transform=axes[-1].transAxes, fontsize=8, color=TEXT2)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_e3_robustness.png")
    plt.close(fig)


if __name__ == "__main__":
    run()
