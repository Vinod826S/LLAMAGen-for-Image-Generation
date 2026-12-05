import json, glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "../results/laptop"; C = "../results/calib_sweep"; OUT = "figs"
BLUE, ORANGE, AQUA, YELLOW, VIOLET, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2", "#8c8c8c", "#191919", "#666666"
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999", "axes.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK, "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.5, "lines.linewidth": 1.6, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})

# ---------- Fig: LANTERN acceptance vs output distortion (latent TV, K=64 smoothing) ----------
sw = json.load(open(f"{R}/sweep.json"))["grid"]
fig, axs = plt.subplots(1, 2, figsize=(5.5, 1.85))
cols = {4: AQUA, 16: ORANGE, 64: BLUE, 256: VIOLET}
deltas = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
exact = sw["K1_d0.0"]["alpha"]
da = sw["drafter_alone"]
for ax, key, xl in ((axs[0], "tv_out", "exact one-step TV to judge"), (axs[1], "tv_latent64", "latent TV to judge ($K{=}64$ smoothing)")):
    for K, c in cols.items():
        xs = [0.0] + [sw[f"K{K}_d{d}"][key] for d in deltas]
        ys = [exact] + [sw[f"K{K}_d{d}"]["alpha"] for d in deltas]
        ax.plot(xs, ys, "-o", color=c, ms=3, label=f"$K={K}$", zorder=3)
        if K == 64:
            p = sw["K64_d0.05"]
            ax.plot([p[key]], [p["alpha"]], "o", ms=7, mfc="none", mec=INK, mew=0.9, zorder=4)
            ax.annotate("our setting\n($K{=}64,\\delta{=}0.05$)", (p[key], p["alpha"]), xytext=(4, -40),
                        textcoords="offset points", fontsize=6.5, color=INK2,
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5))
    ax.axvline(da[key], color=GRAY, ls="--", lw=1)
    ax.text(da[key], 0.445, "drafter\nalone ", fontsize=6.5, color=INK2, ha="right", va="bottom")
    ax.plot([0], [exact], "s", color=INK, ms=4, zorder=5)
    ax.set_xlabel(xl); ax.set_xlim(-0.02, 0.6); ax.set_ylim(0.42, 1.0)
axs[0].text(0.012, exact + 0.012, "exact SD", fontsize=6.5, color=INK2)
xx = np.linspace(0, 0.56, 10)
axs[0].plot(xx, exact + xx, ":", color=INK, lw=0.9, zorder=2)
axs[0].text(0.13, exact + 0.13 + 0.075, "$\\alpha=\\alpha_{\\mathrm{exact}}+\\mathrm{TV}$", fontsize=6.5, color=INK2, rotation=33)
axs[0].set_ylabel("per-token acceptance $\\alpha$")
axs[1].legend(loc="upper left", frameon=False, handlelength=1.5)
fig.tight_layout(w_pad=1.5)
fig.savefig(f"{OUT}/sweep_pareto.pdf"); plt.close(fig)

# ---------- Fig: calibration-size sweep ----------
rows = {}
for f in glob.glob(f"{C}/*_n*.json"):
    j = json.load(open(f)); rows[(j["method"], j["n_images"])] = j
ns = [1, 2, 8, 32, 128]
fig, axs = plt.subplots(1, 2, figsize=(5.5, 1.55))
for m, c, lab in (("gptq", ORANGE, "GPTQ-4"), ("awq", BLUE, "AWQ-4")):
    axs[0].plot(ns, [rows[(m, n)]["gap"] for n in ns], "-o", color=c, ms=3.5, label=lab)
    axs[1].plot(ns, [rows[(m, n)]["fidelity"]["kl"] for n in ns], "-o", color=c, ms=3.5, label=lab)
rtn = rows[("rtn", 8)]
axs[0].axhline(rtn["gap"], color=GRAY, ls="--", lw=1); axs[0].text(9, 0.95, "RTN-4 (no calibration)", fontsize=6.5, color=INK2, va="top")
axs[1].axhline(rtn["fidelity"]["kl"], color=GRAY, ls="--", lw=1); axs[1].text(1.05, rtn["fidelity"]["kl"] + 0.006, "RTN-4", fontsize=6.5, color=INK2)
for ax in axs:
    ax.set_xscale("log"); ax.set_xticks(ns); ax.set_xticklabels([str(n) for n in ns]); ax.minorticks_off()
    ax.set_xlabel("calibration images ($\\times$1,152 activation rows)")
axs[0].set_yscale("log"); axs[0].set_ylim(0.8, 35); axs[0].set_yticks([1, 2, 5, 10, 20]); axs[0].set_yticklabels(["1", "2", "5", "10", "20"])
axs[0].set_ylabel("held-out / calibration\nlayer error")
axs[1].set_ylabel("KL to BF16 judge")
axs[1].set_ylim(0, 0.34)
for m, lab, dy in (("gptq", "GPTQ-4", 0.018), ("awq", "AWQ-4", -0.03)):
    axs[1].text(128 * 1.12, rows[(m, 128)]["fidelity"]["kl"] + dy, lab, fontsize=6.5, color=INK2, ha="left")
axs[0].legend(loc="upper right", frameon=False)
fig.tight_layout(w_pad=1.8)
fig.savefig(f"{OUT}/calib_sweep.pdf"); plt.close(fig)
print("ok")
