import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
exec(open("scripts/make_figs_laptop.py").read().split("# ---------- Fig: LANTERN")[0])
M = "../results/imagenet_cfg4"; K = "../results/imagenet_cfg1.75"

# ---------- Fig: CFG sweep ----------
cs = json.load(open(f"{K}/cfg_sweep.json"))
s = sorted(cs, key=float); x = [float(v) for v in s]
fig, AX = plt.subplots(1, 4, figsize=(5.5, 1.62))
axs = AX[:2]
ax = axs[0]
for key, c, lab in (("calls_alpha_exact", GRAY, "exact SD (GPT-B)"), ("calls_alpha_selfspec_awq", AQUA, "exact SD (AWQ-4 self)"),
                    ("calls_alpha_K16", ORANGE, "LANTERN $K{=}16$"), ("calls_alpha_K64", BLUE, "LANTERN $K{=}64$")):
    ax.plot(x, [cs[v][key] for v in s], "-o", color=c, ms=3, label=lab)
ax.set_ylabel("pred. judge calls / image"); ax.set_ylim(100, 520)
ax.legend(loc="upper left", frameon=False, handlelength=1.0, fontsize=5.5)
ax = axs[1]
ax.plot(x, [cs[v]["tv_drafter"] for v in s], "--", color=GRAY, label="drafter alone")
ax.plot(x, [cs[v]["tv_K64"] for v in s], "-o", color=BLUE, ms=3, label="LANTERN $K{=}64$")
ax.plot(x, [cs[v]["tv_K16"] for v in s], "-o", color=ORANGE, ms=3, label="LANTERN $K{=}16$")
ax.set_ylabel("one-step TV to judge"); ax.set_ylim(0, 0.72)
ax.legend(loc="lower right", frameon=False, handlelength=1.0, fontsize=5.5)
for ax in axs:
    ax.set_xlabel("CFG scale $s$"); ax.set_xticks([1, 2, 4, 6]); ax.set_xticklabels(["1", "2", "4", "6"])
    for v in (1.75, 4):
        ax.axvline(v, color="#cccccc", lw=0.8, zorder=0)
# ---------- metric vs number of evaluation images (panels 3-4) ----------
meth = [("xxl_bf16", INK, "XXL BF16"), ("xxl_awq4", BLUE, "XXL AWQ-4"), ("xxl_gptq4", ORANGE, "XXL GPTQ-4"), ("gptb_bf16", AQUA, "GPT-B")]
axs = AX[2:]
for m, c, lab in meth:
    a = json.load(open(f"{M}/{m}_adm.json"))["curves"]; t = json.load(open(f"{M}/{m}_cls.json"))["curves"]
    Ns = sorted(int(n) for n in a)
    mu = np.array([a[str(n)]["fid_mean"] for n in Ns]); sd = np.array([a[str(n)]["fid_std"] for n in Ns])
    axs[0].plot(Ns, mu, "-o", ms=2.5, color=c, label=lab); axs[0].fill_between(Ns, mu - sd, mu + sd, color=c, alpha=0.15, lw=0)
    Nt = sorted(int(n) for n in t)
    mu = np.array([t[str(n)]["top1_mean"] for n in Nt]); sd = np.array([t[str(n)]["top1_std"] for n in Nt])
    axs[1].plot(Nt, mu, "-o", ms=2.5, color=c, label=lab); axs[1].fill_between(Nt, mu - sd, mu + sd, color=c, alpha=0.15, lw=0)
axs[0].set_yscale("log"); axs[0].set_ylabel("FID")
axs[1].set_ylabel("ViT top-1 (%)"); axs[1].set_ylim(50, 102)
axs[1].legend(loc="lower right", frameon=False, handlelength=1.0, fontsize=5.5)
for ax in axs:
    ax.set_xscale("log"); ax.set_xlabel("evaluation images $N$"); ax.set_xticks([20, 100, 1000, 10000]); ax.set_xticklabels(["20", "100", "1k", "10k"]); ax.minorticks_off()
    ax.axvline(20, color="#cccccc", lw=0.8, zorder=0)
for ax, t in zip(AX, "abcd"):
    ax.set_title(f"({t})", loc="left", fontsize=7.5, pad=2)
fig.tight_layout(w_pad=0.6); fig.savefig(f"{OUT}/cfg_and_n.pdf"); plt.close(fig)
print("ok")
