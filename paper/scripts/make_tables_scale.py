import json, os
import numpy as np
M = "../results/imagenet_cfg4"; K = "../results/imagenet_cfg1.75"; OUT = "tables"
NAMES = {"xxl_bf16": "XXL BF16 (AR)", "xxl_awq4": "XXL AWQ-4 (AR)", "xxl_gptq4": "XXL GPTQ-4 (AR)", "gptb_bf16": "GPT-B (AR)",
         "lantern_bf16": "LANTERN, BF16 judge", "lantern_awq4": "LANTERN, AWQ-4 judge", "lantern_gptq4": "LANTERN, GPTQ-4 judge"}
f1 = lambda v: "--" if v is None else f"{v:.1f}"
f2 = lambda v: "--" if v is None else f"{v:.2f}"
def row(name, d, top1, bold=()):
    cells = [f2(d.get("FID")) if d.get("n",0)>=5000 else f1(d.get("FID")), f1(d.get("IS")), f2(d.get("precision")), f2(d.get("recall")), f1(top1)]
    return NAMES[name] + " & " + " & ".join(cells) + r" \\"
def top1_first(m, n=1000):
    p = f"{M}/{m}_top5.npy"
    if not os.path.exists(p): return None
    t = np.load(p)[:n]; return float((t[:, 0] == np.arange(len(t)) % 1000).mean() * 100)
L = [r"\begin{tabular}{@{}lccccc@{}}\toprule", r"& FID$\downarrow$ & IS$\uparrow$ & Prec.$\uparrow$ & Rec.$\uparrow$ & Top-1$\uparrow$ \\\midrule",
     r"\multicolumn{6}{@{}l}{\emph{CFG 4, 10{,}000 images (A100, BF16)}} \\"]
for m in ["xxl_bf16", "xxl_awq4", "xxl_gptq4", "gptb_bf16"]:
    L.append(row(m, json.load(open(f"{M}/{m}_adm.json"))["full"], json.load(open(f"{M}/{m}_cls.json"))["top1"]))
mp = f"{M}/matched_first1000.json"
mt = json.load(open(mp)) if os.path.exists(mp) else {}
L.append(r"\midrule\multicolumn{6}{@{}l}{\emph{CFG 4, 1{,}000 images, one per class}} \\")
for m in ["xxl_bf16", "gptb_bf16", "lantern_bf16", "lantern_awq4", "lantern_gptq4"]:
    t = top1_first(m) if m.startswith(("xxl", "gptb")) else (json.load(open(f"{M}/{m}_cls.json"))["top1"] if os.path.exists(f"{M}/{m}_cls.json") else None)
    L.append(row(m, mt.get(m, {}), t))
a = json.load(open(f"{K}/adm_matched.json")); c = json.load(open(f"{K}/cls_matched.json"))
L.append(r"\midrule\multicolumn{6}{@{}l}{\emph{CFG 1.75, 1{,}000 images, one per class (T4, FP16)}} \\")
for m in ["xxl_bf16", "xxl_awq4", "gptb_bf16", "lantern_bf16"]:
    k = m + "_cfg1.75"; L.append(row(m, a[k], c[k]["top1"]))
L.append(r"\bottomrule\end{tabular}")
open(f"{OUT}/tab_imagenet.tex", "w").write("\n".join(L) + "\n")
print("\n".join(L)); print("matched cfg4 present:", bool(mt))
