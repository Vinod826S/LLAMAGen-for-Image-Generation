import json, glob
R = "../results/laptop"; OUT = "tables"
import os; os.makedirs(OUT, exist_ok=True)
F = {json.load(open(f))["name"]: json.load(open(f)) for f in glob.glob(f"{R}/fidelity/*.json") if "_reference" not in f}
ref = json.load(open(f"{R}/fidelity/_reference.json"))
order = [("rtn4", "RTN", "4", "--"), ("awq4_prefix64", "AWQ", "4", "prefix-64"), ("awq4_random512", "AWQ", "4", "random-512"),
         ("awq4_full", "AWQ", "4", "full"), ("gptq4_prefix64_ao", "GPTQ$^\\dagger$", "4", "prefix-64"),
         ("gptq4_prefix64", "GPTQ", "4", "prefix-64"), ("gptq4_random512", "GPTQ", "4", "random-512"), ("gptq4_full", "GPTQ", "4", "full"),
         ("rtn3", "RTN", "3", "--"), ("awq3_full", "AWQ", "3", "full"), ("gptq3_full", "GPTQ", "3", "full")]
L = []
L.append("\\begin{tabular}{@{}llr rr rr rr r@{}}\\toprule")
L.append("& & & \\multicolumn{2}{c}{layer rel.\\ MSE ($\\times 10^{-3}$)} & \\multicolumn{2}{c}{KL to BF16 $\\downarrow$} & \\multicolumn{2}{c}{top-1 agree. $\\uparrow$} & \\\\")
L.append("\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}")
L.append("method & bits & calib. & calib. & held-out & exact & latent & exact & latent & PPL \\\\\\midrule")
L.append(f"BF16 judge & 16 & -- & -- & -- & 0 & 0 & 1.00 & 1.00 & {ref['bf16']['ppl']:.0f} \\\\")
L.append(f"GPT-B drafter & 16 & -- & -- & -- & {ref['gptb']['kl']:.2f} & {ref['gptb']['latent_kl64']:.2f} & {ref['gptb']['top1']:.2f} & {ref['gptb']['top1_latent64']:.2f} & {ref['gptb']['ppl']:.0f} \\\\\\midrule")
for k, meth, b, cal in order:
    j = F[k]; m = j["metrics"]; l = j["layer"]
    if k == "rtn3": L.append("\\midrule")
    L.append(f"{meth} & {b} & {cal} & {1e3*l['calib_rel_mse']:.1f} & {1e3*l['holdout_rel_mse']:.1f} & {m['kl']:.3f} & {m['latent_kl64']:.3f} & {m['top1']:.2f} & {m['top1_latent64']:.2f} & {m['ppl']:.0f} \\\\")
L.append("\\bottomrule\\end{tabular}")
open(f"{OUT}/tab_quant.tex", "w").write("\n".join(L) + "\n")

# CFG branch table
rows = [("rtn4", "RTN-4"), ("awq4_full", "AWQ-4"), ("gptq4_full", "GPTQ-4")]
L = ["\\begin{tabular}{@{}lrrrr@{}}\\toprule", "quantized & no CFG & both & cond.\\ only & uncond.\\ only \\\\\\midrule"]
for k, n in rows:
    m = F[k]["metrics"]
    L.append(f"{n} & {m['kl_cond_only']:.3f} & {m['kl']:.3f} & {m['kl_mix_condQ']:.3f} & {m['kl_mix_uncondQ']:.3f} \\\\")
L.append("\\bottomrule\\end{tabular}")
open(f"{OUT}/tab_cfg.tex", "w").write("\n".join(L) + "\n")
print(open(f"{OUT}/tab_quant.tex").read()); print(open(f"{OUT}/tab_cfg.tex").read())
