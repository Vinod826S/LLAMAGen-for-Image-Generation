"""
calib_sweep.py -- does GPTQ overfit its calibration data, and does more calibration data fix it?

For GPTQ-4 and AWQ-4 we quantise GPT-XXL with calibration sets of n = 1, 2, 8, 32, 128 full images
(1,152 activation rows per image; the widest layer has 4,096 inputs, so n <= 3 gives a rank-deficient
Hessian) and measure, for every n:
  * layer output error on the calibration rows vs on 8 held-out images (the overfitting gap)
  * whole-model fidelity vs BF16 on 32 held-out reference images: KL, latent KL (K=64), top-1, NLL
RTN-4 (no calibration) is included once as a reference. Everything is generated inside the run.
Runs on Modal via `modal run --detach modal_ar.py --step calib` (A100, ~45 min).
"""
import os, json, time, math
import numpy as np
import torch
import torch.nn.functional as F
import report_lib as R

EVAL_CLASSES = [5 + 31 * k for k in range(32)]
HOLD_CLASSES = [72, 555, 123, 444, 608, 777, 888, 999]
BASE_CALIB = [207, 387, 974, 33, 151, 291, 417, 813]


def calib_classes(n=128):
    taken = set(EVAL_CLASSES) | set(HOLD_CLASSES) | set(BASE_CALIB)
    extra = [c for c in range(1, 1000, 7) if c not in taken]
    return (BASE_CALIB + extra)[:n]


def gen(model, classes, seed0, bs=32):
    toks = [R.ar_generate(model, classes[b:b + bs], seed0 + b).cpu() for b in range(0, len(classes), bs)]
    return dict(classes=list(classes), tokens=torch.cat(toks, 0))


@torch.no_grad()
def fidelity(tgt, m, ev, op):
    keys = ("kl", "latent_kl64", "top1", "nll")
    acc = {k: 0.0 for k in keys}
    n = len(ev["classes"])
    for i in range(n):
        c, t = ev["classes"][i], ev["tokens"][i]
        rc, ru = R.tf_logits(tgt, c, t)
        qc, qu = R.tf_logits(m, c, t)
        lP = F.log_softmax(R.guided(rc, ru), -1); P = lP.exp()
        lQ = F.log_softmax(R.guided(qc, qu), -1); Q = lQ.exp()
        acc["kl"] += float(R.kl_rows(P, lP, lQ).mean()) / n
        SP, SQ = op.smooth(P), op.smooth(Q)
        acc["latent_kl64"] += float(R.kl_rows(SP, R.safe_log(SP), R.safe_log(SQ)).mean()) / n
        acc["top1"] += float((P.argmax(-1) == Q.argmax(-1)).float().mean()) / n
        acc["nll"] += float(-lQ.gather(1, t.to(R.DEVICE).long()[:, None]).mean()) / n
    acc["ppl"] = math.exp(acc["nll"])
    return acc


def run(out_dir, sizes=(1, 2, 8, 32, 128), methods=(("gptq", 4), ("awq", 4))):
    R.set_out_root(out_dir)
    tgt = R.load_target()
    vq = R.load_vq()
    op = R.NeighborOps(R.build_neighbors(vq, K=64), 64)
    sp = os.path.join(out_dir, "sets.pt")
    if os.path.exists(sp):
        sets = torch.load(sp, map_location="cpu")
    else:
        sets = dict(eval=gen(tgt, EVAL_CLASSES, 100), calib=gen(tgt, calib_classes(max(sizes)), 200),
                    holdout=gen(tgt, HOLD_CLASSES, 300))
        torch.save(sets, sp)
        R.log("[calib] generated eval/calib/holdout sets")
    ev, cal, hold = sets["eval"], sets["calib"], sets["holdout"]
    if not R.exists("bf16.json"):
        R.save_json(fidelity(tgt, tgt, ev, op), "bf16.json")
    jobs = [("rtn", 4, 8)] + [(m, b, n) for m, b in methods for n in sizes]
    for method, bits, n in jobs:
        key = f"{method}{bits}_n{n}"
        if R.exists(f"{key}.json"):
            continue
        cs = dict(classes=cal["classes"][:n], tokens=cal["tokens"][:n])
        torch.manual_seed(0)
        m = R.load_target()
        stats, qt = R.quantize_model(m, method, bits, "full", cs, hold)
        fid = fidelity(tgt, m, ev, op)
        layer = {k: float(np.mean([s[k] for s in stats])) for k in
                 ("calib_rel_mse", "holdout_rel_mse", "calib_mse", "holdout_mse")}
        res = dict(method=method, bits=bits, n_images=n, rows=int(stats[0]["n_calib_rows"]), quant_time_s=qt,
                   layer=layer, gap=layer["holdout_rel_mse"] / max(layer["calib_rel_mse"], 1e-12),
                   fidelity=fid, layer_stats=stats)
        R.save_json(res, f"{key}.json")
        R.log(f"[calib] {key}: rows {res['rows']} calib/holdout relMSE {layer['calib_rel_mse']:.5f}/"
              f"{layer['holdout_rel_mse']:.5f} (gap {res['gap']:.2f}x)  KL {fid['kl']:.4f} "
              f"latKL {fid['latent_kl64']:.4f} top1 {fid['top1']:.3f}  ({qt:.0f}s)")
        del m
        R.free()
    R.log("[calib] done")
