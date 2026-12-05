"""
run_experiments.py -- end-of-term report experiments (STATS 425, LlamaGen + LANTERN + GPTQ/AWQ).

Run from the Codes folder, in the same conda env as the notebook, with the notebook kernel SHUT DOWN
(it holds GPU memory):

    python run_experiments.py --smoke                 # ~20-25 min end-to-end check of every stage
    python run_experiments.py                         # everything (~10 h), resumable
    python run_experiments.py --stages quality,qmetrics   # selected stages

Results go to outputs/report/ (smoke: outputs/report_smoke/). Every stage/config/method saves its own
JSON as soon as it finishes; re-running skips anything already done, so a crash loses at most one item.
"""
import argparse, os, time, math
import numpy as np
import torch
import torch.nn.functional as F

import report_lib as R
from report_lib import log, DEVICE, T_IMG, V

STAGES = ["refs", "fidelity", "sweep", "timing", "sweep_real", "selfspec", "quality", "qmetrics"]

EVAL_CLASSES = [5 + 31 * k for k in range(32)]                  # fidelity / sweep reference set
CALIB_CLASSES = [207, 387, 974, 33, 151, 291, 417, 813]           # disjoint from every eval set
HOLD_CLASSES = [72, 555]                                          # held-out activations for layer MSE
Q_CLASSES = list(range(0, 1000, 10))                              # 100-image quality set

CONFIGS = {
    # name: (method, bits, calibration source, act_order)
    "rtn4":              ("rtn", 4, None, False),
    "rtn3":              ("rtn", 3, None, False),
    "awq4_prefix64":     ("awq", 4, "prefix64", False),
    "awq4_random512":    ("awq", 4, "random512", False),
    "awq4_full":         ("awq", 4, "full", False),
    "gptq4_prefix64":    ("gptq", 4, "prefix64", False),
    "gptq4_random512":   ("gptq", 4, "random512", False),
    "gptq4_full":        ("gptq", 4, "full", False),
    "gptq4_prefix64_ao": ("gptq", 4, "prefix64", True),   # the variant from the notebook / slide 9
    "awq3_prefix64":     ("awq", 3, "prefix64", False),
    "awq3_full":         ("awq", 3, "full", False),
    "gptq3_prefix64":    ("gptq", 3, "prefix64", False),
    "gptq3_full":        ("gptq", 3, "full", False),
}

DELTAS = [0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
KS = [1, 4, 16, 64, 256]
LANTERN_K, LANTERN_DELTA, GAMMA = 64, 0.05, 4


class Cfg:
    pass


def settings(smoke):
    c = Cfg()
    c.smoke = smoke
    c.n_eval = 2 if smoke else 32
    c.configs = ["rtn4", "awq4_prefix64", "gptq4_full"] if smoke else list(CONFIGS)
    c.max_blocks = 4 if smoke else None
    c.deltas = [0.0, 0.05, 0.2] if smoke else DELTAS
    c.ks = [1, 64] if smoke else KS
    c.timing_reps = 3 if smoke else 40
    c.real_deltas = [0.05] if smoke else [0.0, 0.02, 0.1, 0.2]
    c.n_real = 1 if smoke else 8
    c.ss_deltas = [0.05] if smoke else [0.0, 0.05]
    c.n_selfspec = 1 if smoke else 4
    c.n_q_ar = 4 if smoke else 100
    c.n_q_spec = 1 if smoke else 100
    return c


# --------------------------------------------------------------------------------------
# shared state helpers
# --------------------------------------------------------------------------------------
_VQ = None
_NBR = None


def vq():
    global _VQ
    if _VQ is None:
        _VQ = R.load_vq()
    return _VQ


def nbr():
    global _NBR
    if _NBR is None:
        _NBR = R.build_neighbors(vq(), K=max(KS))
    return _NBR


def load_sets():
    t = torch.load(R.out_path("refs", "tokens.pt"), map_location="cpu")
    return t["eval"], t["calib"], t["holdout"]


def quantized_target(name, cfg, calib, hold):
    method, bits, src, ao = CONFIGS[name]
    torch.manual_seed(0)
    m = R.load_target()
    stats, qtime = R.quantize_model(m, method, bits, src, calib, hold, act_order=ao, max_blocks=cfg.max_blocks)
    return m, stats, qtime


# --------------------------------------------------------------------------------------
# stage: refs
# --------------------------------------------------------------------------------------
def stage_refs(cfg):
    if R.exists("refs", "done.json"):
        log("[refs] already done")
        return
    log("[refs] generating reference sequences with BF16 GPT-XXL")
    tgt = R.load_target()
    sets = {}
    for name, classes, seed0 in (("eval", EVAL_CLASSES[:cfg.n_eval], 100),
                                 ("calib", CALIB_CLASSES, 200), ("holdout", HOLD_CLASSES, 300)):
        toks = []
        for b in range(0, len(classes), 4):
            toks.append(R.ar_generate(tgt, classes[b:b + 4], seed0 + b).cpu())
        sets[name] = dict(classes=classes, tokens=torch.cat(toks, 0))
        log(f"[refs]   {name}: {len(classes)} sequences")
    torch.save(sets, R.out_path("refs", "tokens.pt"))
    # teacher-forced logits of the BF16 judge and the 111M drafter on the eval set (bf16 on disk)
    for tag, model_fn in (("xxl", lambda: tgt), ("gptb", R.load_draft)):
        m = model_fn()
        for i, (c, t) in enumerate(zip(sets["eval"]["classes"], sets["eval"]["tokens"])):
            lc, lu = R.tf_logits(m, c, t)
            torch.save({"c": lc.to(torch.bfloat16).cpu(), "u": lu.to(torch.bfloat16).cpu()},
                       R.out_path("refs", "logits", f"{tag}_{i:02d}.pt"))
        if tag == "gptb":
            del m
        log(f"[refs]   cached teacher-forced logits: {tag}")
    del tgt
    R.free()
    R.save_json({"n_eval": cfg.n_eval, "eval_classes": sets["eval"]["classes"],
                 "calib_classes": CALIB_CLASSES, "hold_classes": HOLD_CLASSES}, "refs", "done.json")


def ref_logits(tag, i):
    d = torch.load(R.out_path("refs", "logits", f"{tag}_{i:02d}.pt"), map_location=DEVICE)
    return d["c"].float(), d["u"].float()


# --------------------------------------------------------------------------------------
# stage: fidelity (quantisation zoo vs BF16)
# --------------------------------------------------------------------------------------
@torch.no_grad()
def evaluate_distribution(get_q, n_eval, eval_tokens, ops, with_drafter=True):
    sums, curves = {}, {}

    def add(k, v):
        sums[k] = sums.get(k, 0.0) + float(v.mean())

    def addc(k, v):
        curves[k] = curves.get(k, 0) + v.detach().cpu().numpy().astype(np.float64)

    for i in range(n_eval):
        rc, ru = ref_logits("xxl", i)
        qc, qu = get_q(i)
        logP = F.log_softmax(R.guided(rc, ru), -1)
        P = logP.exp()
        logQ = F.log_softmax(R.guided(qc, qu), -1)
        Q = logQ.exp()
        kl = R.kl_rows(P, logP, logQ)
        add("kl", kl); addc("kl", kl)
        lPc, lQc = F.log_softmax(rc, -1), F.log_softmax(qc, -1)
        add("kl_cond_only", R.kl_rows(lPc.exp(), lPc, lQc))
        tv = 0.5 * (P - Q).abs().sum(-1)
        add("tv", tv)
        pa, qa = P.argmax(-1), Q.argmax(-1)
        add("top1", (pa == qa).float())
        add("top1_latent64", (ops[64].nbr[pa] == qa[:, None]).any(1).float())
        tok = eval_tokens[i].to(DEVICE).long()
        add("nll", -logQ.gather(1, tok[:, None]).squeeze(1))
        for K in (16, 64):
            SP, SQ = ops[K].smooth(P), ops[K].smooth(Q)
            lk = R.kl_rows(SP, R.safe_log(SP), R.safe_log(SQ))
            add(f"latent_kl{K}", lk)
            if K == 64:
                addc("latent_kl64", lk)
        # Q as drafter, BF16 judge verifies (quantised self-speculation)
        add("selfspec_alpha_exact", 1 - tv)
        a_l, tv_l = R.lantern_accept(P, Q, ops[64].pool(P), LANTERN_DELTA)
        add("selfspec_alpha_lantern", a_l); addc("selfspec_alpha_lantern", a_l)
        add("selfspec_tv_out_lantern", tv_l)
        # Q as judge, 111M drafter proposes
        if with_drafter:
            dc, du = ref_logits("gptb", i)
            D = F.softmax(R.guided(dc, du), -1)
            add("drafter_alpha_exact", torch.minimum(Q, D).sum(-1))
            a_d, _ = R.lantern_accept(Q, D, ops[64].pool(Q), LANTERN_DELTA)
            add("drafter_alpha_lantern", a_d)
        # per-branch sensitivity: quantise only one CFG branch
        for tagm, (c_, u_) in (("mix_condQ", (qc, ru)), ("mix_uncondQ", (rc, qu))):
            lM = F.log_softmax(R.guided(c_, u_), -1)
            add(f"kl_{tagm}", R.kl_rows(P, logP, lM))
    out = {k: v / n_eval for k, v in sums.items()}
    out["ppl"] = math.exp(out["nll"])
    return out, {k: (v / n_eval).tolist() for k, v in curves.items()}


def stage_fidelity(cfg):
    ev, calib, hold = load_sets()
    ops = {K: R.NeighborOps(nbr(), K) for K in (16, 64)}
    n = len(ev["classes"])
    # reference rows: BF16 itself (entropy / ppl baseline) and the 111M drafter
    if not R.exists("fidelity", "_reference.json"):
        def bf(i): return ref_logits("xxl", i)
        def gb(i): return ref_logits("gptb", i)
        r_bf, _ = evaluate_distribution(bf, n, ev["tokens"], ops)
        r_gb, c_gb = evaluate_distribution(gb, n, ev["tokens"], ops, with_drafter=False)
        R.save_json({"bf16": r_bf, "gptb": r_gb, "gptb_curves": c_gb}, "fidelity", "_reference.json")
        log(f"[fidelity] reference: BF16 ppl {r_bf['ppl']:.1f} | GPT-B kl {r_gb['kl']:.4f}")
    for name in cfg.configs:
        if R.exists("fidelity", f"{name}.json"):
            log(f"[fidelity] {name}: already done")
            continue
        log(f"[fidelity] {name}: quantising")
        m, stats, qtime = quantized_target(name, cfg, calib, hold)
        res, curves = evaluate_distribution(lambda i: R.tf_logits(m, ev["classes"][i], ev["tokens"][i]),
                                            n, ev["tokens"], ops)
        method, bits, src, ao = CONFIGS[name]
        layer = {k: float(np.mean([s[k] for s in stats])) for k in
                 ("calib_rel_mse", "holdout_rel_mse", "calib_mse", "holdout_mse")}
        alphas = [s["alpha"] for s in stats if s["alpha"] is not None]
        R.save_json(dict(name=name, method=method, bits=bits, source=src, act_order=ao,
                         quant_time_s=qtime, weight_gb=R.weight_gb(m), metrics=res, layer=layer,
                         awq_mean_alpha=float(np.mean(alphas)) if alphas else None,
                         curves=curves, layer_stats=stats), "fidelity", f"{name}.json")
        log(f"[fidelity] {name}: kl {res['kl']:.4f} latentKL64 {res['latent_kl64']:.4f} "
            f"top1 {res['top1']:.3f} selfspec-alpha(L) {res['selfspec_alpha_lantern']:.3f} "
            f"layer calib/holdout relMSE {layer['calib_rel_mse']:.4f}/{layer['holdout_rel_mse']:.4f}  ({qtime:.0f}s)")
        del m
        R.free()


# --------------------------------------------------------------------------------------
# stage: sweep (predicted acceptance + exact one-step distortion over delta, K)
# --------------------------------------------------------------------------------------
@torch.no_grad()
def stage_sweep(cfg):
    if R.exists("sweep.json"):
        log("[sweep] already done")
        return
    ev, _, _ = load_sets()
    n = len(ev["classes"])
    grid = {}
    maps = {}
    sm = {K: R.NeighborOps(nbr(), K) for K in (16, 64)}
    for K in cfg.ks:
        op = R.NeighborOps(nbr(), K)
        acc = {d: [0.0, 0.0, 0.0, 0.0] for d in cfg.deltas}
        base = [0.0, 0.0, 0.0]
        for i in range(n):
            rc, ru = ref_logits("xxl", i)
            dc, du = ref_logits("gptb", i)
            P = F.softmax(R.guided(rc, ru), -1)
            D = F.softmax(R.guided(dc, du), -1)
            SP = {k: sm[k].smooth(P) for k in sm}
            if K == cfg.ks[0]:
                # drafter alone vs judge: exact and latent TV (what 'accept everything' would cost)
                base[0] += float((0.5 * (D - P).abs().sum(-1)).mean()) / n
                for j, k in enumerate((16, 64)):
                    base[1 + j] += float((0.5 * (sm[k].smooth(D) - SP[k]).abs().sum(-1)).mean()) / n
            pooled = op.pool(P)
            for d in cfg.deltas:
                a, tv, out = R.lantern_accept(P, D, pooled, d, return_out=True)
                acc[d][0] += float(a.mean()) / n
                acc[d][1] += float(tv.mean()) / n
                for j, k in enumerate((16, 64)):
                    acc[d][2 + j] += float((0.5 * (sm[k].smooth(out) - SP[k]).abs().sum(-1)).mean()) / n
                if (K == LANTERN_K and abs(d - LANTERN_DELTA) < 1e-9) or (K == 1 and d == 0.0):
                    key = f"K{K}_d{d}"
                    maps[key] = maps.get(key, 0) + a.cpu().numpy() / n
        if K == cfg.ks[0]:
            grid["drafter_alone"] = dict(tv_out=base[0], tv_latent16=base[1], tv_latent64=base[2])
        for d in cfg.deltas:
            grid[f"K{K}_d{d}"] = dict(K=K, delta=d, alpha=acc[d][0], tv_out=acc[d][1],
                                      tv_latent16=acc[d][2], tv_latent64=acc[d][3],
                                      tokens_per_call=R.expected_tokens_per_call(acc[d][0], GAMMA))
        log(f"[sweep] K={K}: " + "  ".join(f"d={d}: a={acc[d][0]:.3f}/tv={acc[d][1]:.3f}/latTV64={acc[d][3]:.3f}"
                                           for d in cfg.deltas))
        del op
        R.free()
    log(f"[sweep] drafter alone vs judge: {grid['drafter_alone']}")
    R.save_json({"grid": grid, "position_maps": {k: v.tolist() for k, v in maps.items()}}, "sweep.json")


# --------------------------------------------------------------------------------------
# stage: timing (per-forward latency -> cost model)
# --------------------------------------------------------------------------------------
@torch.no_grad()
def time_forward(model, k, reps, warm=5):
    with torch.device(DEVICE):
        model.setup_caches(max_batch_size=2, max_seq_length=640, dtype=R.DTYPE)
    model(idx=None, cond_idx=torch.tensor([1, R.NULL_CLASS], device=DEVICE), input_pos=torch.tensor([0], device=DEVICE))
    ts = []
    for r in range(warm + reps):
        inp = torch.randint(0, V, (2, k), device=DEVICE)
        pos = torch.arange(100, 100 + k, device=DEVICE)
        R.sync()
        t0 = time.perf_counter()
        model(idx=inp, cond_idx=None, input_pos=pos)
        R.sync()
        if r >= warm:
            ts.append(time.perf_counter() - t0)
    return float(np.median(ts) * 1000)


def stage_timing(cfg):
    if R.exists("timing.json"):
        log("[timing] already done")
        return
    _, calib, hold = load_sets()
    out = {}
    for tag, fn in (("gptb_bf16", R.load_draft), ("xxl_bf16", R.load_target)):
        m = fn()
        out[tag] = {f"k{k}_ms": time_forward(m, k, cfg.timing_reps) for k in (1, GAMMA + 1)}
        out[tag]["weight_gb"] = R.weight_gb(m)
        del m
        R.free()
    m, _, _ = quantized_target("awq4_full", cfg, calib, hold)
    out["xxl_w4"] = {f"k{k}_ms": time_forward(m, k, cfg.timing_reps) for k in (1, GAMMA + 1)}
    out["xxl_w4"]["weight_gb"] = R.weight_gb(m)
    out["gpu"] = torch.cuda.get_device_name(0)
    del m
    R.free()
    R.save_json(out, "timing.json")
    log(f"[timing] {out}")


# --------------------------------------------------------------------------------------
# real speculative runs: delta sweep (GPT-B drafter) and quantised self-speculation
# --------------------------------------------------------------------------------------
def run_spec_images(target, draft, classes, seeds, nbr_k, delta, keep_tokens=False):
    stats, toks_out = [], []
    for c, s in zip(classes, seeds):
        torch.manual_seed(s)
        torch.cuda.manual_seed_all(s)
        R.sync()
        t0 = time.perf_counter()
        toks, st = R.speculative_generate(target, draft, c, nbr=nbr_k, delta=delta, gamma=GAMMA)
        R.sync()
        st["time_s"] = time.perf_counter() - t0
        st["cls"], st["seed"] = c, s
        stats.append(st)
        if keep_tokens:
            toks_out.append(toks)
    return (stats, toks_out) if keep_tokens else stats


def summarize_spec(stats):
    keys = ("alpha", "target_calls", "draft_calls", "time_s")
    out = {k: float(np.mean([s[k] for s in stats])) for k in keys}
    out["n"] = len(stats)
    return out


def stage_sweep_real(cfg):
    done = R.load_json("sweep_real.json") or {}
    tgt, drf = R.load_target(), R.load_draft()
    nb = nbr()[:, :LANTERN_K]
    classes, seeds = Q_CLASSES[:cfg.n_real], [5000 + i for i in range(cfg.n_real)]
    # batch-1 plain AR latency of the BF16 judge on the same images (reference for speed-ups)
    if "ar_b1" not in done:
        ts = []
        for c, s in zip(classes, seeds):
            R.sync(); t0 = time.perf_counter()
            R.ar_generate(tgt, [c], s)
            R.sync(); ts.append(time.perf_counter() - t0)
        done["ar_b1"] = {"time_s": float(np.mean(ts)), "n": len(ts)}
        R.save_json(done, "sweep_real.json")
        log(f"[sweep_real] AR batch-1: {done['ar_b1']['time_s']:.1f}s/img")
    for d in cfg.real_deltas:
        key = f"d{d}"
        if key in done:
            continue
        st = run_spec_images(tgt, drf, classes, seeds, nb, d)
        done[key] = {"delta": d, "K": LANTERN_K, "summary": summarize_spec(st), "per_image": st}
        R.save_json(done, "sweep_real.json")
        log(f"[sweep_real] delta={d}: {done[key]['summary']}")
    del tgt, drf
    R.free()


def stage_selfspec(cfg):
    done = R.load_json("selfspec.json") or {}
    if all(f"d{d}" in done for d in cfg.ss_deltas):
        log("[selfspec] already done")
        return
    _, calib, hold = load_sets()
    drf, _, _ = quantized_target("awq4_full", cfg, calib, hold)
    tgt = R.load_target()
    nb = nbr()[:, :LANTERN_K]
    classes, seeds = Q_CLASSES[:cfg.n_selfspec], [5000 + i for i in range(cfg.n_selfspec)]
    for d in cfg.ss_deltas:
        key = f"d{d}"
        if key in done:
            continue
        st = run_spec_images(tgt, drf, classes, seeds, nb, d)
        done[key] = {"delta": d, "drafter": "xxl_awq4_full", "summary": summarize_spec(st), "per_image": st}
        R.save_json(done, "selfspec.json")
        log(f"[selfspec] delta={d}: {done[key]['summary']}")
    del tgt, drf
    R.free()


# --------------------------------------------------------------------------------------
# stage: quality (100 images per method)
# --------------------------------------------------------------------------------------
def _save_imgs(name, imgs, stats, meta):
    np.savez_compressed(R.out_path("quality", f"imgs_{name}.npz"), imgs=np.stack(imgs))
    R.save_json(dict(meta, per_image=stats, n=len(imgs)), "quality", f"{name}.json")


def _load_partial(name):
    j = R.load_json("quality", f"{name}.json")
    p = R.out_path("quality", f"imgs_{name}.npz")
    if j is None or not os.path.exists(p):
        return [], []
    imgs = list(np.load(p)["imgs"])
    return imgs, j["per_image"]


def quality_ar(name, model, n, seed0, meta):
    imgs, stats = _load_partial(name)
    if len(imgs) >= n:
        log(f"[quality] {name}: already done")
        return
    torch.cuda.reset_peak_memory_stats()
    for b in range(len(imgs), n, 4):
        cls = Q_CLASSES[b:min(b + 4, n)]
        R.sync(); t0 = time.perf_counter()
        toks = R.ar_generate(model, cls, seed0 + b)
        R.sync(); dt = time.perf_counter() - t0
        for j, c in enumerate(cls):
            imgs.append(R.decode_uint8(vq(), toks[j:j + 1])[0].numpy())
            stats.append({"cls": c, "time_s": dt / len(cls), "batch": len(cls)})
        meta["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 1e9
        _save_imgs(name, imgs, stats, meta)
    log(f"[quality] {name}: {n} images, {np.mean([s['time_s'] for s in stats]):.1f}s/img (batched x4)")


def quality_spec(name, target, draft, n, meta):
    imgs, stats = _load_partial(name)
    if len(imgs) >= n:
        log(f"[quality] {name}: already done")
        return
    nb = nbr()[:, :LANTERN_K]
    torch.cuda.reset_peak_memory_stats()
    for i in range(len(imgs), n):
        sts, tks = run_spec_images(target, draft, [Q_CLASSES[i]], [5000 + i], nb, LANTERN_DELTA, keep_tokens=True)
        stats.append(sts[0])
        imgs.append(R.decode_uint8(vq(), tks[0])[0].numpy())
        if (i + 1) % 5 == 0 or i + 1 == n:
            meta["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 1e9
            _save_imgs(name, imgs, stats, meta)
    log(f"[quality] {name}: {n} images, " + str(summarize_spec(stats)))


def stage_quality(cfg):
    _, calib, hold = load_sets()
    n_ar, n_sp = cfg.n_q_ar, cfg.n_q_spec
    drf = R.load_draft()
    quality_ar("gptb_ar", drf, n_ar, 7000, {"method": "GPT-B 111M, BF16, AR"})
    tgt = R.load_target()
    quality_ar("xxl_bf16_ar", tgt, n_ar, 7000, {"method": "GPT-XXL 1.4B, BF16, AR"})
    quality_ar("xxl_bf16_ar_seedB", tgt, n_ar, 9000, {"method": "GPT-XXL BF16 AR, independent seeds (FID noise floor)"})
    quality_spec("lantern_bf16", tgt, drf, n_sp, {"method": "LANTERN, BF16 judge", "K": LANTERN_K, "delta": LANTERN_DELTA})
    del tgt
    R.free()
    for qname in ("awq4_full", "gptq4_full"):
        tag = qname.split("_")[0]
        if all(R.exists("quality", f"{x}.json") and len(R.load_json("quality", f"{x}.json")["per_image"]) >= nn
               for x, nn in ((f"xxl_{tag}_ar", n_ar), (f"lantern_{tag}", n_sp))):
            log(f"[quality] {tag}: already done")
            continue
        m, _, qt = quantized_target(qname, cfg, calib, hold)
        quality_ar(f"xxl_{tag}_ar", m, n_ar, 7000, {"method": f"GPT-XXL {tag.upper()} W4, AR", "weight_gb": R.weight_gb(m)})
        quality_spec(f"lantern_{tag}", m, drf, n_sp, {"method": f"LANTERN, {tag.upper()} W4 judge", "K": LANTERN_K,
                                                    "delta": LANTERN_DELTA, "weight_gb": R.weight_gb(m)})
        del m
        R.free()
    del drf
    R.free()


# --------------------------------------------------------------------------------------
# stage: qmetrics
# --------------------------------------------------------------------------------------
@torch.no_grad()
def stage_qmetrics(cfg):
    from torchmetrics.image.inception import InceptionScore
    from torchmetrics.image.fid import FrechetInceptionDistance
    from torchmetrics.image.kid import KernelInceptionDistance
    from torchvision.models import vit_b_16, ViT_B_16_Weights

    names = ["xxl_bf16_ar", "xxl_bf16_ar_seedB", "gptb_ar", "lantern_bf16",
             "xxl_awq4_ar", "lantern_awq4", "xxl_gptq4_ar", "lantern_gptq4"]
    sets = {}
    for nm in names:
        p = R.out_path("quality", f"imgs_{nm}.npz")
        if os.path.exists(p):
            sets[nm] = torch.from_numpy(np.load(p)["imgs"])
    if "xxl_bf16_ar" not in sets:
        log("[qmetrics] reference set missing")
        return
    weights = ViT_B_16_Weights.DEFAULT
    clf = vit_b_16(weights=weights).to(DEVICE).eval()
    prep = weights.transforms()
    ref = sets["xxl_bf16_ar"]
    res = {}
    for nm, imgs in sets.items():
        n = imgs.shape[0]
        cls = torch.tensor(Q_CLASSES[:n])
        top1 = top5 = 0
        for i in range(0, n, 16):
            x = torch.stack([prep(im) for im in imgs[i:i + 16]]).to(DEVICE)
            lg = clf(x)
            t5 = lg.topk(5, -1).indices.cpu()
            c = cls[i:i + 16]
            top1 += (t5[:, 0] == c).sum().item()
            top5 += (t5 == c[:, None]).any(1).sum().item()
        ism = InceptionScore(splits=min(10, n)).to(DEVICE)
        for i in range(0, n, 25):
            ism.update(imgs[i:i + 25].to(DEVICE))
        is_m, is_s = ism.compute()
        r = dict(n=n, top1=100 * top1 / n, top5=100 * top5 / n, IS=float(is_m), IS_std=float(is_s))
        if nm != "xxl_bf16_ar" and n >= 2:
          try:
            fid = FrechetInceptionDistance(feature=2048).to(DEVICE)
            for i in range(0, ref.shape[0], 25):
                fid.update(ref[i:i + 25].to(DEVICE), real=True)
            for i in range(0, n, 25):
                fid.update(imgs[i:i + 25].to(DEVICE), real=False)
            r["FID_vs_bf16"] = float(fid.compute())
            ss = min(50, n, ref.shape[0])
            kid = KernelInceptionDistance(subset_size=ss).to(DEVICE)
            for i in range(0, ref.shape[0], 25):
                kid.update(ref[i:i + 25].to(DEVICE), real=True)
            for i in range(0, n, 25):
                kid.update(imgs[i:i + 25].to(DEVICE), real=False)
            km, ks = kid.compute()
            r["KID_vs_bf16"], r["KID_std"] = float(km), float(ks)
          except Exception as e:
            log(f"[qmetrics] FID/KID failed for {nm}: {e}")
        j = R.load_json("quality", f"{nm}.json")
        if j:
            pi = j["per_image"]
            r["time_s"] = float(np.mean([s["time_s"] for s in pi]))
            if "alpha" in pi[0]:
                r["alpha"] = float(np.mean([s["alpha"] for s in pi]))
                r["target_calls"] = float(np.mean([s["target_calls"] for s in pi]))
                r["draft_calls"] = float(np.mean([s["draft_calls"] for s in pi]))
            r["peak_vram_gb"] = j.get("peak_vram_gb")
            r["weight_gb"] = j.get("weight_gb")
        res[nm] = r
        log(f"[qmetrics] {nm}: {r}")
        R.free()
    R.save_json(res, "quality_metrics.json")


# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--stages", default="all")
    a = ap.parse_args()
    cfg = settings(a.smoke)
    R.set_out_root(os.path.join(R.HERE, "outputs", "report_smoke" if a.smoke else "report"))
    stages = STAGES if a.stages == "all" else [s.strip() for s in a.stages.split(",")]
    log(f"=== run_experiments: stages={stages} smoke={a.smoke} GPU={torch.cuda.get_device_name(0)} "
        f"torch={torch.__version__}")
    fns = dict(refs=stage_refs, fidelity=stage_fidelity, sweep=stage_sweep, timing=stage_timing,
               sweep_real=stage_sweep_real, selfspec=stage_selfspec, quality=stage_quality,
               qmetrics=stage_qmetrics)
    for s in stages:
        t0 = time.perf_counter()
        log(f"--- stage {s} ---")
        try:
            fns[s](cfg)
        except Exception as e:
            import traceback
            log(f"!!! stage {s} FAILED: {type(e).__name__}: {e}")
            log(traceback.format_exc())
            R.free()
            continue
        log(f"--- stage {s} finished in {(time.perf_counter() - t0) / 60:.1f} min ---")
    log("=== all requested stages finished ===")


if __name__ == "__main__":
    main()
