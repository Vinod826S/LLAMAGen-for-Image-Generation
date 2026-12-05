"""
cfg_sweep.py -- how the guidance scale shapes speculative decoding and 4-bit quantization error.

For each CFG scale s, sample reference images from the BF16 judge at that scale, then teacher-force the
judge (P), the GPT-B drafter (Q) and the AWQ-4 judge (W) on them and measure, per token position:
  entropy of P; exact SD acceptance sum min(P,Q); LANTERN (K=16/64, delta=0.05) acceptance, exact and latent
  one-step TV; drafter-judge TV (exact / latent); AWQ-4 KL, latent KL, top-1 agreement; and the lossless
  acceptance of AWQ-4 self-speculation sum min(P,W).
Results: <out>/cfg_sweep.json (+ partial results after every scale).

  python cfg_sweep.py --out cfg_out --calib tokens.pt [--gpu 1] [--n_img 16]
"""
import argparse, os, json, time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="cfg_out")
    ap.add_argument("--calib", default="tokens.pt")
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--n_img", type=int, default=16)
    ap.add_argument("--cfgs", default="1.0,1.5,1.75,2.0,3.0,4.0,6.0")
    a = ap.parse_args()
    if a.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)

    import torch
    import torch.nn.functional as F
    import report_lib as R

    R.set_out_root(a.out)
    path = os.path.join(a.out, "cfg_sweep.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    cfgs = [float(x) for x in a.cfgs.split(",")]
    if all(str(s) in res for s in cfgs):
        return
    classes = [5 + 31 * k for k in range(a.n_img)]          # same classes as the cfg-4 evaluation set

    sets = torch.load(a.calib, map_location="cpu")
    vq = R.load_vq()
    nbr = R.build_neighbors(vq, K=64)
    ops = {K: R.NeighborOps(nbr, K) for K in (16, 64)}
    S64 = ops[64]
    draft = R.load_draft()
    target = R.load_target()
    torch.manual_seed(0)
    awq = R.load_target()
    R.quantize_model(awq, "awq", 4, "full", sets["calib"], sets["holdout"])
    R.log(f"[cfg_sweep] models ready, dtype={R.DTYPE}")

    for s in cfgs:
        if str(s) in res:
            continue
        t0 = time.perf_counter()
        toks = R.ar_generate(target, classes, seed=7000 + int(round(100 * s)), cfg=s)
        acc = {}

        def add(k, v):
            acc.setdefault(k, []).append(float(v))

        for i, c in enumerate(classes):
            probs = {}
            for name, m in (("P", target), ("Q", draft), ("W", awq)):
                lc, lu = R.tf_logits(m, c, toks[i])
                probs[name] = F.softmax(R.guided(lc, lu, s), dim=-1)
            P, Q, W = probs["P"], probs["Q"], probs["W"]
            logP, logQ, logW = R.safe_log(P), R.safe_log(Q), R.safe_log(W)
            sP, sQ, sW = S64.smooth(P), S64.smooth(Q), S64.smooth(W)
            add("entropy_P", (-(P * logP).sum(-1)).mean())
            add("entropy_Q", (-(Q * logQ).sum(-1)).mean())
            add("alpha_exact", torch.minimum(P, Q).sum(-1).mean())
            add("tv_drafter", (0.5 * (P - Q).abs().sum(-1)).mean())
            add("tv_drafter_latent64", (0.5 * (sP - sQ).abs().sum(-1)).mean())
            add("kl_drafter", R.kl_rows(P, logP, logQ).mean())
            for K, op in ops.items():
                al, tv, out = R.lantern_accept(P, Q, op.pool(P), 0.05, return_out=True)
                add(f"alpha_K{K}", al.mean())
                add(f"tv_K{K}", tv.mean())
                add(f"tv_K{K}_latent64", (0.5 * (S64.smooth(out) - sP).abs().sum(-1)).mean())
            add("kl_awq", R.kl_rows(P, logP, logW).mean())
            add("kl_awq_latent64", R.kl_rows(sP, R.safe_log(sP), R.safe_log(sW)).mean())
            add("top1_awq", (P.argmax(-1) == W.argmax(-1)).float().mean())
            add("alpha_selfspec_awq", torch.minimum(P, W).sum(-1).mean())
            del probs, P, Q, W, logP, logQ, logW, sP, sQ, sW
        row = {k: sum(v) / len(v) for k, v in acc.items()}
        for k in ("alpha_exact", "alpha_K16", "alpha_K64", "alpha_selfspec_awq"):
            row["calls_" + k] = 1 + 575 / R.expected_tokens_per_call(row[k])
        row.update(n_img=len(classes), time_s=time.perf_counter() - t0)
        res[str(s)] = row
        json.dump(res, open(path, "w"), indent=1)
        R.log(f"[cfg_sweep] cfg={s}: " + ", ".join(f"{k}={v:.3f}" for k, v in row.items()))
    R.log("[cfg_sweep] finished")


if __name__ == "__main__":
    main()
