"""
ar_worker.py -- plain autoregressive (AR) image generation in batches, resumable (Kaggle / laptop).

  python ar_worker.py --method xxl_bf16 --n 1000 --cfg 1.75 --tag _cfg1.75 --out samples [--gpu 1]

methods: xxl_bf16 (GPT-XXL 1.4B), gptb_bf16 (GPT-B 111M), xxl_awq4 / xxl_gptq4 (4-bit XXL, full calibration).
Image i uses class i % 1000; batch b uses seed 40000 + b. Shards of --shard images:
<out>/<method><tag>/shard_XXXXX.npz (imgs [k,256,256,3] uint8, classes, index) + shard_XXXXX.json (timing).
"""
import argparse, os, json, time, glob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--cfg", type=float, default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="samples")
    ap.add_argument("--calib", default="tokens.pt")
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--shard", type=int, default=100)
    a = ap.parse_args()
    if a.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    if a.cfg is not None:
        os.environ["LLAMAGEN_CFG"] = str(a.cfg)

    import numpy as np
    import torch
    import report_lib as R

    odir = os.path.join(a.out, a.method + a.tag)
    os.makedirs(odir, exist_ok=True)
    R.set_out_root(odir)
    todo = [k for k in range((a.n + a.shard - 1) // a.shard)
            if not os.path.exists(os.path.join(odir, f"shard_{k * a.shard:05d}.npz"))]
    R.log(f"[{a.method}{a.tag}] cfg={R.CFG} dtype={R.DTYPE} {len(todo)} shards to go")
    if not todo:
        return
    vq = R.load_vq()
    if a.method == "gptb_bf16":
        model = R.load_draft()
    elif a.method == "xxl_bf16":
        model = R.load_target()
    elif a.method in ("xxl_awq4", "xxl_gptq4"):
        sets = torch.load(a.calib, map_location="cpu")
        torch.manual_seed(0)
        model = R.load_target()
        R.quantize_model(model, "awq" if "awq" in a.method else "gptq", 4, "full", sets["calib"], sets["holdout"])
    else:
        raise ValueError(a.method)

    for k in todo:
        lo, hi = k * a.shard, min((k + 1) * a.shard, a.n)
        imgs = []
        torch.cuda.reset_peak_memory_stats()
        R.sync()
        t0 = time.perf_counter()
        for b in range(lo, hi, a.batch):
            idx = list(range(b, min(b + a.batch, hi)))
            toks = R.ar_generate(model, [i % 1000 for i in idx], 40000 + b)
            for c0 in range(0, len(idx), 8):
                imgs.append(R.decode_uint8_256(vq, toks[c0:c0 + 8]))
        R.sync()
        dt = time.perf_counter() - t0
        path = os.path.join(odir, f"shard_{lo:05d}.npz")
        tmp = path + ".tmp.npz"
        np.savez_compressed(tmp, imgs=np.concatenate(imgs), classes=np.array([i % 1000 for i in range(lo, hi)]),
                            index=np.arange(lo, hi))
        os.replace(tmp, path)
        meta = dict(n=hi - lo, time_s=dt, s_per_img=dt / (hi - lo), batch=a.batch, cfg=R.CFG,
                    gpu=torch.cuda.get_device_name(0), peak_gb=torch.cuda.max_memory_allocated() / 1e9)
        json.dump(meta, open(path.replace(".npz", ".json"), "w"))
        R.log(f"[{a.method}{a.tag}] images {lo}-{hi - 1}: {meta}")
    R.log(f"[{a.method}{a.tag}] finished")


if __name__ == "__main__":
    main()
