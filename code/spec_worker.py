"""
spec_worker.py -- large-N LANTERN speculative-decoding image generation (batch 1, resumable).
Used on Kaggle (2x T4, fp16) and on the laptop (bf16).

  python spec_worker.py --method lantern_awq4 --start 0 --n 1000 --out samples --calib tokens.pt [--gpu 0]
  [--cfg 1.75 --tag _cfg1.75] [--reverse --claim_dir claims]   (two workers can share one set via claim files)

methods: lantern_bf16 (16-bit judge), lantern_awq4, lantern_gptq4 (W4 judge, full calibration),
         exact_bf16 (lossless speculative sampling, delta=0) ; drafter is always GPT-B 111M.
Image i uses class i % 1000 and seed 20000 + i (same classes as the large AR sets).
Output: <out>/<method>/shard_XXXXX.npz with imgs [k,256,256,3] uint8, classes, plus stats_XXXXX.json.
"""
import argparse, os, json, time, glob
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--out", default="samples")
    ap.add_argument("--calib", default="tokens.pt", help="refs/tokens.pt from run_experiments.py")
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--shard", type=int, default=25)
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--cfg", type=float, default=None, help="CFG scale (default: report_lib.CFG = 4.0)")
    ap.add_argument("--tag", default="", help="suffix for the output folder, e.g. _cfg1.75")
    ap.add_argument("--reverse", action="store_true", help="work from the last image backwards")
    ap.add_argument("--claim_dir", default=None,
                    help="shared folder of per-image claim files, so two GPUs can split one set")
    a = ap.parse_args()
    if a.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    if a.cfg is not None:
        os.environ["LLAMAGEN_CFG"] = str(a.cfg)

    import torch
    import report_lib as R

    odir = os.path.join(a.out, a.method + a.tag)
    os.makedirs(odir, exist_ok=True)
    R.set_out_root(odir)
    done = set()
    for p in glob.glob(os.path.join(odir, "stats_*.json")):
        for s in json.load(open(p)):
            done.add(s["index"])
    todo = [i for i in range(a.start, a.start + a.n) if i not in done]
    if a.reverse:
        todo = todo[::-1]
    if a.claim_dir:
        os.makedirs(a.claim_dir, exist_ok=True)

    def claim(i):              # atomic: only one worker gets each image
        if not a.claim_dir:
            return True
        try:
            os.close(os.open(os.path.join(a.claim_dir, str(i)), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            return True
        except FileExistsError:
            return False
    R.log(f"[{a.method}{a.tag}] {len(done)} done, {len(todo)} to go, cfg={R.CFG}, dtype={R.DTYPE}, "
          f"gpu={torch.cuda.get_device_name(0)}")
    if not todo:
        return

    sets = torch.load(a.calib, map_location="cpu")
    calib, hold = sets["calib"], sets["holdout"]
    vq = R.load_vq()
    nbr = R.build_neighbors(vq, K=a.K)
    draft = R.load_draft()
    if a.method in ("lantern_bf16", "exact_bf16"):
        target = R.load_target()
    elif a.method in ("lantern_awq4", "lantern_gptq4"):
        method = "awq" if "awq" in a.method else "gptq"
        torch.manual_seed(0)
        target = R.load_target()
        R.quantize_model(target, method, 4, "full", calib, hold)
    else:
        raise ValueError(a.method)
    delta = 0.0 if a.method.startswith("exact") else a.delta

    buf_imgs, buf_stats = [], []

    def flush():
        if not buf_imgs:
            return
        k = buf_stats[0]["index"]
        np.savez_compressed(os.path.join(odir, f"shard_{k:05d}.npz"), imgs=np.concatenate(buf_imgs),
                            classes=np.array([s["cls"] for s in buf_stats]))
        tmp = os.path.join(odir, f"stats_{k:05d}.json.tmp")
        json.dump(buf_stats, open(tmp, "w"))
        os.replace(tmp, os.path.join(odir, f"stats_{k:05d}.json"))
        buf_imgs.clear()
        buf_stats.clear()

    t_start = time.perf_counter()
    j = 0
    for i in todo:
        if not claim(i):
            continue
        c, seed = i % 1000, 20000 + i
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        R.sync()
        t0 = time.perf_counter()
        toks, st = R.speculative_generate(target, draft, c, nbr=nbr, delta=delta, gamma=4)
        R.sync()
        st.update(index=i, cls=c, seed=seed, time_s=time.perf_counter() - t0)
        buf_imgs.append(R.decode_uint8_256(vq, toks))
        buf_stats.append(st)
        if len(buf_imgs) >= a.shard:
            flush()
        j += 1
        if j % 10 == 0:
            el = time.perf_counter() - t_start
            R.log(f"[{a.method}{a.tag}] {j} images (of {len(todo)} open), {el / j:.1f}s/img, "
                  f"last alpha {st['alpha']:.3f}")
    flush()
    R.log(f"[{a.method}{a.tag}] finished, {j} images by this worker")


if __name__ == "__main__":
    main()
