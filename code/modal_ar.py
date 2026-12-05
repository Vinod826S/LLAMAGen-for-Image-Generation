"""
modal_ar.py -- large-N plain-AR generation + ImageNet FID evaluation on Modal (A100).

One-time setup (in the Codes folder, same conda env):
    modal run modal_ar.py --step prepare                 # downloads checkpoints + ImageNet reference batch to a Volume
    modal volume put llamagen-report outputs/report_smoke/refs/tokens.pt /refs/tokens.pt

Generate (runs the 4 methods in parallel on 4 A100s; keeps running if your laptop sleeps):
    modal run --detach modal_ar.py --step gen --n 10000

Calibration-size sweep (GPTQ overfitting test, ~45 min on one A100, ~$2):
    modal run --detach modal_ar.py --step calib
    modal volume get llamagen-report /calib_sweep ./outputs/calib_sweep

Evaluate (ImageNet FID/sFID/IS/precision/recall + "metric vs number of images" curves + ViT accuracy):
    modal run modal_ar.py --step eval
    modal volume get llamagen-report /metrics ./outputs/modal_metrics

Large sets use class i % 1000 for image i, so every 1,000 images cover all ImageNet classes once.
"""
import os
import modal

APP_DIR = os.path.dirname(os.path.abspath(__file__))
app = modal.App("llamagen-report")
vol = modal.Volume.from_name("llamagen-report", create_if_missing=True)

REF_URL = "https://openaipublic.blob.core.windows.net/diffusion/jul-2021/ref_batches/imagenet/256/VIRTUAL_imagenet256_labeled.npz"
INC_URL = "https://openaipublic.blob.core.windows.net/diffusion/jul-2021/ref_batches/classify_image_graph_def.pb"
METHODS = ["xxl_bf16", "gptb_bf16", "xxl_awq4", "xxl_gptq4"]

torch_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install("torch==2.5.1", "torchvision==0.20.1", "numpy<2", "huggingface_hub", "scipy", "tqdm", "pillow")
    .run_commands("git clone https://github.com/FoundationVision/LlamaGen /root/LlamaGen")
    .env({"LLAMAGEN_REPO": "/root/LlamaGen", "LLAMAGEN_CKPT": "/vol/ckpt", "LLAMAGEN_DTYPE": "bf16"})
    .add_local_file(os.path.join(APP_DIR, "report_lib.py"), "/root/report_lib.py")
    .add_local_file(os.path.join(APP_DIR, "calib_sweep.py"), "/root/calib_sweep.py")
)

tf_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install("tensorflow[and-cuda]==2.16.2", "numpy<2", "scipy", "requests", "tqdm")
    .run_commands("git clone https://github.com/FoundationVision/LlamaGen /root/LlamaGen")
)


@app.function(image=torch_image, volumes={"/vol": vol}, timeout=3 * 3600)
def prepare():
    import urllib.request
    from huggingface_hub import hf_hub_download
    os.makedirs("/vol/ckpt", exist_ok=True)
    for f in ["c2i_XXL_384.pt", "c2i_B_384.pt", "vq_ds16_c2i.pt"]:
        if not os.path.exists(f"/vol/ckpt/{f}"):
            print("downloading", f, flush=True)
            hf_hub_download("FoundationVision/LlamaGen", f, local_dir="/vol/ckpt")
    os.makedirs("/vol/eval", exist_ok=True)
    for url in (REF_URL, INC_URL):
        dst = os.path.join("/vol/eval", url.split("/")[-1])
        if not os.path.exists(dst):
            print("downloading", url, flush=True)
            urllib.request.urlretrieve(url, dst + ".tmp")
            os.replace(dst + ".tmp", dst)
    vol.commit()
    print("prepare done:", os.listdir("/vol/ckpt"), os.listdir("/vol/eval"))


@app.function(image=torch_image, gpu="A100-40GB", volumes={"/vol": vol}, timeout=24 * 3600)
def gen_ar(method: str, n: int = 10000, batch: int = 32, shard: int = 1000):
    import sys, time, json
    import numpy as np
    import torch
    sys.path.insert(0, "/root")
    import report_lib as R
    odir = f"/vol/samples/{method}"
    os.makedirs(odir, exist_ok=True)
    R.set_out_root(odir)
    vq = R.load_vq()
    if method == "gptb_bf16":
        model = R.load_draft()
    elif method == "xxl_bf16":
        model = R.load_target()
    elif method in ("xxl_awq4", "xxl_gptq4"):
        sets = torch.load("/vol/refs/tokens.pt", map_location="cpu")
        torch.manual_seed(0)
        model = R.load_target()
        R.quantize_model(model, "awq" if "awq" in method else "gptq", 4, "full", sets["calib"], sets["holdout"])
    else:
        raise ValueError(method)
    for k in range((n + shard - 1) // shard):
        path = os.path.join(odir, f"shard_{k:03d}.npz")
        if os.path.exists(path):
            continue
        lo, hi = k * shard, min((k + 1) * shard, n)
        imgs = []
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for b in range(lo, hi, batch):
            idx = list(range(b, min(b + batch, hi)))
            toks = R.ar_generate(model, [i % 1000 for i in idx], 30000 + b)
            for c0 in range(0, len(idx), 8):
                imgs.append(R.decode_uint8_256(vq, toks[c0:c0 + 8]))
        dt = time.perf_counter() - t0
        tmp = path + ".tmp.npz"
        np.savez_compressed(tmp, imgs=np.concatenate(imgs), classes=np.array([i % 1000 for i in range(lo, hi)]))
        os.replace(tmp, path)
        meta = dict(n=hi - lo, time_s=dt, s_per_img=dt / (hi - lo), batch=batch,
                    gpu=torch.cuda.get_device_name(0), peak_gb=torch.cuda.max_memory_allocated() / 1e9,
                    weight_gb=R.weight_gb(model))
        json.dump(meta, open(path.replace(".npz", ".json"), "w"))
        vol.commit()
        R.log(f"[{method}] shard {k}: {meta}")


def _load_samples(method):
    import glob
    import numpy as np
    files = sorted(glob.glob(f"/vol/samples/{method}/shard_*.npz"))
    files = [f for f in files if ".tmp" not in f]
    imgs = np.concatenate([np.load(f)["imgs"] for f in files])
    classes = np.concatenate([np.load(f)["classes"] for f in files])
    return imgs, classes


NS = [20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000]


@app.function(image=tf_image, gpu="T4", volumes={"/vol": vol}, timeout=4 * 3600, memory=32768, cpu=4)
def eval_adm(method: str):
    import sys, json
    import numpy as np
    sys.path.insert(0, "/root/LlamaGen/evaluations/c2i")
    os.chdir("/vol/eval")                      # evaluator looks for classify_image_graph_def.pb in cwd
    import tensorflow.compat.v1 as tf
    import evaluator as E
    imgs, classes = _load_samples(method)
    sample_path = f"/tmp/{method}.npz"
    np.savez(sample_path, arr_0=imgs)
    config = tf.ConfigProto(allow_soft_placement=True)
    config.gpu_options.allow_growth = True
    ev = E.Evaluator(tf.Session(config=config))
    ev.warmup()
    ref = "/vol/eval/VIRTUAL_imagenet256_labeled.npz"
    ref_acts = ev.read_activations(ref)
    ref_stats, ref_sp = ev.read_statistics(ref, ref_acts)
    acts = ev.read_activations(sample_path)
    st, st_sp = ev.read_statistics(sample_path, acts)
    prec, rec = ev.compute_prec_recall(ref_acts[0], acts[0])
    full = dict(n=int(len(imgs)), IS=float(ev.compute_inception_score(acts[0])),
                FID=float(st.frechet_distance(ref_stats)), sFID=float(st_sp.frechet_distance(ref_sp)),
                precision=float(prec), recall=float(rec))
    print(method, full, flush=True)
    pool = acts[0]
    rng = np.random.default_rng(0)
    curves = {}
    for N in NS:
        if N > len(imgs):
            break
        reps = 1 if N == len(imgs) else (20 if N <= 1000 else 5)
        fids, iss = [], []
        for _ in range(reps):
            sel = np.arange(N) if N == len(imgs) else rng.choice(len(imgs), N, replace=False)
            try:
                fids.append(float(ev.compute_statistics(pool[sel]).frechet_distance(ref_stats)))
            except Exception as e:  # tiny N: covariance is rank-deficient
                print("FID failed at N", N, e)
            iss.append(float(ev.compute_inception_score(pool[sel])))
        curves[N] = dict(reps=reps, fid_mean=float(np.mean(fids)) if fids else None,
                         fid_std=float(np.std(fids)) if fids else None,
                         is_mean=float(np.mean(iss)), is_std=float(np.std(iss)))
        print(method, N, curves[N], flush=True)
    os.makedirs("/vol/metrics", exist_ok=True)
    np.save(f"/vol/metrics/{method}_pool.npy", pool.astype(np.float16))
    json.dump(dict(method=method, full=full, curves=curves), open(f"/vol/metrics/{method}_adm.json", "w"), indent=1)
    vol.commit()
    return full


@app.function(image=torch_image, gpu="T4", volumes={"/vol": vol}, timeout=2 * 3600, memory=16384, cpu=4)
def eval_cls(method: str):
    """ImageNet top-1/top-5 of a pretrained ViT-B/16 on the generated images (class consistency)."""
    import json
    import numpy as np
    import torch
    from torchvision.models import vit_b_16, ViT_B_16_Weights
    imgs, classes = _load_samples(method)
    w = ViT_B_16_Weights.DEFAULT
    clf = vit_b_16(weights=w).cuda().eval().half()
    prep = w.transforms()
    preds = []
    with torch.no_grad():
        for i in range(0, len(imgs), 128):
            x = torch.from_numpy(imgs[i:i + 128]).permute(0, 3, 1, 2)
            x = torch.stack([prep(im) for im in x]).cuda().half()
            preds.append(clf(x).topk(5, -1).indices.cpu().numpy())
    preds = np.concatenate(preds)
    hit1 = preds[:, 0] == classes
    hit5 = (preds == classes[:, None]).any(1)
    rng = np.random.default_rng(0)
    curves = {}
    for N in NS:
        if N > len(imgs):
            break
        reps = 1 if N == len(imgs) else 200
        t1 = [hit1[np.arange(N) if reps == 1 else rng.choice(len(imgs), N, replace=False)].mean() for _ in range(reps)]
        curves[N] = dict(reps=reps, top1_mean=float(np.mean(t1)) * 100, top1_std=float(np.std(t1)) * 100)
    out = dict(method=method, n=int(len(imgs)), top1=float(hit1.mean()) * 100, top5=float(hit5.mean()) * 100,
               curves=curves)
    os.makedirs("/vol/metrics", exist_ok=True)
    json.dump(out, open(f"/vol/metrics/{method}_cls.json", "w"), indent=1)
    np.save(f"/vol/metrics/{method}_top5.npy", preds)
    vol.commit()
    print(out, flush=True)
    return out


@app.function(image=torch_image, gpu="A100-40GB", volumes={"/vol": vol}, timeout=6 * 3600)
def calib():
    """GPTQ/AWQ calibration-size sweep (overfitting test). Results -> /vol/calib_sweep/*.json"""
    import sys, threading
    sys.path.insert(0, "/root")
    import calib_sweep
    stop = threading.Event()

    def committer():          # persist partial results every 5 minutes
        while not stop.wait(300):
            vol.commit()
    threading.Thread(target=committer, daemon=True).start()
    calib_sweep.run("/vol/calib_sweep")
    stop.set()
    vol.commit()


@app.function(image=tf_image, gpu="T4", volumes={"/vol": vol}, timeout=2 * 3600, memory=32768, cpu=4)
def eval_matched(methods: str, n: int = 1000):
    """Class-matched comparison: ImageNet FID/IS/precision/recall on the FIRST n images of each method
    (image i has class i % 1000, so n=1000 covers every class once), from saved Inception pool features."""
    import sys, json
    import numpy as np
    sys.path.insert(0, "/root/LlamaGen/evaluations/c2i")
    os.chdir("/vol/eval")
    import tensorflow.compat.v1 as tf
    import evaluator as E
    config = tf.ConfigProto(allow_soft_placement=True)
    config.gpu_options.allow_growth = True
    ev = E.Evaluator(tf.Session(config=config))
    ev.warmup()
    ref = "/vol/eval/VIRTUAL_imagenet256_labeled.npz"
    ref_acts = ev.read_activations(ref)
    ref_stats, _ = ev.read_statistics(ref, ref_acts)
    out = {}
    for m in methods.split(","):
        pool = np.load(f"/vol/metrics/{m}_pool.npy").astype(np.float32)[:n]
        prec, rec = ev.compute_prec_recall(ref_acts[0], pool)
        out[m] = dict(n=int(len(pool)), FID=float(ev.compute_statistics(pool).frechet_distance(ref_stats)),
                      IS=float(ev.compute_inception_score(pool)), precision=float(prec), recall=float(rec))
        print(m, out[m], flush=True)
    os.makedirs("/vol/metrics", exist_ok=True)
    json.dump(out, open(f"/vol/metrics/matched_first{n}.json", "w"), indent=1)
    vol.commit()
    return out


@app.local_entrypoint()
def main(step: str = "gen", methods: str = ",".join(METHODS), n: int = 10000):
    ms = [m.strip() for m in methods.split(",") if m.strip()]
    if step == "prepare":
        prepare.remote()
    elif step == "gen":
        calls = [gen_ar.spawn(m, n, 64 if m.startswith("gptb") else 32) for m in ms]
        for c in calls:
            c.get()
    elif step == "calib":
        calib.remote()
    elif step == "matched":
        print(eval_matched.remote(",".join(ms), n))
    elif step == "eval":
        calls = [eval_adm.spawn(m) for m in ms] + [eval_cls.spawn(m) for m in ms]
        for c in calls:
            print(c.get())
    else:
        raise ValueError(step)
