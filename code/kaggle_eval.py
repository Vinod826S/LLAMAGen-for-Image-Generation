"""
kaggle_eval.py -- class-matched ImageNet evaluation of several sample folders (same evaluator as modal_ar.py).

Only images whose index is present in EVERY folder are used, so all methods are compared on exactly the same
classes and the same number of images.

  python kaggle_eval.py --stage cls --samples samples --methods a,b,c --out metrics     (ViT-B/16 top-1/top-5, torch)
  python kaggle_eval.py --stage adm --samples samples --methods a,b,c --out metrics \
         --evaldir /tmp/eval --repo /tmp/LlamaGen                                       (FID/sFID/IS/prec/recall, TF)
"""
import argparse, os, json, glob
import numpy as np

REF_URL = "https://openaipublic.blob.core.windows.net/diffusion/jul-2021/ref_batches/imagenet/256/VIRTUAL_imagenet256_labeled.npz"
INC_URL = "https://openaipublic.blob.core.windows.net/diffusion/jul-2021/ref_batches/classify_image_graph_def.pb"


def load_set(folder):
    """-> dict index -> (img uint8 [256,256,3], class)."""
    out = {}
    for f in sorted(glob.glob(os.path.join(folder, "shard_*.npz"))):
        if ".tmp" in f:
            continue
        z = np.load(f)
        imgs, cls = z["imgs"], z["classes"]
        if "index" in z:                                   # ar_worker shards
            idx = z["index"]
        else:                                              # spec_worker shards: order of stats_XXXXX.json
            st = json.load(open(f.replace("shard_", "stats_").replace(".npz", ".json")))
            idx = np.array([s["index"] for s in st])
        for j, i in enumerate(idx):
            out[int(i)] = (imgs[j], int(cls[j]))
    return out


def matched(samples, methods):
    sets = {m: load_set(os.path.join(samples, m)) for m in methods}
    common = sorted(set.intersection(*[set(s) for s in sets.values()]))
    print("images per method:", {m: len(s) for m, s in sets.items()}, "| common:", len(common), flush=True)
    return sets, common


def stage_cls(a, methods):
    import torch
    from torchvision.models import vit_b_16, ViT_B_16_Weights
    sets, common = matched(a.samples, methods)
    w = ViT_B_16_Weights.DEFAULT
    clf = vit_b_16(weights=w).cuda().eval().half()
    prep = w.transforms()
    res = {}
    for m in methods:
        imgs = np.stack([sets[m][i][0] for i in common])
        classes = np.array([sets[m][i][1] for i in common])
        preds = []
        with torch.no_grad():
            for i in range(0, len(imgs), 128):
                x = torch.from_numpy(imgs[i:i + 128]).permute(0, 3, 1, 2)
                x = torch.stack([prep(im) for im in x]).cuda().half()
                preds.append(clf(x).topk(5, -1).indices.cpu().numpy())
        preds = np.concatenate(preds)
        res[m] = dict(n=len(common), top1=float((preds[:, 0] == classes).mean() * 100),
                      top5=float((preds == classes[:, None]).any(1).mean() * 100))
        print(m, res[m], flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "cls_matched.json"), "w"), indent=1)


def stage_adm(a, methods):
    import sys, urllib.request
    os.makedirs(a.evaldir, exist_ok=True)
    for url in (REF_URL, INC_URL):
        dst = os.path.join(a.evaldir, url.split("/")[-1])
        if not os.path.exists(dst):
            print("downloading", url, flush=True)
            urllib.request.urlretrieve(url, dst + ".tmp")
            os.replace(dst + ".tmp", dst)
    sys.path.insert(0, os.path.join(a.repo, "evaluations", "c2i"))
    os.chdir(a.evaldir)
    import tensorflow.compat.v1 as tf
    import evaluator as E
    sets, common = matched(a.samples, methods)
    config = tf.ConfigProto(allow_soft_placement=True)
    config.gpu_options.allow_growth = True
    ev = E.Evaluator(tf.Session(config=config))
    ev.warmup()
    ref = os.path.join(a.evaldir, "VIRTUAL_imagenet256_labeled.npz")
    ref_acts = ev.read_activations(ref)
    ref_stats, ref_sp = ev.read_statistics(ref, ref_acts)
    res = {}
    os.makedirs(a.out, exist_ok=True)
    for m in methods:
        sp = f"/tmp/{m}.npz"
        np.savez(sp, arr_0=np.stack([sets[m][i][0] for i in common]))
        acts = ev.read_activations(sp)
        st, st_sp = ev.read_statistics(sp, acts)
        prec, rec = ev.compute_prec_recall(ref_acts[0], acts[0])
        res[m] = dict(n=len(common), FID=float(st.frechet_distance(ref_stats)),
                      sFID=float(st_sp.frechet_distance(ref_sp)), IS=float(ev.compute_inception_score(acts[0])),
                      precision=float(prec), recall=float(rec))
        np.save(os.path.join(a.out, f"{m}_pool.npy"), acts[0].astype(np.float16))
        print(m, res[m], flush=True)
        json.dump(res, open(os.path.join(a.out, "adm_matched.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["cls", "adm"], required=True)
    ap.add_argument("--samples", default="samples")
    ap.add_argument("--methods", required=True)
    ap.add_argument("--out", default="metrics")
    ap.add_argument("--evaldir", default="/tmp/eval")
    ap.add_argument("--repo", default="/tmp/LlamaGen")
    a = ap.parse_args()
    ms = [m for m in a.methods.split(",") if m]
    (stage_cls if a.stage == "cls" else stage_adm)(a, ms)
