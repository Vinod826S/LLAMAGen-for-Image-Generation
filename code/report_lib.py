"""
report_lib.py -- shared code for the STATS 425 end-of-term report experiments.

Everything here re-implements (and generalises) the code in "LLAMAGen_First Code.ipynb":
  * model loading (LlamaGen GPT-B 111M drafter, GPT-XXL 1.4B judge, VQ-16 tokenizer)
  * weight-only quantisation: RTN, AWQ, GPTQ at 3 or 4 bits, group size 128
  * three calibration sources (prefix64 / random512 / full) + a held-out set
  * teacher-forced, CFG-guided next-token distributions
  * fidelity metrics: KL, latent (neighbourhood) KL, TV, top-1 (exact / latent), NLL
  * predicted speculative-decoding acceptance (exact and LANTERN) and the exact
    one-step output distortion of LANTERN
  * speculative decoding with LANTERN relaxation (same algorithm as the notebook)
"""
import os, sys, json, math, time, gc
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
# paths / precision can be overridden for cloud runs (Modal, Kaggle)
REPO_DIR = os.environ.get("LLAMAGEN_REPO", os.path.abspath(os.path.join(HERE, "..", "Cloned Github")))
CKPT_DIR = os.environ.get("LLAMAGEN_CKPT", os.path.join(HERE, "pretrained_models"))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from tokenizer.tokenizer_image.vq_model import VQ_models          # noqa: E402
from autoregressive.models.gpt import GPT_models                  # noqa: E402
from autoregressive.models.generate import generate               # noqa: E402

DEVICE = torch.device("cuda")
DTYPE = {"fp16": torch.float16, "fp32": torch.float32}.get(os.environ.get("LLAMAGEN_DTYPE", "bf16"), torch.bfloat16)
LATENT = 24
T_IMG = LATENT * LATENT      # 576 tokens per 384x384 image
V = 16384                    # codebook size
CB_DIM = 8
NULL_CLASS = 1000
CFG = float(os.environ.get("LLAMAGEN_CFG", "4.0"))   # guidance scale (override for CFG experiments)
TARGET_ARCH, TARGET_CKPT = "GPT-XXL", "c2i_XXL_384.pt"
DRAFT_ARCH, DRAFT_CKPT = "GPT-B", "c2i_B_384.pt"
VQ_CKPT = "vq_ds16_c2i.pt"

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# --------------------------------------------------------------------------------------
# logging / io
# --------------------------------------------------------------------------------------
OUT_ROOT = os.path.join(HERE, "outputs", "report")


def set_out_root(path):
    global OUT_ROOT
    OUT_ROOT = path
    os.makedirs(OUT_ROOT, exist_ok=True)


def out_path(*parts):
    p = os.path.join(OUT_ROOT, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def log(*args):
    s = time.strftime("%Y-%m-%d %H:%M:%S  ") + " ".join(str(a) for a in args)
    print(s, flush=True)
    with open(out_path("log.txt"), "a", encoding="utf-8") as f:
        f.write(s + "\n")


def _to_py(o):
    if isinstance(o, dict):
        return {str(k): _to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_to_py(v) for v in o]
    if isinstance(o, torch.Tensor):
        return _to_py(o.detach().cpu().tolist())
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


def save_json(obj, *parts):
    p = out_path(*parts)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_to_py(obj), f, indent=1)
    os.replace(tmp, p)
    return p


def load_json(*parts):
    p = os.path.join(OUT_ROOT, *parts)
    if not os.path.exists(p):
        return None
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def exists(*parts):
    return os.path.exists(os.path.join(OUT_ROOT, *parts))


def free():
    gc.collect()
    torch.cuda.empty_cache()


def sync():
    torch.cuda.synchronize()


# --------------------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------------------
def load_vq():
    vq = VQ_models["VQ-16"](codebook_size=V, codebook_embed_dim=CB_DIM).to(DEVICE).eval()
    ck = torch.load(os.path.join(CKPT_DIR, VQ_CKPT), map_location="cpu", weights_only=False)
    vq.load_state_dict(ck["model"])
    del ck
    free()
    return vq


def load_gpt(arch, ckpt_name):
    m = GPT_models[arch](vocab_size=V, block_size=T_IMG, num_classes=1000,
                         cls_token_num=1, model_type="c2i").to(device=DEVICE, dtype=DTYPE).eval()
    ck = torch.load(os.path.join(CKPT_DIR, ckpt_name), map_location="cpu", weights_only=False)
    if "model" in ck:
        sd = ck["model"]
    elif "ema" in ck:
        sd = ck["ema"]
    else:
        sd = ck
    sd = {k.replace("module.", "").replace("_orig_mod.", ""): v for k, v in sd.items()}
    sd.pop("freqs_cis", None)
    m.load_state_dict(sd, strict=True)
    del ck, sd
    free()
    return m


def load_target():
    return load_gpt(TARGET_ARCH, TARGET_CKPT)


def load_draft():
    return load_gpt(DRAFT_ARCH, DRAFT_CKPT)


def disable_kv(model):
    for layer in model.layers:
        layer.attention.kv_cache = None


def weight_gb(model):
    tot = sum(p.numel() * p.element_size() for p in model.parameters())
    for n, b in model.named_buffers():
        if "kv_cache" in n or "k_cache" in n or "v_cache" in n or "causal_mask" in n:
            continue
        tot += b.numel() * b.element_size()
    return tot / 1e9


# --------------------------------------------------------------------------------------
# codebook neighbours (computed in the l2-normalised space the VQ decoder uses)
# --------------------------------------------------------------------------------------
@torch.no_grad()
def build_neighbors(vq, K=256, chunk=1024):
    emb = vq.quantize.embedding.weight.detach().float()
    if getattr(vq.quantize, "l2_norm", False):
        emb = F.normalize(emb, p=2, dim=-1)
    nbr = torch.empty((V, K), dtype=torch.long, device=emb.device)
    for s in range(0, V, chunk):
        d = torch.cdist(emb[s:s + chunk], emb, p=2)
        nbr[s:s + chunk] = torch.topk(d, k=K, largest=False, dim=-1).indices   # sorted, self first
    # make sure each token is its own first neighbour (numerical ties)
    ar = torch.arange(V, device=nbr.device)
    has_self = (nbr == ar[:, None]).any(1)
    nbr[~has_self, -1] = ar[~has_self]
    return nbr


class NeighborOps:
    """Sparse operators for neighbourhood pooling / smoothing with K nearest codes.

    pool(P)[x]   = sum_{y in N_K(x)} P[y]          (LANTERN's aggregated target mass)
    smooth(P)[x] = sum_{y : x in N_K(y)} P[y] / K   (each code spreads its mass over its K neighbours;
                                                      a stochastic map, so KL(smooth P || smooth Q) <= KL(P||Q))
    """
    def __init__(self, nbr, K):
        self.K = K
        n = nbr[:, :K]
        rows = torch.arange(V, device=n.device).repeat_interleave(K)
        cols = n.reshape(-1)
        ones = torch.ones(rows.numel(), device=n.device, dtype=torch.float32)
        self.M = torch.sparse_coo_tensor(torch.stack([rows, cols]), ones, (V, V)).coalesce()      # M[x, y] = 1 if y in N(x)
        self.AT = torch.sparse_coo_tensor(torch.stack([cols, rows]), ones / K, (V, V)).coalesce()  # AT[x, y] = 1/K if x in N(y)
        self.nbr = n

    def pool(self, P):       # P [T, V] -> [T, V]
        return torch.sparse.mm(self.M, P.t().contiguous()).t()

    def smooth(self, P):
        return torch.sparse.mm(self.AT, P.t().contiguous()).t()


# --------------------------------------------------------------------------------------
# decoding / images
# --------------------------------------------------------------------------------------
@torch.no_grad()
def decode_uint8_256(vq, tokens):
    """tokens [B, 576] -> uint8 NHWC [B, 256, 256, 3] numpy, bicubic-resized as in LlamaGen's FID protocol"""
    img = vq.decode_code(tokens.to(DEVICE).long(), [tokens.shape[0], CB_DIM, LATENT, LATENT])
    img = F.interpolate(img.float(), size=(256, 256), mode="bicubic")
    return torch.clamp(127.5 * img + 128.0, 0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()


@torch.no_grad()
def decode_uint8(vq, tokens):
    """tokens [B, 576] -> uint8 [B, 3, 384, 384] on CPU"""
    out = []
    for i in range(tokens.shape[0]):
        img = vq.decode_code(tokens[i:i + 1].to(DEVICE).long(), [1, CB_DIM, LATENT, LATENT])
        out.append(torch.clamp(127.5 * img + 128.0, 0, 255).to(torch.uint8).cpu())
    return torch.cat(out, 0)


# --------------------------------------------------------------------------------------
# teacher-forced CFG distributions
# --------------------------------------------------------------------------------------
@torch.no_grad()
def tf_logits(model, cls_id, tokens, npos=T_IMG):
    """Teacher-forced logits for one image sequence, cond and uncond rows.
    tokens: [576] long. Returns (cond, uncond) float32 [npos, V]; row j predicts tokens[j]."""
    disable_kv(model)
    tokens = tokens.to(DEVICE).long()
    idx = tokens[:npos - 1].unsqueeze(0).repeat(2, 1)
    cond = torch.tensor([int(cls_id), NULL_CLASS], device=DEVICE)
    pos = torch.arange(npos, device=DEVICE)
    logits, _ = model(idx=idx, cond_idx=cond, input_pos=pos, mask=None)
    return logits[0].float(), logits[1].float()


def guided(c, u, s=CFG):
    return u + s * (c - u)


# --------------------------------------------------------------------------------------
# metrics between two next-token distributions
# --------------------------------------------------------------------------------------
def kl_rows(P, logP, logQ):
    return (P * (logP - logQ)).sum(-1)


def safe_log(P):
    return torch.log(P.clamp_min(1e-30))


@torch.no_grad()
def lantern_accept(P, Q, pooled, delta, return_out=False):
    """Q drafts, P verifies. Returns per-row acceptance prob and one-step TV(output, P).
    pooled = pool_K(P). delta=0 or K=1 recovers exact speculative sampling (TV = 0)."""
    pe = torch.minimum(pooled, P + delta)
    A = torch.minimum(Q, pe)                       # accepted mass per token
    alpha = A.sum(-1)
    res = (P - Q).clamp_min(0)
    rs = res.sum(-1, keepdim=True)
    r = torch.where(rs > 1e-8, res / rs.clamp_min(1e-12), P)
    out = A + (1 - alpha).unsqueeze(-1) * r
    tv = 0.5 * (out - P).abs().sum(-1)
    if return_out:
        return alpha, tv, out
    return alpha, tv


def expected_tokens_per_call(alpha, gamma=4):
    a = min(max(float(alpha), 0.0), 0.999999)
    return (1 - a ** (gamma + 1)) / (1 - a)


# --------------------------------------------------------------------------------------
# weight-only quantisation
# --------------------------------------------------------------------------------------
class PackedLinear(nn.Module):
    """W{3,4}A16 linear layer. Integer codes (<=4 bits) packed two per byte.
    3-bit codes are stored in 4-bit containers (fidelity is 3-bit, memory is 4-bit)."""
    def __init__(self, Q, scales, zeros, bias, in_f, out_f, gs, bits, inv_channel_scale=None):
        super().__init__()
        self.in_features, self.out_features, self.group_size, self.bits = in_f, out_f, gs, bits
        self.n_groups = in_f // gs
        self.register_buffer("qweight", (Q[:, 0::2] | (Q[:, 1::2] << 4)).contiguous())
        self.register_buffer("scales", scales.reshape(out_f, self.n_groups, 1).to(DTYPE).contiguous())
        self.register_buffer("zeros", zeros.reshape(out_f, self.n_groups, 1).to(torch.uint8).contiguous())
        if inv_channel_scale is not None:
            self.register_buffer("inv_channel_scale", inv_channel_scale.to(DTYPE).contiguous())
        else:
            self.inv_channel_scale = None
        if bias is not None:
            self.register_buffer("bias", bias.detach().to(DTYPE).clone())
        else:
            self.bias = None

    def dequant(self, dtype):
        low = (self.qweight & 0x0F).to(dtype)
        high = (self.qweight >> 4).to(dtype)
        w = torch.stack((low, high), -1).reshape(self.out_features, self.n_groups, self.group_size)
        w = (w - self.zeros.to(dtype)) * self.scales.to(dtype)
        return w.reshape(self.out_features, self.in_features)

    def forward(self, x):
        if self.inv_channel_scale is not None:
            x = x * self.inv_channel_scale.to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, self.dequant(x.dtype), b)


def _group_params(Wg, maxq):
    """Wg [out, ng, gs] -> scale, zero [out, ng, 1] (asymmetric, zero representable)."""
    xmin = Wg.amin(-1, keepdim=True).clamp(max=0)
    xmax = Wg.amax(-1, keepdim=True).clamp(min=0)
    scale = ((xmax - xmin) / maxq).clamp(min=1e-8)
    zero = torch.round(-xmin / scale).clamp(0, maxq)
    return scale, zero


@torch.no_grad()
def quant_rtn(W, bits, gs):
    out_f, in_f = W.shape
    maxq = 2 ** bits - 1
    Wg = W.reshape(out_f, in_f // gs, gs)
    scale, zero = _group_params(Wg, maxq)
    Q = torch.clamp(torch.round(Wg / scale) + zero, 0, maxq)
    What = ((Q - zero) * scale).reshape(out_f, in_f)
    return Q.reshape(out_f, in_f).to(torch.uint8), scale, zero, What


@torch.no_grad()
def quant_awq(W, X, act_mean, bits, gs, n_grid=20):
    """Activation-aware per-input-channel scaling (grid search over alpha), then RTN.
    Returns Q, scale, zero, W_eff (effective dequantised weight), inv_channel_scale, alpha."""
    y_ref = X @ W.t()
    best = (float("inf"), None, 0.0)
    for i in range(n_grid + 1):
        alpha = i / n_grid
        if alpha == 0.0:
            s = torch.ones_like(act_mean)
        else:
            s = act_mean.pow(alpha).clamp(min=1e-4)
            s = s / torch.sqrt(s.max() * s.min()).clamp(min=1e-4)
        _, _, _, What = quant_rtn(W * s.unsqueeze(0), bits, gs)
        loss = (y_ref - (X / s.unsqueeze(0)) @ What.t()).pow(2).mean().item()
        if loss < best[0]:
            best = (loss, s, alpha)
    s = best[1]
    Q, scale, zero, What = quant_rtn(W * s.unsqueeze(0), bits, gs)
    W_eff = What / s.unsqueeze(0)
    return Q, scale, zero, W_eff, 1.0 / s, best[2]


@torch.no_grad()
def quant_gptq(W, H, bits, gs, blocksize=128, percdamp=0.01, act_order=False):
    """GPTQ (Frantar et al., 2023). act_order=False: canonical left-to-right with group parameters
    computed on the error-updated weights. act_order=True: descending diag(H) order with static
    groups (the variant used in the notebook's GPTQ-vs-AWQ comparison)."""
    W = W.clone().float()
    out_f, in_f = W.shape
    maxq = 2 ** bits - 1
    ng = in_f // gs
    H = H.clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0

    g_of_col = torch.arange(in_f, device=W.device) // gs
    scales = torch.zeros(out_f, ng, device=W.device)
    zeros = torch.zeros(out_f, ng, device=W.device)
    perm = inv = None
    if act_order:
        s0, z0 = _group_params(W.reshape(out_f, ng, gs), maxq)
        scales, zeros = s0.squeeze(-1), z0.squeeze(-1)
        perm = torch.argsort(torch.diag(H), descending=True)
        W, H = W[:, perm], H[perm][:, perm]
        g_of_col = g_of_col[perm]
        inv = torch.argsort(perm)

    di = torch.arange(in_f, device=W.device)
    damp = percdamp * torch.mean(torch.diag(H)).clamp(min=1e-8)
    H[di, di] += damp
    Hinv = None
    for mult in (0.0, 1.0, 10.0, 100.0):
        if mult > 0:
            H[di, di] += damp * mult
        try:
            L = torch.linalg.cholesky(H)
            Hi = torch.cholesky_inverse(L)
            Hi = 0.5 * (Hi + Hi.t())
            Hinv = torch.linalg.cholesky(Hi, upper=True)
            break
        except RuntimeError:
            continue
    if Hinv is None:
        Hinv = torch.eye(in_f, device=W.device)

    Q = torch.zeros(out_f, in_f, dtype=torch.uint8, device=W.device)
    for i1 in range(0, in_f, blocksize):
        i2 = min(i1 + blocksize, in_f)
        cnt = i2 - i1
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros(out_f, cnt, dtype=torch.uint8, device=W.device)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for j in range(cnt):
            col = i1 + j
            if not act_order and col % gs == 0:
                end = min(j + gs, cnt)
                s_, z_ = _group_params(W1[:, j:end].unsqueeze(1), maxq)
                scales[:, col // gs] = s_.reshape(-1)
                zeros[:, col // gs] = z_.reshape(-1)
            g = g_of_col[col]
            s, z = scales[:, g], zeros[:, g]
            w = W1[:, j]
            q = torch.clamp(torch.round(w / s) + z, 0, maxq)
            Q1[:, j] = q.to(torch.uint8)
            err = (w - (q - z) * s) / Hinv1[j, j].clamp(min=1e-8)
            Err1[:, j] = err
            if j + 1 < cnt:
                W1[:, j + 1:] -= err.unsqueeze(1) * Hinv1[j, j + 1:].unsqueeze(0)
        Q[:, i1:i2] = Q1
        if i2 < in_f:
            W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    if act_order:
        Q = Q[:, inv]
    scale3, zero3 = scales.unsqueeze(-1), zeros.unsqueeze(-1)
    What = ((Q.float().reshape(out_f, ng, gs) - zero3) * scale3).reshape(out_f, in_f)
    return Q, scale3, zero3, What


# --------------------------------------------------------------------------------------
# calibration capture (sequential, 4 transformer blocks at a time, as in the notebook)
# --------------------------------------------------------------------------------------
class _Stop(Exception):
    pass


class _LayerState:
    def __init__(self, in_f, need_H, R=512):
        self.in_f, self.R = in_f, R
        self.H = torch.zeros(in_f, in_f, device=DEVICE, dtype=torch.float32) if need_H else None
        self.n = 0
        self.abs_sum = torch.zeros(in_f, device=DEVICE, dtype=torch.float32)
        self.res = {"calib": None, "holdout": None}
        self.keys = {"calib": None, "holdout": None}

    def add(self, x, mode):
        x = x.float()
        if mode == "calib":
            if self.H is not None:
                self.H += 2.0 * (x.t() @ x)
            self.n += x.shape[0]
            self.abs_sum += x.abs().sum(0)
        # uniform reservoir via random keys
        k = torch.rand(x.shape[0], device=x.device)
        if self.res[mode] is None:
            buf, keys = x.half(), k
        else:
            buf, keys = torch.cat([self.res[mode], x.half()]), torch.cat([self.keys[mode], k])
        if buf.shape[0] > self.R:
            keep = torch.topk(keys, self.R, largest=False).indices
            buf, keys = buf[keep], keys[keep]
        self.res[mode], self.keys[mode] = buf, keys


def make_jobs(source, calib_set):
    """calib_set: dict(classes=[...], tokens=LongTensor[n,576]).
    Returns list of (cls, tokens[576], npos, select_mask_or_None)."""
    jobs = []
    if source == "prefix64":       # == capturing the first 64 generation steps of 4 images (512 rows)
        for i in range(4):
            jobs.append((calib_set["classes"][i], calib_set["tokens"][i], 64, None))
    elif source == "random512":    # same row budget, but spread over all positions of 8 images
        g = torch.Generator().manual_seed(1234)
        for i in range(8):
            sel = torch.zeros(2 * T_IMG, dtype=torch.bool)
            sel[torch.randperm(2 * T_IMG, generator=g)[:64]] = True
            jobs.append((calib_set["classes"][i], calib_set["tokens"][i], T_IMG, sel.view(2, T_IMG)))
    elif source == "full":         # all positions of every calibration image (8 images -> 9,216 rows)
        for i in range(len(calib_set["classes"])):
            jobs.append((calib_set["classes"][i], calib_set["tokens"][i], T_IMG, None))
    elif source is None:
        pass
    else:
        raise ValueError(source)
    return jobs


@torch.no_grad()
def quantize_model(model, method, bits, source, calib_set, holdout_set, gs=128, chunk=4,
                   act_order=False, max_blocks=None):
    """In-place sequential quantisation of all Linear layers inside model.layers.
    Returns per-layer stats (calibration and held-out output MSE, AWQ alpha)."""
    disable_kv(model)
    jobs = make_jobs(source, calib_set) if method != "rtn" else make_jobs("random512", calib_set)
    hjobs = [(holdout_set["classes"][i], holdout_set["tokens"][i], T_IMG, None)
             for i in range(len(holdout_set["classes"]))]
    L = len(model.layers) if max_blocks is None else min(max_blocks, len(model.layers))
    stats = []
    t0 = time.perf_counter()
    for c0 in range(0, L, chunk):
        c1 = min(c0 + chunk, L)
        targets = []
        for l in range(c0, c1):
            for name, mod in model.layers[l].named_modules():
                if isinstance(mod, nn.Linear):
                    targets.append((l, name, mod))
        states = {(l, n): _LayerState(m.in_features, need_H=(method == "gptq")) for l, n, m in targets}
        ctx = {"mode": "calib", "sel": None}

        def mk(key):
            def pre_hook(mod, inputs):
                x = inputs[0]
                if ctx["sel"] is not None:
                    x = x[ctx["sel"].to(x.device)]
                else:
                    x = x.reshape(-1, x.shape[-1])
                states[key].add(x, ctx["mode"])
            return pre_hook

        hooks = [m.register_forward_pre_hook(mk((l, n))) for l, n, m in targets]

        def stopper(mod, inp, out):
            raise _Stop()
        hooks.append(model.layers[c1 - 1].register_forward_hook(stopper))

        for mode, jl in (("calib", jobs), ("holdout", hjobs)):
            ctx["mode"] = mode
            for cls, toks, npos, sel in jl:
                ctx["sel"] = sel
                try:
                    tf_logits(model, cls, toks, npos=npos)
                except _Stop:
                    pass
        for h in hooks:
            h.remove()

        for l, name, mod in targets:
            st = states[(l, name)]
            W = mod.weight.data.float()
            Xc = st.res["calib"].float()
            Xh = st.res["holdout"].float()
            alpha = None
            inv_s = None
            if method == "rtn":
                Q, sc, z, Weff = quant_rtn(W, bits, gs)
            elif method == "awq":
                act_mean = (st.abs_sum / max(st.n, 1)).clamp(min=1e-5)
                Q, sc, z, Weff, inv_s, alpha = quant_awq(W, Xc, act_mean, bits, gs)
            elif method == "gptq":
                Hm = st.H / max(st.n, 1)
                Q, sc, z, Weff = quant_gptq(W, Hm, bits, gs, act_order=act_order)
            else:
                raise ValueError(method)

            def rel_mse(X):
                yr = X @ W.t()
                yq = X @ Weff.t()
                return ((yr - yq).pow(2).mean() / yr.pow(2).mean().clamp_min(1e-12)).item(), (yr - yq).pow(2).mean().item()
            rc, ac = rel_mse(Xc)
            rh, ah = rel_mse(Xh)
            stats.append(dict(layer=l, name=name, calib_rel_mse=rc, holdout_rel_mse=rh,
                              calib_mse=ac, holdout_mse=ah, alpha=alpha, n_calib_rows=st.n))
            q_mod = PackedLinear(Q, sc, z, mod.bias, mod.in_features, mod.out_features, gs, bits, inv_s)
            parent = model.layers[l]
            parts = name.split(".")
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1], q_mod)
            del W, Q, sc, z, Weff
        del states
        free()
        log(f"    quantised blocks {c0:02d}-{c1 - 1:02d} ({method}{bits}, {source}) "
            f"elapsed {time.perf_counter() - t0:.0f}s  VRAM {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    return stats, time.perf_counter() - t0


# --------------------------------------------------------------------------------------
# speculative decoding with optional LANTERN relaxation (notebook algorithm, + timing)
# --------------------------------------------------------------------------------------
def _probs(logits, cfg=CFG, temperature=1.0):
    c, u = logits[0], logits[1]
    return F.softmax((u + cfg * (c - u)).float() / temperature, dim=-1)


@torch.no_grad()
def speculative_generate(target, draft, class_id, nbr=None, delta=0.0, gamma=4, cfg=CFG,
                         max_new_tokens=T_IMG):
    """nbr=None or delta=0 -> exact (lossless) speculative sampling. nbr: [V, K] neighbour table."""
    max_seq = 1 + max_new_tokens + gamma + 4
    with torch.device(DEVICE):
        target.setup_caches(max_batch_size=2, max_seq_length=max_seq, dtype=DTYPE)
        draft.setup_caches(max_batch_size=2, max_seq_length=max_seq, dtype=DTYPE)
    cond = torch.tensor([int(class_id), NULL_CLASS], device=DEVICE)
    pos0 = torch.tensor([0], device=DEVICE)
    t_logits, _ = target(idx=None, cond_idx=cond, input_pos=pos0)
    draft(idx=None, cond_idx=cond, input_pos=pos0)
    first = torch.multinomial(_probs(t_logits, cfg)[0], 1).item()
    gen = [first]
    cur = 1
    drafted = accepted = 0
    target_calls, draft_calls = 1, 1
    relaxed = (nbr is not None) and (delta > 0)
    while len(gen) < max_new_tokens:
        k = min(gamma, max_new_tokens - len(gen))
        d_toks, d_probs = [], []
        last = gen[-1]
        for i in range(k):
            inp = torch.tensor([[last], [last]], device=DEVICE)
            out, _ = draft(idx=inp, cond_idx=None, input_pos=torch.tensor([cur + i], device=DEVICE))
            draft_calls += 1
            q = _probs(out, cfg)[0]
            nt = torch.multinomial(q, 1).item()
            d_toks.append(nt)
            d_probs.append(q)
            last = nt
        seq = [gen[-1]] + d_toks
        vin = torch.tensor([seq, seq], device=DEVICE)
        t_out, _ = target(idx=vin, cond_idx=None, input_pos=torch.arange(cur, cur + k + 1, device=DEVICE))
        target_calls += 1
        p = _probs(t_out, cfg)
        n_acc = 0
        for i in range(k):
            tok = d_toks[i]
            p_x = p[i, tok]
            q_x = d_probs[i][tok].clamp(min=1e-12)
            if relaxed:
                p_eff = torch.minimum(p[i, nbr[tok]].sum(), p_x + delta)
            else:
                p_eff = p_x
            if torch.rand(1, device=DEVICE) < torch.clamp(p_eff / q_x, max=1.0):
                gen.append(tok)
                n_acc += 1
            else:
                res = torch.clamp(p[i] - d_probs[i], min=0.0)
                rs = res.sum()
                corr = torch.multinomial(res / rs if rs > 1e-8 else p[i], 1).item()
                gen.append(corr)
                break
        else:
            if len(gen) < max_new_tokens:
                sinp = torch.tensor([[d_toks[-1]], [d_toks[-1]]], device=DEVICE)
                draft(idx=sinp, cond_idx=None, input_pos=torch.tensor([cur + k], device=DEVICE))
                draft_calls += 1
                gen.append(torch.multinomial(p[k], 1).item())
        drafted += k
        accepted += n_acc
        cur += n_acc + 1
    toks = torch.tensor([gen[:max_new_tokens]], device=DEVICE, dtype=torch.long)
    return toks, dict(alpha=accepted / max(drafted, 1), accepted=accepted, drafted=drafted,
                      target_calls=target_calls, draft_calls=draft_calls)


@torch.no_grad()
def ar_generate(model, classes, seed, top_k=0, cfg=None):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    c = torch.tensor(classes, device=DEVICE)
    return generate(model, c, T_IMG, cfg_scale=CFG if cfg is None else cfg, cfg_interval=-1, temperature=1.0,
                    top_k=top_k, top_p=1.0, sample_logits=True).long()
