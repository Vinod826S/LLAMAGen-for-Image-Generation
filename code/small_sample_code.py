"""
LLAMAGen_First_Code.py -- the original exploratory notebook (LLAMAGen_First_Code.ipynb) as a script.
Used to produce the results and figures in the class presentation: baseline LlamaGen generation, exact speculative
decoding, LANTERN, GPTQ/AWQ 4-bit quantization, FLOPs/image, and small-N FID/IS/accuracy.
Cells are separated by "# %%" markers (runnable cell by cell in VS Code / Spyder / Jupyter).
Paths at the top point to the original laptop setup; edit CODES_DIR / REPO_DIR before running.
The cleaned-up, reproducible pipeline used for the final report is in report_lib.py and run_experiments.py.
"""

# %% [markdown]
# **CUDA check for GPU use**

# %%
import torch 
torch.cuda.is_available()

# %% [markdown]
# **Laptop and Project directory specifications**

# %%
import os
import sys
import time
import torch 


CODES_DIR = r"C:\Projects\LLAMAGen - Image Gen\Codes"
REPO_DIR  = r"C:\Projects\LLAMAGen - Image Gen\Cloned Github"
CKPT_DIR  = os.path.join(CODES_DIR, "pretrained_models")
OUT_DIR   = os.path.join(CODES_DIR, "outputs")

os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
os.chdir(CODES_DIR)

if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

device = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

print("Working Dir:", os.getcwd())
print("LlamaGen Repo:", REPO_DIR)
print("GPU:", torch.cuda.get_device_name(0))
print(f"Total VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

# %% [markdown]
# **Downloading the model checkpoints**

# %%
from huggingface_hub import hf_hub_download, list_repo_files

REPO_ID = "FoundationVision/LlamaGen"
os.makedirs(CKPT_DIR, exist_ok=True)

# Inspect exact class-conditional checkpoints available
files = list_repo_files(REPO_ID)
c2i_files = [f for f in files if f.startswith(("vq_ds16", "c2i_")) and f.endswith(".pt")]
print("Available checkpoints:", c2i_files)

# Pick a matched resolution pair:
# Prefer 256x256 (fastest on 8GB VRAM); fallback to 384x384 if XL_256 isn't hosted
if "c2i_XXL_384.pt" in c2i_files and "c2i_B_384.pt" in c2i_files:
    IMAGE_SIZE = 384
    DRAFT_CKPT, DRAFT_ARCH = "c2i_B_384.pt", "GPT-B"
    TARGET_CKPT, TARGET_ARCH = "c2i_XXL_384.pt", "GPT-XXL"
elif "c2i_L_256.pt" in c2i_files and "c2i_B_256.pt" in c2i_files:
    IMAGE_SIZE = 256
    DRAFT_CKPT, DRAFT_ARCH = "c2i_B_256.pt", "GPT-B"
    TARGET_CKPT, TARGET_ARCH = "c2i_L_256.pt", "GPT-L"
else:
    IMAGE_SIZE = 384
    DRAFT_CKPT, DRAFT_ARCH = "c2i_B_384.pt", "GPT-B"
    TARGET_CKPT, TARGET_ARCH = "c2i_XL_384.pt", "GPT-XL"

VQ_CKPT = "vq_ds16_c2i.pt"
print(f"\nSelected Setup ({IMAGE_SIZE}x{IMAGE_SIZE}): Draft={DRAFT_CKPT} | Target={TARGET_CKPT}")

for fname in [VQ_CKPT, DRAFT_CKPT, TARGET_CKPT]:
    local_path = os.path.join(CKPT_DIR, fname)
    if not os.path.exists(local_path):
        print(f"Downloading {fname}...")
        hf_hub_download(repo_id=REPO_ID, filename=fname, local_dir=CKPT_DIR)
    else:
        print(f"Already exists: {fname}")

# %% [markdown]
# **Loading up the models**

# %%
import matplotlib.pyplot as plt
import numpy as np
from tokenizer.tokenizer_image.vq_model import VQ_models
from autoregressive.models.gpt import GPT_models
from autoregressive.models.generate import generate

DTYPE = torch.bfloat16
LATENT_SIZE = IMAGE_SIZE // 16
CODEBOOK_SIZE = 16384
CODEBOOK_EMBED_DIM = 8

def load_vq(ckpt_path):
    vq = VQ_models["VQ-16"](codebook_size=CODEBOOK_SIZE, codebook_embed_dim=CODEBOOK_EMBED_DIM)
    vq.to(device).eval()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    vq.load_state_dict(ckpt["model"])
    del ckpt
    return vq

def load_gpt(arch, ckpt_path, dtype=DTYPE):
    model = GPT_models[arch](
        vocab_size=CODEBOOK_SIZE,
        block_size=LATENT_SIZE ** 2,
        num_classes=1000,
        cls_token_num=1,
        model_type="c2i",
    ).to(device=device, dtype=dtype).eval()
    
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("model", ckpt.get("ema", ckpt))
    # Strip DDP / torch.compile prefixes if present
    clean_sd = {k.replace("module.", "").replace("_orig_mod.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(clean_sd, strict=True)
    del ckpt, state_dict, clean_sd
    torch.cuda.empty_cache()
    return model

@torch.no_grad()
def decode_and_show(vq_model, token_indices, titles=None, suptitle=""):
    B = token_indices.shape[0]
    qzshape = [B, CODEBOOK_EMBED_DIM, LATENT_SIZE, LATENT_SIZE]
    samples = vq_model.decode_code(token_indices, qzshape)
    samples = torch.clamp(127.5 * samples + 128.0, 0, 255).permute(0, 2, 3, 1).to("cpu", dtype=torch.uint8).numpy()
    
    fig, axes = plt.subplots(1, B, figsize=(3.5 * B, 3.8))
    if B == 1:
        axes = [axes]
    for i, ax in enumerate(axes):
        ax.imshow(samples[i])
        ax.axis("off")
        if titles:
            ax.set_title(titles[i], fontsize=10)
    if suptitle:
        fig.suptitle(suptitle, fontsize=12)
    plt.tight_layout()
    plt.show()
    return samples

vq_model = load_vq(os.path.join(CKPT_DIR, VQ_CKPT))
target_model = load_gpt(TARGET_ARCH, os.path.join(CKPT_DIR, TARGET_CKPT))
print(f"Loaded VQ-16 + {TARGET_ARCH}. Current VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB")

# %% [markdown]
# **Image Gen**

# %%
torch.manual_seed(42)
class_labels = [207, 250, 812, 973]
class_names = ["Golden Retriever", "Husky", "Space Shuttle", "Coral Reef"]
c_indices = torch.tensor(class_labels, device=device)

# Warmup (1 short pass) so CUDA kernels are initialized before timing
_ = generate(target_model, c_indices[:1], max_new_tokens=8, cfg_scale=2.0, top_k=0, top_p=1.0, temperature=1.0)
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()

t0 = time.perf_counter()
with torch.no_grad():
    baseline_tokens = generate(
        target_model,
        c_indices,
        max_new_tokens=LATENT_SIZE ** 2,
        cfg_scale=2.0,
        cfg_interval=-1,
        temperature=1.0,
        top_k=0,
        top_p=1.0,
        sample_logits=True,
    )
torch.cuda.synchronize()
elapsed = time.perf_counter() - t0
peak_vram = torch.cuda.max_memory_allocated() / 1e9

num_tokens = baseline_tokens.numel()
print(f"Baseline ({TARGET_ARCH}, BF16) | Batch={len(class_labels)} | Tokens/img={LATENT_SIZE**2}")
print(f"Total Time: {elapsed:.2f}s | Sec/Image: {elapsed/len(class_labels):.2f}s | Tokens/sec: {num_tokens/elapsed:.1f}")
print(f"Peak VRAM:  {peak_vram:.2f} GB")

_ = decode_and_show(vq_model, baseline_tokens, titles=class_names, suptitle=f"Baseline {TARGET_ARCH} ({elapsed:.2f}s)")

# %% [markdown]
# **Loading Draft Model**

# %%
from PIL import Image

def load_gpt(arch, ckpt_path, dtype=DTYPE):
    model = GPT_models[arch](
        vocab_size=CODEBOOK_SIZE,
        block_size=LATENT_SIZE ** 2,
        num_classes=1000,
        cls_token_num=1,
        model_type="c2i",
    ).to(device=device, dtype=dtype).eval()
    
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("model", ckpt.get("ema", ckpt))
    clean_sd = {k.replace("module.", "").replace("_orig_mod.", ""): v for k, v in state_dict.items()}
    clean_sd.pop("freqs_cis", None)  # Dynamically computed; safe to drop
    model.load_state_dict(clean_sd, strict=True)
    del ckpt, state_dict, clean_sd
    torch.cuda.empty_cache()
    return model

draft_model = load_gpt(DRAFT_ARCH, os.path.join(CKPT_DIR, DRAFT_CKPT))
print(f"Loaded {DRAFT_ARCH} (Draft) + {TARGET_ARCH} (Target) + VQ-16.")
print(f"Total VRAM allocated: {torch.cuda.memory_allocated()/1e9:.2f} GB")

# Save the baseline images you already generated into OUT_DIR
def save_tokens_grid(vq_model, token_indices, filename, titles=None, suptitle=""):
    B = token_indices.shape[0]
    qzshape = [B, CODEBOOK_EMBED_DIM, LATENT_SIZE, LATENT_SIZE]
    with torch.no_grad():
        samples = vq_model.decode_code(token_indices, qzshape)
    samples = torch.clamp(127.5 * samples + 128.0, 0, 255).permute(0, 2, 3, 1).to("cpu", dtype=torch.uint8).numpy()
    
    fig, axes = plt.subplots(1, B, figsize=(3.5 * B, 3.8))
    if B == 1:
        axes = [axes]
    for i, ax in enumerate(axes):
        ax.imshow(samples[i])
        ax.axis("off")
        if titles:
            ax.set_title(titles[i], fontsize=10)
    if suptitle:
        fig.suptitle(suptitle, fontsize=12)
    plt.tight_layout()
    save_path = os.path.join(OUT_DIR, filename)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved: {save_path}")

save_tokens_grid(vq_model, baseline_tokens, "baseline_xxl_b4.png", titles=class_names, suptitle="Baseline GPT-XXL (BF16)")

# %% [markdown]
# **Speculative Visual Decoding**

# %%
import torch.nn.functional as F

def apply_cfg_and_probs(logits, cfg_scale=2.0, temperature=1.0):
    """
    logits: [2, seq_len, vocab_size] (row 0 = cond, row 1 = uncond)
    Returns probability distribution [seq_len, vocab_size] after CFG + temperature.
    """
    cond_logits, uncond_logits = logits[0], logits[1]
    guided = uncond_logits + cfg_scale * (cond_logits - uncond_logits)
    return F.softmax(guided.float() / temperature, dim=-1)

@torch.no_grad()
def speculative_generate_c2i(
    target_model,
    draft_model,
    class_id: int,
    max_new_tokens: int = 576,
    gamma: int = 4,           # Number of draft tokens per verification step
    cfg_scale: float = 2.0,
    temperature: float = 1.0,
):
    device = next(target_model.parameters()).device
    max_seq_len = 1 + max_new_tokens + gamma + 2

    # Setup KV caches for B=1 with CFG (batch=2: [cond, uncond])
    with torch.device(device):
        target_model.setup_caches(max_batch_size=2, max_seq_length=max_seq_len, dtype=DTYPE)
        draft_model.setup_caches(max_batch_size=2, max_seq_length=max_seq_len, dtype=DTYPE)

    # Class conditioning: [class_id, null_class (1000)]
    cond_combined = torch.tensor([class_id, 1000], device=device, dtype=torch.long)
    pos0 = torch.tensor([0], device=device, dtype=torch.long)

    # Prefill both models with the class token
    t_logits, _ = target_model(idx=None, cond_idx=cond_combined, input_pos=pos0)
    d_logits, _ = draft_model(idx=None, cond_idx=cond_combined, input_pos=pos0)

    # Sample the very first image token from target (guarantees exact target distribution)
    p_first = apply_cfg_and_probs(t_logits, cfg_scale, temperature)[0]
    first_tok = torch.multinomial(p_first, num_samples=1)  # [1]

    generated = [first_tok.item()]
    cur_pos = 1  # Next KV-cache position to write

    total_drafted = 0
    total_accepted = 0
    target_calls = 1

    while len(generated) < max_new_tokens:
        k = min(gamma, max_new_tokens - len(generated))

        # --- 1. DRAFT PHASE: Run small draft model k times ---
        draft_tokens = []
        draft_probs = []
        last_tok = generated[-1]

        for i in range(k):
            inp = torch.tensor([[last_tok], [last_tok]], device=device, dtype=torch.long)
            pos = torch.tensor([cur_pos + i], device=device, dtype=torch.long)
            d_out, _ = draft_model(idx=inp, cond_idx=None, input_pos=pos)
            q_prob = apply_cfg_and_probs(d_out, cfg_scale, temperature)[0]  # [V]
            next_tok = torch.multinomial(q_prob, num_samples=1).item()
            draft_tokens.append(next_tok)
            draft_probs.append(q_prob)
            last_tok = next_tok

        # --- 2. VERIFY PHASE: Single batched forward pass on target model for (k + 1) tokens ---
        # Input: [last_accepted_token, draft_0, draft_1, ..., draft_{k-1}]
        verify_seq = [generated[-1]] + draft_tokens
        verify_inp = torch.tensor([verify_seq, verify_seq], device=device, dtype=torch.long)  # [2, k+1]
        verify_pos = torch.arange(cur_pos, cur_pos + k + 1, device=device, dtype=torch.long)

        t_out, _ = target_model(idx=verify_inp, cond_idx=None, input_pos=verify_pos)
        target_calls += 1
        p_probs = apply_cfg_and_probs(t_out, cfg_scale, temperature)  # [k+1, V]

        # --- 3. ACCEPT / REJECT (Lossless Speculative Sampling) ---
        n_accepted = 0
        for i in range(k):
            tok = draft_tokens[i]
            p_x = p_probs[i, tok]
            q_x = draft_probs[i][tok].clamp(min=1e-12)
            accept_prob = torch.clamp(p_x / q_x, max=1.0)

            if torch.rand(1, device=device) < accept_prob:
                generated.append(tok)
                n_accepted += 1
            else:
                # Sample corrected token from residual distribution: norm(max(0, p - q))
                residual = torch.clamp(p_probs[i] - draft_probs[i], min=0.0)
                res_sum = residual.sum()
                if res_sum > 1e-8:
                    corrected = torch.multinomial(residual / res_sum, num_samples=1).item()
                else:
                    corrected = torch.multinomial(p_probs[i], num_samples=1).item()
                generated.append(corrected)
                break
        else:
            # All k draft tokens accepted -> sample bonus token from p_probs[k]
            if len(generated) < max_new_tokens:
                bonus = torch.multinomial(p_probs[k], num_samples=1).item()
                generated.append(bonus)

        total_drafted += k
        total_accepted += n_accepted

        # Advance cur_pos to match the exact number of newly committed tokens
        # (Next iteration feeds generated[-1] at cur_pos, overwriting any rejected cache slots)
        cur_pos += n_accepted + 1

    stats = {
        "acceptance_rate": total_accepted / max(total_drafted, 1),
        "total_accepted": total_accepted,
        "total_drafted": total_drafted,
        "target_calls": target_calls,
    }
    return torch.tensor([generated[:max_new_tokens]], device=device, dtype=torch.long), stats

# --- Apples-to-Apples Benchmark (B=1, Golden Retriever = 207) ---
test_class = 207
torch.manual_seed(42)

# 1. Baseline GPT-XXL (B=1)
torch.cuda.synchronize()
t0 = time.perf_counter()
with torch.no_grad():
    base_b1 = generate(
        target_model, torch.tensor([test_class], device=device),
        max_new_tokens=LATENT_SIZE ** 2, cfg_scale=2.0, cfg_interval=-1,
        temperature=1.0, top_k=0, top_p=1.0, sample_logits=True
    )
torch.cuda.synchronize()
t_base = time.perf_counter() - t0

# 2. Speculative Decoding (GPT-B -> GPT-XXL, gamma=4)
torch.manual_seed(42)
torch.cuda.synchronize()
t0 = time.perf_counter()
spec_b1, stats = speculative_generate_c2i(
    target_model, draft_model, class_id=test_class,
    max_new_tokens=LATENT_SIZE ** 2, gamma=4, cfg_scale=2.0, temperature=1.0
)
torch.cuda.synchronize()
t_spec = time.perf_counter() - t0

print(f"Baseline GPT-XXL (B=1):  {t_base:.2f}s ({576/t_base:.1f} tok/s)")
print(f"SpecDec  B->XXL  (B=1):  {t_spec:.2f}s ({576/t_spec:.1f} tok/s) | Speedup: {t_base/t_spec:.2f}x")
print(f"Acceptance Rate (alpha): {stats['acceptance_rate']*100:.1f}% ({stats['total_accepted']}/{stats['total_drafted']})")
print(f"Target Forward Passes:   {stats['target_calls']} (down from 576)")

both = torch.cat([base_b1, spec_b1], dim=0)
save_tokens_grid(
    vq_model, both, "compare_base_vs_specdec.png",
    titles=[f"Baseline XXL ({t_base:.1f}s)", f"SpecDec B->XXL ({t_spec:.1f}s, α={stats['acceptance_rate']*100:.1f}%)"],
    suptitle="Apples-to-Apples: Baseline vs Lossless Speculative Decoding"
)

# %% [markdown]
# **LANTERN**

# %%
# 1. Precompute Top-K nearest codebook neighbors in VQ latent space (chunked to save VRAM)
@torch.no_grad()
def build_codebook_neighbors(vq_model, K=64, chunk_size=1024):
    emb = vq_model.quantize.embedding.weight.detach().float()  # [16384, 8]
    N = emb.shape[0]
    neighbors = torch.empty((N, K), device=emb.device, dtype=torch.long)
    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        dists = torch.cdist(emb[start:end], emb, p=2)  # [chunk, 16384]
        neighbors[start:end] = torch.topk(dists, k=K, largest=False, dim=-1).indices
    return neighbors

K_NEIGHBORS = 64
codebook_neighbors = build_codebook_neighbors(vq_model, K=K_NEIGHBORS)
print(f"Built codebook neighbor table: {codebook_neighbors.shape}")

# 2. Speculative Decoding with optional Latent-Space Relaxation (LANTERN-style)
@torch.no_grad()
def speculative_generate_lantern(
    target_model,
    draft_model,
    class_id: int,
    neighbors=None,           # None = exact lossless; Tensor [V, K] = LANTERN relaxed
    delta: float = 0.05,      # Max extra probability mass pooled from neighbors
    max_new_tokens: int = 576,
    gamma: int = 3,
    cfg_scale: float = 4.0,
    temperature: float = 1.0,
):
    device = next(target_model.parameters()).device
    max_seq_len = 1 + max_new_tokens + gamma + 4

    with torch.device(device):
        target_model.setup_caches(max_batch_size=2, max_seq_length=max_seq_len, dtype=DTYPE)
        draft_model.setup_caches(max_batch_size=2, max_seq_length=max_seq_len, dtype=DTYPE)

    cond_combined = torch.tensor([class_id, 1000], device=device, dtype=torch.long)
    pos0 = torch.tensor([0], device=device, dtype=torch.long)

    t_logits, _ = target_model(idx=None, cond_idx=cond_combined, input_pos=pos0)
    draft_model(idx=None, cond_idx=cond_combined, input_pos=pos0)

    p_first = apply_cfg_and_probs(t_logits, cfg_scale, temperature)[0]
    first_tok = torch.multinomial(p_first, num_samples=1).item()

    generated = [first_tok]
    cur_pos = 1
    total_drafted, total_accepted, target_calls = 0, 0, 1

    while len(generated) < max_new_tokens:
        k = min(gamma, max_new_tokens - len(generated))
        draft_tokens, draft_probs = [], []
        last_tok = generated[-1]

        # 1. Draft k tokens
        for i in range(k):
            inp = torch.tensor([[last_tok], [last_tok]], device=device, dtype=torch.long)
            pos = torch.tensor([cur_pos + i], device=device, dtype=torch.long)
            d_out, _ = draft_model(idx=inp, cond_idx=None, input_pos=pos)
            q_prob = apply_cfg_and_probs(d_out, cfg_scale, temperature)[0]
            next_tok = torch.multinomial(q_prob, num_samples=1).item()
            draft_tokens.append(next_tok)
            draft_probs.append(q_prob)
            last_tok = next_tok

        # 2. Verify k+1 tokens in parallel on Target
        verify_seq = [generated[-1]] + draft_tokens
        verify_inp = torch.tensor([verify_seq, verify_seq], device=device, dtype=torch.long)
        verify_pos = torch.arange(cur_pos, cur_pos + k + 1, device=device, dtype=torch.long)
        t_out, _ = target_model(idx=verify_inp, cond_idx=None, input_pos=verify_pos)
        target_calls += 1
        p_probs = apply_cfg_and_probs(t_out, cfg_scale, temperature)

        # 3. Accept / Reject (Exact or LANTERN-Relaxed)
        n_accepted = 0
        for i in range(k):
            tok = draft_tokens[i]
            p_x = p_probs[i, tok]
            q_x = draft_probs[i][tok].clamp(min=1e-12)

            if neighbors is not None:
                # Pool target probability over K nearest codebook neighbors (capped by delta)
                nbr_mass = p_probs[i, neighbors[tok]].sum()
                p_eff = torch.minimum(nbr_mass, p_x + delta)
            else:
                p_eff = p_x

            accept_prob = torch.clamp(p_eff / q_x, max=1.0)
            if torch.rand(1, device=device) < accept_prob:
                generated.append(tok)
                n_accepted += 1
            else:
                residual = torch.clamp(p_probs[i] - draft_probs[i], min=0.0)
                res_sum = residual.sum()
                corrected = torch.multinomial(residual / res_sum if res_sum > 1e-8 else p_probs[i], 1).item()
                generated.append(corrected)
                break
        else:
            # All k accepted: sync draft KV-cache for draft_tokens[-1] before bonus token
            if len(generated) < max_new_tokens:
                sync_inp = torch.tensor([[draft_tokens[-1]], [draft_tokens[-1]]], device=device, dtype=torch.long)
                sync_pos = torch.tensor([cur_pos + k], device=device, dtype=torch.long)
                draft_model(idx=sync_inp, cond_idx=None, input_pos=sync_pos)
                bonus = torch.multinomial(p_probs[k], num_samples=1).item()
                generated.append(bonus)

        total_drafted += k
        total_accepted += n_accepted
        cur_pos += n_accepted + 1

    stats = {
        "acceptance_rate": total_accepted / max(total_drafted, 1),
        "total_accepted": total_accepted,
        "total_drafted": total_drafted,
        "target_calls": target_calls,
    }
    return torch.tensor([generated[:max_new_tokens]], device=device, dtype=torch.long), stats

# --- Benchmark: Baseline vs Exact (gamma=2, cfg=4.0) vs LANTERN (gamma=4, cfg=4.0) ---
test_class = 207

torch.manual_seed(42)
torch.cuda.synchronize()
t0 = time.perf_counter()
base_cfg4 = generate(
    target_model, torch.tensor([test_class], device=device),
    max_new_tokens=576, cfg_scale=4.0, cfg_interval=-1,
    temperature=1.0, top_k=0, top_p=1.0, sample_logits=True
)
torch.cuda.synchronize()
t_base4 = time.perf_counter() - t0

torch.manual_seed(42)
torch.cuda.synchronize()
t0 = time.perf_counter()
lantern_toks, l_stats = speculative_generate_lantern(
    target_model, draft_model, class_id=test_class,
    neighbors=codebook_neighbors, delta=0.05,
    max_new_tokens=576, gamma=4, cfg_scale=4.0, temperature=1.0
)
torch.cuda.synchronize()
t_lantern = time.perf_counter() - t0

print(f"Baseline XXL (cfg=4.0):        {t_base4:.2f}s ({576/t_base4:.1f} tok/s)")
print(f"LANTERN SpecDec (K=64, δ=0.05): {t_lantern:.2f}s ({576/t_lantern:.1f} tok/s) | Speedup: {t_base4/t_lantern:.2f}x")
print(f"Acceptance Rate (alpha):        {l_stats['acceptance_rate']*100:.1f}% ({l_stats['total_accepted']}/{l_stats['total_drafted']})")
print(f"Target Forward Passes:          {l_stats['target_calls']} (down from 576)")

save_tokens_grid(
    vq_model, torch.cat([base_cfg4, lantern_toks], dim=0), "compare_base_vs_lantern.png",
    titles=[f"Baseline XXL ({t_base4:.1f}s)", f"LANTERN SpecDec ({t_lantern:.1f}s, {t_base4/t_lantern:.2f}x)"],
    suptitle="Baseline vs LANTERN-Relaxed Speculative Decoding (CFG=4.0)"
)

# %% [markdown]
# **GPT Quantization**

# %%
import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import gc

class GPTQLinear4Bit(nn.Module):
    """4-bit group-wise packed linear layer (2 int4 weights per uint8 byte)."""
    def __init__(self, in_features, out_features, group_size=128, bias=False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.num_groups = math.ceil(in_features / group_size)

        # Packed uint8 weights: [out_features, in_features // 2]
        self.register_buffer("qweight", torch.empty((out_features, in_features // 2), dtype=torch.uint8))
        self.register_buffer("scales", torch.empty((out_features, self.num_groups), dtype=torch.bfloat16))
        self.register_buffer("zeros", torch.empty((out_features, self.num_groups), dtype=torch.bfloat16))
        if bias:
            self.register_buffer("bias", torch.empty(out_features, dtype=torch.bfloat16))
        else:
            self.bias = None

    @staticmethod
    def pack_int4(q_uint8):
        # q_uint8: [out, in] with values in 0..15 -> [out, in // 2]
        return (q_uint8[:, 0::2] | (q_uint8[:, 1::2] << 4)).contiguous()

    def dequantize(self):
        # Unpack uint8 -> [out, in]
        low = (self.qweight & 0x0F).to(self.scales.dtype)
        high = (self.qweight >> 4).to(self.scales.dtype)
        w = torch.stack([low, high], dim=-1).view(self.out_features, self.in_features)

        # Apply group-wise scale & zero-point
        scales = self.scales.repeat_interleave(self.group_size, dim=1)[:, :self.in_features]
        zeros = self.zeros.repeat_interleave(self.group_size, dim=1)[:, :self.in_features]
        return (w - zeros) * scales

    def forward(self, x):
        w = self.dequantize().to(x.dtype)
        return F.linear(x, w, self.bias.to(x.dtype) if self.bias is not None else None)


@torch.no_grad()
def gptq_quantize_linear(linear: nn.Linear, H: torch.Tensor, group_size=128, blocksize=128, percdamp=0.01):
    """Exact GPTQ algorithm: Cholesky H^-1 + lazy batch column error compensation."""
    W = linear.weight.data.clone().float()  # [out, in]
    out_features, in_features = W.shape
    device = W.device

    # Handle dead input channels
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0

    # Dampening + Cholesky inverse
    damp = percdamp * torch.mean(torch.diag(H))
    diag_idx = torch.arange(in_features, device=device)
    H[diag_idx, diag_idx] += damp

    H_chol = torch.linalg.cholesky(H)
    H_inv = torch.cholesky_inverse(H_chol)
    H_inv_chol = torch.linalg.cholesky(H_inv, upper=True)

    Q_int4 = torch.zeros((out_features, in_features), dtype=torch.uint8, device=device)
    num_groups = math.ceil(in_features / group_size)
    scales = torch.zeros((out_features, num_groups), dtype=torch.float32, device=device)
    zeros = torch.zeros((out_features, num_groups), dtype=torch.float32, device=device)

    for i1 in range(0, in_features, blocksize):
        i2 = min(i1 + blocksize, in_features)
        count = i2 - i1

        W1 = W[:, i1:i2].clone()
        Err1 = torch.zeros_like(W1)
        H_inv1 = H_inv_chol[i1:i2, i1:i2]

        for j in range(count):
            col = i1 + j
            # Compute group-wise asymmetric 4-bit scale & zero-point at group boundary
            if col % group_size == 0:
                g_idx = col // group_size
                g_end = min(col + group_size, in_features)
                w_grp = W[:, col:g_end]
                w_min = w_grp.min(dim=1).values
                w_max = w_grp.max(dim=1).values
                scale = ((w_max - w_min) / 15.0).clamp(min=1e-8)
                zero = torch.round(-w_min / scale).clamp(0, 15)
                scales[:, g_idx] = scale
                zeros[:, g_idx] = zero

            g_idx = col // group_size
            w = W1[:, j]
            d = H_inv1[j, j]

            q = torch.round(w / scales[:, g_idx] + zeros[:, g_idx]).clamp(0, 15)
            q_deq = (q - zeros[:, g_idx]) * scales[:, g_idx]
            Q_int4[:, col] = q.to(torch.uint8)

            err = (w - q_deq) / d
            Err1[:, j] = err
            # Propagate quantization error to remaining columns in current block
            if j + 1 < count:
                W1[:, j + 1:] -= err.unsqueeze(1) * H_inv1[j, j + 1:].unsqueeze(0)

        # Lazy batch update for all remaining columns outside current block
        if i2 < in_features:
            W[:, i2:] -= Err1 @ H_inv_chol[i1:i2, i2:]

    q_linear = GPTQLinear4Bit(in_features, out_features, group_size=group_size, bias=(linear.bias is not None)).to(device)
    q_linear.qweight.copy_(GPTQLinear4Bit.pack_int4(Q_int4))
    q_linear.scales.copy_(scales.to(torch.bfloat16))
    q_linear.zeros.copy_(zeros.to(torch.bfloat16))
    if linear.bias is not None:
        q_linear.bias.copy_(linear.bias.data.to(torch.bfloat16))
    return q_linear


@torch.no_grad()
def quantize_llamagen_gptq(model, calib_tokens, calib_classes, group_size=128, chunk_layers=4):
    """Quantize all Linear layers inside model.layers using chunked Hessian collection."""
    # Temporarily disable KV-caches for parallel calibration forward passes
    for layer in model.layers:
        layer.attention.kv_cache = None

    num_layers = len(model.layers)
    t_start = time.perf_counter()

    for start_idx in range(0, num_layers, chunk_layers):
        end_idx = min(start_idx + chunk_layers, num_layers)
        hessians = {}
        nsamples = {}
        hooks = []

        def make_hook(key):
            def hook(mod, inp, out):
                x = inp[0].detach().float().reshape(-1, mod.in_features)
                if key not in hessians:
                    hessians[key] = torch.zeros((mod.in_features, mod.in_features), device=x.device, dtype=torch.float32)
                    nsamples[key] = 0
                hessians[key] += 2.0 * (x.T @ x)
                nsamples[key] += x.shape[0]
            return hook

        # Attach hooks to current chunk of transformer blocks
        target_modules = []
        for l_idx in range(start_idx, end_idx):
            block = model.layers[l_idx]
            for name, mod in block.named_modules():
                if isinstance(mod, nn.Linear):
                    key = (l_idx, name)
                    target_modules.append((l_idx, name, mod))
                    hooks.append(mod.register_forward_hook(make_hook(key)))

        # Parallel calibration pass (1 sample at a time to keep activation VRAM tiny)
        for i in range(calib_tokens.shape[0]):
            idx_in = calib_tokens[i:i+1]               # [1, 576] -> 1 cls + 576 img = 577            
            cls_in = calib_classes[i:i+1]              # [1]
            model(idx=idx_in, cond_idx=cls_in)

        for h in hooks:
            h.remove()

        # Run GPTQ and swap nn.Linear -> GPTQLinear4Bit
        for l_idx, name, mod in target_modules:
            key = (l_idx, name)
            H = hessians[key] / max(nsamples[key], 1)
            q_mod = gptq_quantize_linear(mod, H, group_size=group_size)

            # Replace submodule inside block
            block = model.layers[l_idx]
            parts = name.split(".")
            parent = block
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1], q_mod)
            del hessians[key]

        torch.cuda.empty_cache()
        print(f"Quantized blocks {start_idx:02d}-{end_idx-1:02d}/{num_layers-1} | "
              f"VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB | "
              f"Elapsed: {time.perf_counter()-t_start:.1f}s")

    return model

# --- Run 4-bit GPTQ on GPT-XXL ---
vram_before = torch.cuda.memory_allocated() / 1e9
calib_classes = torch.tensor(class_labels, device=device, dtype=torch.long)  # [4] from Cell 4

target_model = quantize_llamagen_gptq(
    target_model,
    calib_tokens=baseline_tokens,   # [4, 576] real generated tokens from Cell 4
    calib_classes=calib_classes,
    group_size=128,
    chunk_layers=4,
)
gc.collect()
torch.cuda.empty_cache()
vram_after = torch.cuda.memory_allocated() / 1e9
print(f"\n4-bit GPTQ Complete! Total VRAM: {vram_before:.2f} GB -> {vram_after:.2f} GB (Saved {vram_before - vram_after:.2f} GB)")

# Save quantized checkpoint so you never have to re-run calibration!
gptq_ckpt_path = os.path.join(OUT_DIR, "gpt_xxl_384_gptq4bit.pt")
torch.save(target_model.state_dict(), gptq_ckpt_path)
print(f"Saved 4-bit GPTQ weights to: {gptq_ckpt_path} ({os.path.getsize(gptq_ckpt_path)/1e9:.2f} GB on disk)")

# %% [markdown]
# **FLOPs/ Image**

# %%
import time
import torch

# --- 1. Exact TFLOPs/Image Calculator for Autoregressive Transformers (with CFG=2x) ---
def estimate_ar_tflops(n_params_non_emb, n_layers, d_model, seq_len=576, n_tokens_processed=576, cfg_mult=2):
    """
    Standard Transformer FLOPs: ~2 * P_non_emb per token + 4 * L * d * avg_kv_len for attention.
    cfg_mult = 2 because CFG runs [cond, uncond] in parallel.
    """
    linear_flops = 2 * n_params_non_emb * n_tokens_processed
    attn_flops = 4 * n_layers * d_model * (seq_len / 2.0) * n_tokens_processed
    return (cfg_mult * (linear_flops + attn_flops)) / 1e12

# LlamaGen architecture specs (non-embedding params approx)
tflops_B   = estimate_ar_tflops(111e6, 12,  768, seq_len=576, n_tokens_processed=576)
tflops_XL  = estimate_ar_tflops(775e6, 36, 1280, seq_len=576, n_tokens_processed=576)
tflops_XXL = estimate_ar_tflops(1.4e9, 48, 1536, seq_len=576, n_tokens_processed=576)

# --- 2. Benchmark 4-bit GPTQ XXL + LANTERN SpecDec (B=1, Golden Retriever = 207) ---
test_class = 207
torch.cuda.reset_peak_memory_stats()
torch.manual_seed(42)

torch.cuda.synchronize()
t0 = time.perf_counter()
gptq_lantern_toks, gl_stats = speculative_generate_lantern(
    target_model, draft_model, class_id=test_class,
    neighbors=codebook_neighbors, delta=0.05,
    max_new_tokens=576, gamma=4, cfg_scale=4.0, temperature=1.0
)
torch.cuda.synchronize()
t_gl = time.perf_counter() - t0
peak_vram_gl = torch.cuda.max_memory_allocated() / 1e9

# Compute actual TFLOPs used by GPTQ + LANTERN:
# Draft runs total_drafted tokens; Target runs (target_calls * (gamma + 1)) approx tokens
draft_tflops = estimate_ar_tflops(111e6, 12, 768, seq_len=576, n_tokens_processed=gl_stats["total_drafted"])
target_tokens_verified = gl_stats["target_calls"] * (4 + 1)
target_tflops = estimate_ar_tflops(1.4e9, 48, 1536, seq_len=576, n_tokens_processed=target_tokens_verified)
tflops_ours = draft_tflops + target_tflops

print("=== 4-Bit GPTQ + LANTERN SpecDec (B=1, CFG=4.0) ===")
print(f"Time:                  {t_gl:.2f}s ({576/t_gl:.1f} tok/s) | Speedup vs BF16 XXL: {t_base4/t_gl:.2f}x")
print(f"Peak VRAM:             {peak_vram_gl:.2f} GB (down from 5.04 GB BF16)")
print(f"Acceptance Rate (α):   {gl_stats['acceptance_rate']*100:.1f}% ({gl_stats['total_accepted']}/{gl_stats['total_drafted']})")
print(f"Target Forward Passes: {gl_stats['target_calls']} (down from 576)")
print("\n=== Compute Comparison (TFLOPs / Image, CFG=2x) ===")
print(f"GPT-B   (111M, BF16):             {tflops_B:.2f} TFLOPs")
print(f"GPT-XL  (775M, BF16):             {tflops_XL:.2f} TFLOPs")
print(f"GPT-XXL (1.4B, BF16):             {tflops_XXL:.2f} TFLOPs")
print(f"Ours (GPTQ-4bit XXL + LANTERN):   {tflops_ours:.2f} TFLOPs ({tflops_XXL/tflops_ours:.2f}x compute reduction vs XXL)")

# Visual comparison: BF16 Baseline vs BF16 LANTERN vs 4-bit GPTQ + LANTERN
save_tokens_grid(
    vq_model,
    torch.cat([base_cfg4, lantern_toks, gptq_lantern_toks], dim=0),
    "compare_bf16_vs_lantern_vs_gptq_lantern.png",
    titles=[
        f"BF16 XXL ({t_base4:.1f}s)",
        f"BF16 + LANTERN ({t_lantern:.1f}s)",
        f"4-bit GPTQ + LANTERN ({t_gl:.1f}s, {peak_vram_gl:.1f}GB)"
    ],
    suptitle="Quality & Speed Verification: BF16 vs LANTERN vs 4-bit GPTQ + LANTERN"
)

# %% [markdown]
# **FID, IS and Accuracy**

# %%
import os, time
import torch
import torch.nn.functional as F
from torchvision.models import vit_b_16, ViT_B_16_Weights
from torchmetrics.image.inception import InceptionScore
from torchmetrics.image.fid import FrechetInceptionDistance

# Diverse ImageNet classes (animals, objects, landmarks, nature)
EVAL_CLASSES = [
    207, 250, 281, 388, 973, 812, 417, 980, 1, 9,
    18, 22, 88, 130, 145, 279, 291, 323, 340, 386,
    404, 483, 510, 530, 562, 609, 654, 717, 817, 920
]
N_SAMPLES = 20  # Increase to 100-200 for final report
eval_class_list = [EVAL_CLASSES[i % len(EVAL_CLASSES)] for i in range(N_SAMPLES)]

@torch.no_grad()
def decode_tokens_to_uint8(vq_model, tokens):
    """tokens: [1, 576] -> uint8 tensor [1, 3, 384, 384] in [0, 255]."""
    qzshape = [1, CODEBOOK_EMBED_DIM, LATENT_SIZE, LATENT_SIZE]
    img = vq_model.decode_code(tokens, qzshape)
    img = torch.clamp(127.5 * img + 128.0, 0, 255).to(torch.uint8)
    return img  # [1, 3, 384, 384]

@torch.no_grad()
def evaluate_images(imgs_uint8, class_ids, ref_imgs_uint8=None, label="Model"):
    """Computes Inception Score, ImageNet Top-1 Acc (ViT-B/16), and optional Relative FID."""
    # 1. Inception Score (expects uint8 [N, 3, H, W] in [0, 255])
    splits = min(5, max(1, len(imgs_uint8) // 4))
    is_metric = InceptionScore(splits=splits).to(device)
    is_metric.update(imgs_uint8.to(device))
    is_mean, is_std = is_metric.compute()
    del is_metric

    # 2. ImageNet Top-1 Accuracy using pretrained ViT-B/16
    weights = ViT_B_16_Weights.DEFAULT
    clf = vit_b_16(weights=weights).to(device).eval()
    preprocess = weights.transforms()
    correct = 0
    for i in range(len(imgs_uint8)):
        inp = preprocess(imgs_uint8[i]).unsqueeze(0).to(device)
        pred = clf(inp).argmax(dim=-1).item()
        if pred == class_ids[i]:
            correct += 1
    top1_acc = 100.0 * correct / len(imgs_uint8)
    del clf

    # 3. Relative FID (if reference BF16 XXL images are provided)
    fid_val = None
    if ref_imgs_uint8 is not None and len(imgs_uint8) >= 10:
        fid_metric = FrechetInceptionDistance(feature=2048).to(device)
        fid_metric.update(ref_imgs_uint8.to(device), real=True)
        fid_metric.update(imgs_uint8.to(device), real=False)
        fid_val = fid_metric.compute().item()
        del fid_metric

    torch.cuda.empty_cache()
    print(f"[{label}] IS: {is_mean:.2f} ± {is_std:.2f} | Top-1 Acc: {top1_acc:.1f}%" +
          (f" | Rel-FID vs BF16-XXL: {fid_val:.2f}" if fid_val is not None else ""))
    return {"IS": is_mean.item(), "IS_std": is_std.item(), "Top1": top1_acc, "FID": fid_val}

# --- 1. Benchmark GPT-B (111M, BF16) Baseline ---
imgs_b = []
torch.cuda.synchronize()
t0 = time.perf_counter()
for i, cid in enumerate(eval_class_list):
    torch.manual_seed(100 + i)
    toks = generate(
        draft_model, torch.tensor([cid], device=device),
        max_new_tokens=576, cfg_scale=4.0, cfg_interval=-1,
        temperature=1.0, top_k=0, top_p=1.0, sample_logits=True
    )
    imgs_b.append(decode_tokens_to_uint8(vq_model, toks).cpu())
torch.cuda.synchronize()
t_b_avg = (time.perf_counter() - t0) / N_SAMPLES
imgs_b = torch.cat(imgs_b, dim=0)
print(f"GPT-B (111M) Avg Time: {t_b_avg:.2f}s/img")

# --- 2. Benchmark Ours: 4-bit GPTQ XXL + LANTERN (delta=0.10) ---
imgs_ours = []
alphas, t_calls = [], []
torch.cuda.synchronize()
t0 = time.perf_counter()
for i, cid in enumerate(eval_class_list):
    torch.manual_seed(100 + i)
    toks, st = speculative_generate_lantern(
        target_model, draft_model, class_id=cid,
        neighbors=codebook_neighbors, delta=0.05,
        max_new_tokens=576, gamma=4, cfg_scale=4.0, temperature=1.0
    )
    imgs_ours.append(decode_tokens_to_uint8(vq_model, toks).cpu())
    alphas.append(st["acceptance_rate"])
    t_calls.append(st["target_calls"])
torch.cuda.synchronize()
t_ours_avg = (time.perf_counter() - t0) / N_SAMPLES
imgs_ours = torch.cat(imgs_ours, dim=0)
print(f"Ours (GPTQ-4bit XXL + LANTERN δ=0.05) Avg Time: {t_ours_avg:.2f}s/img | "
      f"Avg α: {100*sum(alphas)/len(alphas):.1f}% | Avg Target Calls: {sum(t_calls)/len(t_calls):.1f}/576")

# --- 3. Compute Quality Metrics ---
res_b = evaluate_images(imgs_b, eval_class_list, label="GPT-B (111M, BF16)")
res_ours = evaluate_images(imgs_ours, eval_class_list, label="Ours (4-bit GPTQ XXL + LANTERN δ=0.10)")

# Save tensors so you can compute Relative FID against BF16 XXL later without regenerating!
torch.save({"imgs": imgs_b, "classes": eval_class_list}, os.path.join(OUT_DIR, f"eval_gpt_b_n{N_SAMPLES}.pt"))
torch.save({"imgs": imgs_ours, "classes": eval_class_list}, os.path.join(OUT_DIR, f"eval_ours_d005_n{N_SAMPLES}.pt"))

# %%
import gc, os, time
import torch
import matplotlib.pyplot as plt
from torchvision.models import vit_b_16, ViT_B_16_Weights

# 1. Free 4-bit target_model from VRAM (weights are safely saved on disk)
if "target_model" in globals():
    del target_model
gc.collect()
torch.cuda.empty_cache()

# 2. Reload BF16 GPT-XXL for reference evaluation
bf16_target = load_gpt(TARGET_ARCH, os.path.join(CKPT_DIR, TARGET_CKPT))

# 3. Generate the exact same 20 classes in batches of 4 (~6-7 minutes total)
imgs_xxl = []
batch_size = 4
torch.cuda.synchronize()
t0 = time.perf_counter()

for b_start in range(0, N_SAMPLES, batch_size):
    b_classes = eval_class_list[b_start:b_start + batch_size]
    torch.manual_seed(100 + b_start)
    with torch.no_grad():
        toks = generate(
            bf16_target, torch.tensor(b_classes, device=device),
            max_new_tokens=576, cfg_scale=4.0, cfg_interval=-1,
            temperature=1.0, top_k=0, top_p=1.0, sample_logits=True
        )
        for j in range(toks.shape[0]):
            imgs_xxl.append(decode_tokens_to_uint8(vq_model, toks[j:j+1]).cpu())
    print(f"BF16 GPT-XXL batch {b_start//batch_size + 1}/{N_SAMPLES//batch_size} done", flush=True)

torch.cuda.synchronize()
t_xxl_b4_avg = (time.perf_counter() - t0) / N_SAMPLES
imgs_xxl = torch.cat(imgs_xxl, dim=0)
torch.save({"imgs": imgs_xxl, "classes": eval_class_list}, os.path.join(OUT_DIR, f"eval_bf16_xxl_n{N_SAMPLES}.pt"))

# Free BF16 model before running ViT + Inception metrics
del bf16_target
gc.collect()
torch.cuda.empty_cache()

# 4. Compute Full Metrics + Relative FID vs BF16 GPT-XXL
print(f"\nBF16 GPT-XXL (Batch=4) Avg Time: {t_xxl_b4_avg:.2f}s/img")
res_xxl  = evaluate_images(imgs_xxl,  eval_class_list, label="BF16 GPT-XXL (1.4B)")
res_b    = evaluate_images(imgs_b,    eval_class_list, ref_imgs_uint8=imgs_xxl, label="GPT-B (111M, BF16)")
res_ours = evaluate_images(imgs_ours, eval_class_list, ref_imgs_uint8=imgs_xxl, label="Ours (4-bit GPTQ XXL + LANTERN δ=0.05)")

# 5. Save a 4-row visual comparison grid (GPT-B vs BF16 XXL vs Ours)
pick_idx = [0, 1, 2, 3]  # 4 diverse classes
fig, axes = plt.subplots(len(pick_idx), 3, figsize=(10, 3.3 * len(pick_idx)))
col_titles = ["GPT-B (111M, BF16)", "BF16 GPT-XXL (1.4B)", "Ours (4-bit GPTQ + LANTERN)"]

for r, idx in enumerate(pick_idx):
    for c, tensor_set in enumerate([imgs_b, imgs_xxl, imgs_ours]):
        axes[r, c].imshow(tensor_set[idx].permute(1, 2, 0).numpy())
        axes[r, c].axis("off")
        if r == 0:
            axes[r, c].set_title(col_titles[c], fontsize=12, fontweight="bold")

plt.tight_layout()
grid_path = os.path.join(OUT_DIR, "final_3way_comparison_grid.png")
plt.savefig(grid_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved 3-way comparison grid to: {grid_path}")

# %%
import os
import numpy as np
import matplotlib.pyplot as plt

# Global clean styling for presentation slides
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

# ==============================================================================
# CHART 1: Speedup (B=1) & Target Model Forward Passes
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)

# Left Panel: Wall-Clock Speedup vs BF16 GPT-XXL
methods_spd = [
    "Naive\nSpecDec",
    "BF16\nGPT-XXL\n(Baseline)",
    "4-bit GPTQ +\nLANTERN\n(δ=0.05)",
    "BF16 +\nLANTERN\n(Ref)"
]
speedups = [0.71, 1.00, 1.68, 2.58]
colors_spd = ["#D9534F", "#6C757D", "#0077B6", "#48CAE4"]

bars1 = ax1.bar(methods_spd, speedups, color=colors_spd, width=0.58, edgecolor="none")
ax1.axhline(1.0, color="#6C757D", linestyle="--", linewidth=1, alpha=0.7)
ax1.set_ylabel("Wall-Clock Speedup (B=1, ×)", fontweight="bold")
ax1.set_title("Inference Speedup vs. BF16 GPT-XXL")
ax1.set_ylim(0, 3.05)

for bar, val in zip(bars1, speedups):
    ax1.text(
        bar.get_x() + bar.get_width() / 2, val + 0.08,
        f"{val:.2f}×", ha="center", va="bottom", fontweight="bold", fontsize=11
    )

# Right Panel: Target Model Forward Passes per Image (576 tokens)
methods_pass = ["BF16 GPT-XXL\n(Autoregressive)", "Ours: 4-bit GPTQ +\nLANTERN (δ=0.05)"]
passes = [576, 130.9]
colors_pass = ["#6C757D", "#0077B6"]

bars2 = ax2.bar(methods_pass, passes, color=colors_pass, width=0.45, edgecolor="none")
ax2.set_ylabel("Target Forward Passes / Image", fontweight="bold")
ax2.set_title("Target Model Calls Reduced by 4.4×")
ax2.set_ylim(0, 680)

for bar, val in zip(bars2, passes):
    label = f"{int(round(val))}" if val == 576 else f"{val:.1f}\n(-77.3%)"
    ax2.text(
        bar.get_x() + bar.get_width() / 2, val + 15,
        label, ha="center", va="bottom", fontweight="bold", fontsize=11
    )

plt.tight_layout(pad=2.0)
c1_path = os.path.join(OUT_DIR, "chart1_speed_and_passes.png")
plt.savefig(c1_path, dpi=300, bbox_inches="tight")
plt.show()
print(f"Saved Chart 1 to: {c1_path}")

# ==============================================================================
# CHART 2: Memory Footprint (VRAM & Disk) & Weight Bandwidth
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)

# Left Panel: Peak VRAM & Checkpoint Size (Grouped Bar)
metrics = ["Peak Inference\nVRAM (GB)", "Model Checkpoint\non Disk (GB)"]
bf16_mem = [5.04, 2.80]
ours_mem = [1.87, 0.83]

x = np.arange(len(metrics))
width = 0.34

b1 = ax1.bar(x - width/2, bf16_mem, width, label="BF16 GPT-XXL (1.4B)", color="#6C757D")
b2 = ax1.bar(x + width/2, ours_mem, width, label="Ours (4-bit GPTQ + LANTERN)", color="#0077B6")

ax1.set_ylabel("Memory (GB)", fontweight="bold")
ax1.set_title("Memory Footprint Compression")
ax1.set_xticks(x)
ax1.set_xticklabels(metrics, fontweight="bold")
ax1.set_ylim(0, 6.1)
ax1.legend(frameon=False, loc="upper right")

for bar, val in zip(b1, bf16_mem):
    ax1.text(bar.get_x() + bar.get_width()/2, val + 0.12, f"{val:.2f} GB",
             ha="center", va="bottom", fontweight="bold", fontsize=10.5)

reductions = ["-63%", "-70%"]
for bar, val, red in zip(b2, ours_mem, reductions):
    ax1.text(bar.get_x() + bar.get_width()/2, val + 0.12, f"{val:.2f} GB\n({red})",
             ha="center", va="bottom", fontweight="bold", fontsize=10.5, color="#0077B6")

# Right Panel: Weight Memory Bandwidth (GB Read / Image)
bw_labels = ["BF16 GPT-XXL\n(576 × 2.80 GB)", "Ours: 4-bit GPTQ +\nLANTERN (131 × 0.72 GB)"]
bw_vals = [1613, 94]
bw_colors = ["#6C757D", "#0077B6"]

b3 = ax2.bar(bw_labels, bw_vals, color=bw_colors, width=0.45)
ax2.set_ylabel("Weight Data Read / Image (GB)", fontweight="bold")
ax2.set_title("Memory Bandwidth Reduced by ~17×")
ax2.set_ylim(0, 1900)

for bar, val in zip(b3, bw_vals):
    lbl = f"{val:,} GB" if val > 500 else f"{val} GB\n(~17× less)"
    ax2.text(bar.get_x() + bar.get_width()/2, val + 40, lbl,
             ha="center", va="bottom", fontweight="bold", fontsize=11)

plt.tight_layout(pad=2.0)
c2_path = os.path.join(OUT_DIR, "chart2_memory_and_bandwidth.png")
plt.savefig(c2_path, dpi=300, bbox_inches="tight")
plt.show()
print(f"Saved Chart 2 to: {c2_path}")

# %%
import gc
import os
import time
from typing import Dict, Optional
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F


class PackedW4Linear(nn.Module):
    """Shared packed W4A16 Linear layer used by both GPTQ and AWQ."""
    def __init__(
        self,
        qweight: torch.Tensor,
        scales: torch.Tensor,
        zeros: torch.Tensor,
        bias: Optional[torch.Tensor],
        in_features: int,
        out_features: int,
        group_size: int,
        inv_channel_scale: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.n_groups = in_features // group_size

        self.register_buffer("qweight", qweight)      # [out, in // 2], uint8 (2x INT4)
        self.register_buffer("scales", scales)        # [out, n_groups, 1], bf16
        self.register_buffer("zeros", zeros)          # [out, n_groups, 1], uint8
        if inv_channel_scale is not None:
            self.register_buffer("inv_channel_scale", inv_channel_scale)  # AWQ only
        else:
            self.inv_channel_scale = None
        if bias is not None:
            self.register_buffer("bias", bias.detach().clone())
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.inv_channel_scale is not None:
            x = x * self.inv_channel_scale.to(x.dtype)

        low = (self.qweight & 0x0F).to(x.dtype)
        high = ((self.qweight >> 4) & 0x0F).to(x.dtype)
        w_q = torch.stack((low, high), dim=-1).reshape(
            self.out_features, self.n_groups, self.group_size
        )
        w_deq = (
            (w_q - self.zeros.to(x.dtype)) * self.scales.to(x.dtype)
        ).reshape(self.out_features, self.in_features)

        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w_deq, bias)


def _pick_group_size(in_features: int, requested: int) -> int:
    if in_features % requested == 0:
        return requested
    for g in [128, 64, 32, 16, 8, 4, 2]:
        if g <= requested and in_features % g == 0:
            return g
    return in_features


def _set_submodule(root: nn.Module, dotted_name: str, new_module: nn.Module):
    parts = dotted_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_module)


def _get_target_linears(model: nn.Module) -> Dict[str, nn.Linear]:
    return {
        name: mod
        for name, mod in model.named_modules()
        if isinstance(mod, nn.Linear)
        and name.startswith("layers.")
        and mod.in_features % 2 == 0
    }


def _pseudo_quantize_groupwise_w4(w: torch.Tensor, group_size: int):
    out_f, in_f = w.shape
    n_groups = in_f // group_size
    wg = w.reshape(out_f, n_groups, group_size)

    w_min = wg.amin(dim=-1, keepdim=True)
    w_max = wg.amax(dim=-1, keepdim=True)
    scales = (w_max - w_min).clamp(min=1e-6) / 15.0
    zeros = torch.round(-w_min / scales).clamp(0, 15)

    q = torch.round(wg / scales + zeros).clamp(0, 15)
    w_hat = ((q - zeros) * scales).reshape(out_f, in_f)
    return w_hat, q, scales, zeros


@torch.no_grad()
def capture_calibration_data(
    model: nn.Module,
    calib_fn,
    max_calib_tokens: int = 512,
    dtype: torch.dtype = torch.bfloat16,
):
    """Captures shared calibration activations on CPU (~500 MB RAM) for both GPTQ and AWQ."""
    model.eval()
    target_linears = _get_target_linears(model)
    act_abs_sum = {}
    act_count = {}
    act_chunks = {name: [] for name in target_linears}
    captured_rows = {name: 0 for name in target_linears}

    hooks = []

    def make_hook(layer_name):
        def pre_hook(_mod, inputs):
            x = inputs[0].detach()
            x_2d = x.reshape(-1, x.shape[-1])
            s = x_2d.float().abs().sum(dim=0).cpu()
            if layer_name not in act_abs_sum:
                act_abs_sum[layer_name] = s
                act_count[layer_name] = x_2d.shape[0]
            else:
                act_abs_sum[layer_name] += s
                act_count[layer_name] += x_2d.shape[0]

            rem = max_calib_tokens - captured_rows[layer_name]
            if rem > 0:
                take = min(rem, x_2d.shape[0])
                act_chunks[layer_name].append(x_2d[:take].to("cpu", dtype=dtype))
                captured_rows[layer_name] += take
        return pre_hook

    for name, mod in target_linears.items():
        hooks.append(mod.register_forward_pre_hook(make_hook(name)))

    t0 = time.perf_counter()
    print(f"[Calib] Capturing activations across {len(target_linears)} Linear layers...")
    try:
        calib_fn(model)
    finally:
        for h in hooks:
            h.remove()

    torch.cuda.synchronize()
    samples = {
        name: torch.cat(chunks, dim=0) if chunks else None
        for name, chunks in act_chunks.items()
    }
    act_means = {
        name: (act_abs_sum[name] / max(act_count[name], 1)).clamp(min=1e-5)
        for name in act_abs_sum
    }
    elapsed = time.perf_counter() - t0
    print(f"[Calib] Done in {elapsed:.1f}s ({max_calib_tokens} max tokens/layer).")
    return {"samples": samples, "act_means": act_means, "calib_time": elapsed}


@torch.no_grad()
def gptq_quantize_llamagen(
    model: nn.Module,
    calib_data: dict,
    group_size: int = 128,
    block_size: int = 128,
    percdamp: float = 0.01,
    act_order: bool = True,
    dtype: torch.dtype = torch.bfloat16,
):
    """In-place W4A16 GPTQ quantization (Cholesky inverse + lazy block updates + static groups)."""
    model.eval()
    target_linears = _get_target_linears(model)
    mse_sum = 0.0
    t0 = time.perf_counter()

    for idx, (name, mod) in enumerate(target_linears.items(), start=1):
        w_orig = mod.weight.detach().float()
        w = w_orig.clone()
        out_f, in_f = w.shape
        g_size = _pick_group_size(in_f, group_size)
        n_groups = in_f // g_size

        wg = w.reshape(out_f, n_groups, g_size)
        w_min = wg.amin(dim=-1, keepdim=True)
        w_max = wg.amax(dim=-1, keepdim=True)
        scales = (w_max - w_min).clamp(min=1e-6) / 15.0
        zeros = torch.round(-w_min / scales).clamp(0, 15)
        scales_2d = scales.squeeze(-1)
        zeros_2d = zeros.squeeze(-1)

        x_cpu = calib_data["samples"].get(name)
        if x_cpu is None:
            _, q, scales, zeros = _pseudo_quantize_groupwise_w4(w_orig, g_size)
            Q_int = q.to(torch.uint8).reshape(out_f, in_f)
        else:
            x_cal = x_cpu.to(device=w.device, dtype=torch.float32)
            H = (2.0 / max(x_cal.shape[0], 1)) * (x_cal.t() @ x_cal)

            dead = torch.diag(H) == 0
            H[dead, dead] = 1.0
            w[:, dead] = 0.0

            g_idx = torch.arange(in_f, device=w.device) // g_size
            if act_order:
                perm = torch.argsort(torch.diag(H), descending=True)
                w = w[:, perm]
                H = H[perm][:, perm]
                g_idx_ordered = g_idx[perm]
                inv_perm = torch.argsort(perm)
            else:
                g_idx_ordered = g_idx
                inv_perm = None

            diag = torch.arange(in_f, device=w.device)
            damp = percdamp * torch.mean(torch.diag(H)).clamp(min=1e-6)
            H[diag, diag] += damp

            Hinv = None
            for mult in (0.0, 1.0, 10.0, 100.0):
                if mult > 0.0:
                    H[diag, diag] += damp * mult
                try:
                    H_chol = torch.linalg.cholesky(H)
                    H_inv = torch.cholesky_inverse(H_chol)
                    H_inv = 0.5 * (H_inv + H_inv.t())
                    Hinv = torch.linalg.cholesky(H_inv, upper=True)
                    break
                except RuntimeError:
                    continue
            if Hinv is None:
                Hinv = torch.eye(in_f, device=w.device, dtype=torch.float32)

            Q_int = torch.zeros((out_f, in_f), device=w.device, dtype=torch.uint8)
            for i1 in range(0, in_f, block_size):
                i2 = min(i1 + block_size, in_f)
                count = i2 - i1

                W1 = w[:, i1:i2].clone()
                Q1_int = torch.zeros((out_f, count), device=w.device, dtype=torch.uint8)
                Err1 = torch.zeros_like(W1)
                Hinv1 = Hinv[i1:i2, i1:i2]

                for j in range(count):
                    col = i1 + j
                    g = g_idx_ordered[col]
                    s = scales_2d[:, g]
                    z = zeros_2d[:, g]

                    w_col = W1[:, j]
                    q_int = torch.round(w_col / s + z).clamp(0, 15)
                    q_val = (q_int - z) * s
                    Q1_int[:, j] = q_int.to(torch.uint8)

                    d = Hinv1[j, j].clamp(min=1e-6)
                    err = (w_col - q_val) / d
                    Err1[:, j] = err
                    if j + 1 < count:
                        W1[:, j + 1:] -= err.unsqueeze(1) * Hinv1[j, j + 1:].unsqueeze(0)

                Q_int[:, i1:i2] = Q1_int
                if i2 < in_f:
                    w[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]

            if inv_perm is not None:
                Q_int = Q_int[:, inv_perm]

            w_hat = (
                (Q_int.float().reshape(out_f, n_groups, g_size) - zeros) * scales
            ).reshape(out_f, in_f)
            mse_sum += ((x_cal @ w_orig.t()) - (x_cal @ w_hat.t())).pow(2).mean().item()
            del x_cal, H, Hinv, w_hat

        qweight = (Q_int[:, 0::2] | (Q_int[:, 1::2] << 4)).contiguous()
        gptq_layer = PackedW4Linear(
            qweight=qweight,
            scales=scales.to(dtype).contiguous(),
            zeros=zeros.to(torch.uint8).contiguous(),
            bias=mod.bias.to(dtype) if mod.bias is not None else None,
            in_features=in_f,
            out_features=out_f,
            group_size=g_size,
            inv_channel_scale=None,
        )
        _set_submodule(model, name, gptq_layer)
        del w_orig, w, Q_int, scales, zeros, mod

        if idx % 60 == 0 or idx == len(target_linears):
            torch.cuda.empty_cache()
            print(f"  [GPTQ] Quantized {idx}/{len(target_linears)} layers...")

    gc.collect()
    torch.cuda.empty_cache()
    elapsed = time.perf_counter() - t0
    avg_mse = mse_sum / len(target_linears)
    print(f"[GPTQ] Done in {elapsed:.1f}s | Mean Layer Output MSE: {avg_mse:.5f}")
    return model, {"quant_time": elapsed, "avg_mse": avg_mse}


@torch.no_grad()
def awq_quantize_llamagen(
    model: nn.Module,
    calib_data: dict,
    group_size: int = 128,
    n_grid: int = 20,
    dtype: torch.dtype = torch.bfloat16,
):
    """In-place W4A16 AWQ quantization (activation-aware per-channel alpha grid search)."""
    model.eval()
    target_linears = _get_target_linears(model)
    alphas = [i / n_grid for i in range(n_grid + 1)]
    mse_sum = 0.0
    chosen_alphas = []
    t0 = time.perf_counter()

    for idx, (name, mod) in enumerate(target_linears.items(), start=1):
        w_fp32 = mod.weight.detach().float()
        out_f, in_f = w_fp32.shape
        g_size = _pick_group_size(in_f, group_size)

        x_cpu = calib_data["samples"].get(name)
        x_mean_cpu = calib_data["act_means"].get(name)

        if x_cpu is None or x_mean_cpu is None:
            best_scale = torch.ones(in_f, device=w_fp32.device, dtype=torch.float32)
            best_alpha = 0.0
        else:
            x_mean = x_mean_cpu.to(device=w_fp32.device, dtype=torch.float32)
            x_cal = x_cpu.to(device=w_fp32.device, dtype=torch.float32)
            y_ref = x_cal @ w_fp32.t()

            best_loss = float("inf")
            best_scale = torch.ones(in_f, device=w_fp32.device, dtype=torch.float32)
            best_alpha = 0.0

            for alpha in alphas:
                if alpha == 0.0:
                    s = torch.ones_like(x_mean)
                else:
                    s = x_mean.pow(alpha).clamp(min=1e-4)
                    s = s / torch.sqrt(s.max() * s.min()).clamp(min=1e-4)

                w_hat, _, _, _ = _pseudo_quantize_groupwise_w4(w_fp32 * s.unsqueeze(0), g_size)
                y_hat = (x_cal / s.unsqueeze(0)) @ w_hat.t()
                loss = (y_ref - y_hat).pow(2).mean().item()

                if loss < best_loss:
                    best_loss = loss
                    best_scale = s
                    best_alpha = alpha

            mse_sum += best_loss
            del x_cal, y_ref, x_mean

        chosen_alphas.append(best_alpha)
        _, q, scales, zeros = _pseudo_quantize_groupwise_w4(
            w_fp32 * best_scale.unsqueeze(0), g_size
        )
        q_flat = q.to(torch.uint8).reshape(out_f, in_f)
        qweight = (q_flat[:, 0::2] | (q_flat[:, 1::2] << 4)).contiguous()

        awq_layer = PackedW4Linear(
            qweight=qweight,
            scales=scales.to(dtype).contiguous(),
            zeros=zeros.to(torch.uint8).contiguous(),
            bias=mod.bias.to(dtype) if mod.bias is not None else None,
            in_features=in_f,
            out_features=out_f,
            group_size=g_size,
            inv_channel_scale=(1.0 / best_scale).to(dtype).contiguous(),
        )
        _set_submodule(model, name, awq_layer)
        del w_fp32, q, q_flat, scales, zeros, mod

        if idx % 60 == 0 or idx == len(target_linears):
            torch.cuda.empty_cache()
            print(f"  [AWQ] Quantized {idx}/{len(target_linears)} layers...")

    gc.collect()
    torch.cuda.empty_cache()
    elapsed = time.perf_counter() - t0
    avg_mse = mse_sum / len(target_linears)
    mean_alpha = sum(chosen_alphas) / len(chosen_alphas)
    print(
        f"[AWQ] Done in {elapsed:.1f}s | Avg alpha={mean_alpha:.2f} | "
        f"Mean Layer Output MSE: {avg_mse:.5f}"
    )
    return model, {"quant_time": elapsed, "avg_mse": avg_mse, "mean_alpha": mean_alpha}

# %%
CLASS_LABELS = [207, 360, 387, 974]  # Golden Retriever, Otter, Lesser Panda, Geyser
CLASS_NAMES  = ["Golden Retriever", "Otter", "Lesser Panda", "Geyser"]
SEED         = 42
CFG_SCALE    = 4.0
MAX_TOKENS   = LATENT_SIZE ** 2      # 576 for 384x384
GROUP_SIZE   = 128

c_indices = torch.tensor(CLASS_LABELS, device=device)


def model_weight_gb(model: nn.Module) -> float:
    total = sum(p.numel() * p.element_size() for p in model.parameters())
    total += sum(
        b.numel() * b.element_size()
        for name, b in model.named_buffers()
        if not any(k in name for k in ("kv_cache", "freqs_cis", "causal_mask"))
    )
    return total / 1e9


@torch.no_grad()
def benchmark_generation(model: nn.Module, label: str):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    weight_gb = model_weight_gb(model)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    tokens = generate(
        model,
        c_indices,
        MAX_TOKENS,
        cfg_scale=CFG_SCALE,
        cfg_interval=-1,
        temperature=1.0,
        top_k=2000,
        top_p=1.0,
        sample_logits=True,
    )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated() / 1e9

    B = len(CLASS_LABELS)
    sec_per_img = elapsed / B
    tok_per_sec = (B * MAX_TOKENS) / elapsed

    qzshape = [B, CODEBOOK_EMBED_DIM, LATENT_SIZE, LATENT_SIZE]
    imgs = vq_model.decode_code(tokens, qzshape)
    imgs = (
        torch.clamp(127.5 * imgs + 128.0, 0, 255)
        .permute(0, 2, 3, 1)
        .to("cpu", dtype=torch.uint8)
        .numpy()
    )

    print(
        f"{label} | Weight VRAM: {weight_gb:.2f} GB | Peak VRAM: {peak_gb:.2f} GB | "
        f"Total: {elapsed:.2f}s | Sec/Img: {sec_per_img:.2f}s | Tok/s: {tok_per_sec:.1f}"
    )
    return {
        "label": label,
        "weight_gb": weight_gb,
        "peak_gb": peak_gb,
        "elapsed": elapsed,
        "sec_per_img": sec_per_img,
        "tok_per_sec": tok_per_sec,
        "tokens": tokens.cpu(),
        "imgs": imgs,
    }


def reload_clean_bf16():
    global target_model
    if "target_model" in globals() and target_model is not None:
        del target_model
    gc.collect()
    torch.cuda.empty_cache()
    target_model = load_gpt(TARGET_ARCH, os.path.join(CKPT_DIR, TARGET_CKPT))
    return target_model


# Ensure target_model starts from clean BF16 weights (in case a prior cell quantized it)
if any(
    isinstance(m, PackedW4Linear) or m.__class__.__name__ == "AWQLinear"
    for m in target_model.modules()
):
    reload_clean_bf16()

# 1. Capture ONE shared calibration set (64 steps x 8 CFG rows = 512 tokens/layer)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
calib_data = capture_calibration_data(
    target_model,
    calib_fn=lambda m: generate(
        m,
        c_indices,
        max_new_tokens=64,
        cfg_scale=CFG_SCALE,
        cfg_interval=-1,
        temperature=1.0,
        top_k=2000,
        top_p=1.0,
        sample_logits=True,
    ),
    max_calib_tokens=512,
    dtype=DTYPE,
)

# 2. Quantize & Benchmark GPTQ (W4A16, g128, act_order=True)
target_model, gptq_stats = gptq_quantize_llamagen(
    target_model,
    calib_data,
    group_size=GROUP_SIZE,
    block_size=128,
    percdamp=0.01,
    act_order=True,
    dtype=DTYPE,
)
gptq_res = benchmark_generation(target_model, f"GPTQ W4A16 ({TARGET_ARCH}, g{GROUP_SIZE})")

# 3. Reload clean BF16 weights -> Quantize & Benchmark AWQ (W4A16, g128)
reload_clean_bf16()
target_model, awq_stats = awq_quantize_llamagen(
    target_model,
    calib_data,
    group_size=GROUP_SIZE,
    n_grid=20,
    dtype=DTYPE,
)
awq_res = benchmark_generation(target_model, f"AWQ W4A16 ({TARGET_ARCH}, g{GROUP_SIZE})")

# Free CPU calibration buffer
del calib_data
gc.collect()

# 4. Head-to-head GPTQ vs. AWQ metrics table
tok_match = (gptq_res["tokens"] == awq_res["tokens"]).float().mean().item() * 100.0
diff = gptq_res["imgs"].astype(np.float32) - awq_res["imgs"].astype(np.float32)
mae = float(np.abs(diff).mean())
mse = float((diff ** 2).mean())
psnr = float("inf") if mse == 0 else 10.0 * np.log10((255.0 ** 2) / mse)
mse_winner = "GPTQ" if gptq_stats["avg_mse"] < awq_stats["avg_mse"] else "AWQ"

print("\n" + "=" * 76)
print(f"{'Metric':<30} | {'GPTQ W4A16 (g128)':>19} | {'AWQ W4A16 (g128)':>19}")
print("-" * 76)
print(f"{'Quantization Time (s)':<30} | {gptq_stats['quant_time']:>19.2f} | {awq_stats['quant_time']:>19.2f}")
print(f"{'Mean Layer Output MSE (↓)':<30} | {gptq_stats['avg_mse']:>19.5f} | {awq_stats['avg_mse']:>19.5f}")
print(f"{'Model Weight VRAM (GB)':<30} | {gptq_res['weight_gb']:>19.2f} | {awq_res['weight_gb']:>19.2f}")
print(f"{'Peak Inference VRAM (GB)':<30} | {gptq_res['peak_gb']:>19.2f} | {awq_res['peak_gb']:>19.2f}")
print(f"{'Total Generation Time (s)':<30} | {gptq_res['elapsed']:>19.2f} | {awq_res['elapsed']:>19.2f}")
print(f"{'Sec / Image (s)':<30} | {gptq_res['sec_per_img']:>19.2f} | {awq_res['sec_per_img']:>19.2f}")
print(f"{'Throughput (tok/s)':<30} | {gptq_res['tok_per_sec']:>19.1f} | {awq_res['tok_per_sec']:>19.1f}")
print("-" * 76)
print(
    f"Lower Layer Reconstruction MSE: {mse_winner} | "
    f"GPTQ vs AWQ Token Match: {tok_match:.2f}% | Pixel MAE: {mae:.2f}/255 | PSNR: {psnr:.2f} dB"
)
print("=" * 76)

# 5. Visual comparison: Row 1 = GPTQ, Row 2 = AWQ
B = len(CLASS_LABELS)
fig, axes = plt.subplots(2, B, figsize=(3.6 * B, 7.2))
for i in range(B):
    axes[0, i].imshow(gptq_res["imgs"][i])
    axes[0, i].set_title(f"{CLASS_NAMES[i]}\n(GPTQ W4A16)", fontsize=10)
    axes[0, i].axis("off")

    axes[1, i].imshow(awq_res["imgs"][i])
    axes[1, i].set_title(f"{CLASS_NAMES[i]}\n(AWQ W4A16)", fontsize=10)
    axes[1, i].axis("off")

fig.suptitle(f"{TARGET_ARCH} ({IMAGE_SIZE}x{IMAGE_SIZE}): GPTQ vs. AWQ (W4A16, g{GROUP_SIZE})", fontsize=13)
plt.tight_layout()
save_path = os.path.join(OUT_DIR, f"compare_gptq_vs_awq_{TARGET_ARCH}.png")
plt.savefig(save_path, dpi=150, bbox_inches="tight")
plt.show()
print("Saved comparison figure to:", save_path)

# %%
@torch.no_grad()
def get_teacher_forcing_logits(model: nn.Module, c_idx: torch.Tensor, tokens: torch.Tensor):
    # cond_idx (1 token) + tokens[:, :-1] (575 tokens) = 576 positions total
    seq_len = tokens.shape[1]
    input_pos = torch.arange(seq_len, device=tokens.device, dtype=torch.long)
    logits, _ = model(idx=tokens[:, :-1], cond_idx=c_idx, input_pos=input_pos, mask=None)
    return logits.float()


@torch.no_grad()
def evaluate_quant_vs_bf16(q_logits: torch.Tensor, ref_logits: torch.Tensor, target_tokens: torch.Tensor):
    """Computes KL divergence, NLL/PPL, and Top-1/Top-5 agreement vs. BF16."""
    ref_probs = F.softmax(ref_logits, dim=-1)
    ref_log_probs = F.log_softmax(ref_logits, dim=-1)
    q_log_probs = F.log_softmax(q_logits, dim=-1)

    # Per-token KL(BF16 || Quant): [B, T]
    kl_per_tok = (ref_probs * (ref_log_probs - q_log_probs)).sum(dim=-1)
    # Per-token NLL on ground-truth BF16 tokens: [B, T]
    nll_per_tok = F.cross_entropy(
        q_logits.reshape(-1, q_logits.size(-1)),
        target_tokens.reshape(-1),
        reduction="none",
    ).reshape_as(target_tokens)

    ref_top1 = ref_logits.argmax(dim=-1)
    q_top1 = q_logits.argmax(dim=-1)
    q_top5 = q_logits.topk(5, dim=-1).indices

    top1_match = (q_top1 == ref_top1).float().mean().item() * 100.0
    top5_match = (q_top5 == ref_top1.unsqueeze(-1)).any(dim=-1).float().mean().item() * 100.0

    return {
        "kl_all": kl_per_tok.mean().item(),
        "kl_early_64": kl_per_tok[:, :64].mean().item(),
        "kl_late_512": kl_per_tok[:, 64:].mean().item(),
        "nll": nll_per_tok.mean().item(),
        "ppl": float(np.exp(nll_per_tok.mean().item())),
        "top1_match": top1_match,
        "top5_match": top5_match,
    }


# 1. Start from clean BF16, generate reference 576-token sequences, and get BF16 logits
reload_clean_bf16()
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

ref_tokens = generate(
    target_model, c_indices, MAX_TOKENS,
    cfg_scale=CFG_SCALE, cfg_interval=-1,
    temperature=1.0, top_k=2000, top_p=1.0, sample_logits=True,
).long()
# Disable KV cache before full-sequence forward pass if needed
for m in target_model.modules():
    if hasattr(m, "kv_cache"):
        m.kv_cache = None

ref_logits = get_teacher_forcing_logits(target_model, c_indices, ref_tokens).cpu()
bf16_nll = F.cross_entropy(
    ref_logits.reshape(-1, ref_logits.size(-1)),
    ref_tokens.cpu().reshape(-1),
).item()
bf16_ppl = float(np.exp(bf16_nll))

# 2. Capture calibration data (same as before)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
calib_data = capture_calibration_data(
    target_model,
    calib_fn=lambda m: generate(
        m, c_indices, max_new_tokens=64,
        cfg_scale=CFG_SCALE, cfg_interval=-1,
        temperature=1.0, top_k=2000, top_p=1.0, sample_logits=True,
    ),
    max_calib_tokens=512,
    dtype=DTYPE,
)

# 3. Evaluate GPTQ vs BF16
target_model, _ = gptq_quantize_llamagen(target_model, calib_data, group_size=GROUP_SIZE, dtype=DTYPE)
for m in target_model.modules():
    if hasattr(m, "kv_cache"):
        m.kv_cache = None
gptq_logits = get_teacher_forcing_logits(target_model, c_indices, ref_tokens).cpu()
gptq_eval = evaluate_quant_vs_bf16(gptq_logits, ref_logits, ref_tokens.cpu())
del gptq_logits

# 4. Reload clean BF16 -> Evaluate AWQ vs BF16
reload_clean_bf16()
target_model, _ = awq_quantize_llamagen(target_model, calib_data, group_size=GROUP_SIZE, dtype=DTYPE)
for m in target_model.modules():
    if hasattr(m, "kv_cache"):
        m.kv_cache = None
awq_logits = get_teacher_forcing_logits(target_model, c_indices, ref_tokens).cpu()
awq_eval = evaluate_quant_vs_bf16(awq_logits, ref_logits, ref_tokens.cpu())
del awq_logits, ref_logits, calib_data
gc.collect()
torch.cuda.empty_cache()

# 5. Print Quantitative Fidelity Table
print("\n" + "=" * 78)
print(f"{'Metric (vs. BF16 Ground Truth)':<34} | {'GPTQ W4A16':>18} | {'AWQ W4A16':>18}")
print("-" * 78)
print(f"{'KL Divergence — All 576 toks (↓)':<34} | {gptq_eval['kl_all']:>18.4f} | {awq_eval['kl_all']:>18.4f}")
print(f"{'KL Divergence — Early 0-64 (↓)':<34} | {gptq_eval['kl_early_64']:>18.4f} | {awq_eval['kl_early_64']:>18.4f}")
print(f"{'KL Divergence — Late 64-576 (↓)':<34} | {gptq_eval['kl_late_512']:>18.4f} | {awq_eval['kl_late_512']:>18.4f}")
print(f"{'Perplexity (BF16 = ' + f'{bf16_ppl:.2f}) (↓)':<34} | {gptq_eval['ppl']:>18.2f} | {awq_eval['ppl']:>18.2f}")
print(f"{'Top-1 Logit Match vs BF16 (↑)':<34} | {gptq_eval['top1_match']:>17.2f}% | {awq_eval['top1_match']:>17.2f}%")
print(f"{'Top-5 Logit Match vs BF16 (↑)':<34} | {gptq_eval['top5_match']:>17.2f}% | {awq_eval['top5_match']:>17.2f}%")
print("=" * 78)

