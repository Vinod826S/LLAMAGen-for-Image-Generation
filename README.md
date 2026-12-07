# No Free Lunch in Relaxed Speculative Decoding
### LANTERN and 4-bit Quantization on LlamaGen

Paper: [`paper/main.pdf`](paper/main.pdf).

We speed up class-conditional [LlamaGen](https://github.com/FoundationVision/LlamaGen) image generation
(GPT-XXL 1.4B "judge", 384×384, 576 tokens per image) on an 8 GB laptop GPU with

* **LANTERN** relaxed speculative decoding, using LlamaGen GPT-B (111M) as the drafter, and
* **4-bit weight-only quantization** of the judge (RTN, AWQ, GPTQ; implemented from scratch),

and then audit what the speed-up costs.

## Main results

| | |
|---|---|
| LANTERN (K=64, δ=0.05) | 576 → 128 judge passes, **3.3×** lower latency (RTX 4060 Laptop) |
| 4-bit judge | peak memory 5.0 → 2.9 GB; AWQ-4 is the most faithful quantizer |
| No-free-lunch proposition | any relaxed acceptance rule: TV(output, judge) ≥ α − α_exact; LANTERN attains equality |
| Teacher-forced predictor | predicts judge calls without generating images, within 4% of real runs |
| GPTQ calibration | overfits small calibration sets (26× held-out/calibration error gap with 1 image) and at best ties RTN |
| ImageNet, CFG 4 | FID barely separates drafter, judge and LANTERN, quantized judges even get *better* 10k-image FID (7.9 vs 8.6) |
| ImageNet, CFG 1.75 (FID-optimal) | LANTERN accepts 99% of drafts and falls to drafter quality: FID 44.1 vs 38.9 (judge) / 44.2 (drafter), top-1 73.7 vs 87.5 / 70.1 |
| Sample size | at 20 images, FID ranks the 111M drafter *above* the 1.4B judge |

## Compute usage

| Platform | Hardware | Used for | Time and cost |
|---|---|---|---|
| Laptop (Local) | RTX 4060 Laptop (8 GB VRAM), Ryzen 7 8845HS, 32 GB RAM, BF16 | fidelity of 13 quantization configs, LANTERN sweep, real speculative runs, timing, self-speculation, LANTERN-BF16 at CFG 4 (1k images) | 8.9 h for the 1k LANTERN set (31.9 s/img) |
| Modal | A100-40GB | 10k-image AR sets (GPT-B 0.21, XXL BF16 1.59, AWQ-4 2.13, GPTQ-4 2.29 s/img), calibration sweep ($0.88) | ~$44 total | $30 free credits provided by the platform
| Modal | T4 | ImageNet FID/IS/P/R and ViT top-1 | (included above) |
| Kaggle | 2× T4, FP16 | LANTERN with AWQ-4/GPTQ-4 judges at CFG 4 (1k each); CFG-1.75 study and CFG sweep | ~18 GPU-hours (free tier) |

## Repository layout

```
code/
  report_lib.py        shared library: model loading, teacher-forced metrics, LANTERN acceptance,
                       RTN/AWQ/GPTQ + packed 4-bit layers, speculative and AR generation
  run_experiments.py   laptop experiments: fidelity of 13 quantization configs, LANTERN (K, δ) sweep,
                       real speculative runs, timing, self-speculation, small-N quality
  calib_sweep.py       GPTQ/AWQ calibration-size sweep (overfitting test)
  spec_worker.py       large-N speculative (LANTERN / exact) generation, resumable, multi-GPU claiming
  ar_worker.py         large-N plain autoregressive generation, resumable
  cfg_sweep.py         effect of the guidance scale on acceptance, distortion and quantization error
  modal_ar.py          Modal (A100/T4) pipeline: 10k-image AR sets, ImageNet FID/IS/P/R, ViT top-1, curves
  kaggle_eval.py       class-matched ImageNet evaluation (used on Kaggle)
  LLAMAGen_First_Code.py  original exploratory notebook as a script (source of the class presentation results)
notebooks/
  kaggle_lantern.ipynb LANTERN with AWQ-4 / GPTQ-4 judges, 1k images each (Kaggle 2×T4)
  kaggle_cfg175.ipynb  CFG-1.75 study + CFG sweep (Kaggle 2×T4)
results/
  laptop/              JSON results of run_experiments.py (+ log)
  calib_sweep/         calibration-size sweep
  imagenet_cfg4/       ImageNet metrics, CFG 4 (10k AR sets; 1k class-matched incl. LANTERN)
  imagenet_cfg1.75/    ImageNet metrics, CFG 1.75 (1k class-matched) and the CFG sweep
paper/                 LaTeX source; scripts/ regenerate every figure and table from results/
```

## Reproducing

```bash
git clone https://github.com/FoundationVision/LlamaGen
export LLAMAGEN_REPO=/path/to/LlamaGen LLAMAGEN_CKPT=/path/to/checkpoints   # c2i_XXL_384.pt, c2i_B_384.pt, vq_ds16_c2i.pt
cd code
python run_experiments.py                       # laptop experiments -> outputs/report/
python spec_worker.py --method lantern_bf16 --n 1000 --calib outputs/report/refs/tokens.pt
modal run --detach modal_ar.py --step gen --n 10000 && modal run modal_ar.py --step eval
```

## Vocabulary

| Short form | Full form |
|---|---|
| AR | Autoregressive |
| SD | Speculative Decoding |
| LANTERN | LAtent Neighbor TEmporal Relaxation for speculative decoding (relaxed SD for images) |
| CFG | Classifier-Free Guidance |
| VQ | Vector Quantization |
| PTQ | Post-Training Quantization |
| RTN | Round-To-Nearest |
| GPTQ | Generative Pre-trained Transformer Quantization |
| AWQ | Activation-aware Weight Quantization |
| W4 / W3 | 4-bit / 3-bit Weights |
| BF16 | Brain Floating Point, 16-bit |
| FP16 / FP32 | Floating Point, 16-bit / 32-bit |
| GPT-B / GPT-XXL | LlamaGen's Base (111M) / Extra-Extra-Large (1.4B) models |
| KL | Kullback–Leibler divergence |
| TV | Total Variation distance |
| FID | Fréchet Inception Distance |
| sFID | spatial Fréchet Inception Distance |
| IS | Inception Score |
| ViT | Vision Transformer |
| ADM | Ablated Diffusion Model (OpenAI's ImageNet evaluator) |
| KV cache | Key–Value cache |
| PPL | Perplexity |
