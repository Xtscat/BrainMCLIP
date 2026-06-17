# BrainMCLIP

End-to-end pipeline for reconstructing natural images from fMRI brain signals: maps fMRI voxels to CLIP embedding space, then reconstructs images via Versatile Diffusion. Uses the [NSD](https://naturalscenesdataset.org/) dataset.

---

## 1. Environment Setup

```bash
# Install pixi (if not already installed)
curl -fsSL https://pixi.sh/install.sh | bash

# Create environment
pixi install

# OpenAI CLIP is a git dependency — install manually
pixi run install-clip

# Activate environment
pixi shell
```

> Requires CUDA 12.1 + PyTorch 2.3.1.

---

## 2. Training

Edit the path variables at the top of each script (`data_path`, `ckpt_folder`, `model_cache_dir`, `subj`, etc.), then run:

```bash
# Train text branch (fMRI → CLIP Text)
bash scripts/train_text.sh

# Train image branch (fMRI → CLIP Image)
bash scripts/train_image.sh
```

Checkpoints are saved under `{ckpt_folder}/{model_name}/subj0{subj}/`.

---

## 3. Inference / Reconstruction

Update the config at the top of `scripts/recon.sh` (model names, paths, etc.), then run:

```bash
bash scripts/recon.sh
```

> The reconstruction section is commented out by default. Uncomment it if you need to regenerate images.

Output directory:
```
recon_images/subj01/
├── 0.png       # comparison (original vs reconstruction)
├── 0_img.pt    # original image tensor
├── 0_rec.pt    # best reconstruction tensor
└── ...
```

---

## 4. Evaluation

Shares the same `scripts/recon.sh` script — only the evaluation part is active by default:

```bash
bash scripts/recon.sh
```
