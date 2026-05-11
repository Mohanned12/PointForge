# PointForge 🔷
### 3D Point Cloud Completion via Improved GAN Inversion

<p align="center">
  <img src="teaser.png" alt="PointForge Results" width="800"/>
</p>

<p align="center">
  <a href="#-whats-new">What's New</a> •
  <a href="#-project-structure">Structure</a> •
  <a href="#-setup">Setup</a> •
  <a href="#-dataset">Dataset</a> •
  <a href="#-run">Run</a> •
  <a href="#-results">Results</a> •
  <a href="#-acknowledgement">Acknowledgement</a>
</p>

---

## 👤 Author
**Mohanned**  
Based on: [ShapeInversion](https://github.com/junzhezhang/shape-inversion) (Junzhe Zhang et al., CVPR 2021)  
License: MIT — original © Junzhe Zhang et al. | modifications © Mohanned

---

## 🚀 What's New

PointForge is an improved version of ShapeInversion with the following contributions:

| # | Change | File |
|---|---|---|
| 1 | PyTorch 2.x compatibility — removed `Variable()`, `volatile`, `np.asscalar` | all files |
| 2 | **Self-Attention** (`PointForgeAttention`) in Generator at deep layers | `model/pointforge_gcn.py` |
| 3 | **BatchNorm** in Discriminator layers for stable training | `model/pointforge_network.py` |
| 4 | **Dropout** in Discriminator final layer to prevent overfitting | `model/pointforge_network.py` |
| 5 | **Multi-scale pooling** (max + avg) in Discriminator | `model/pointforge_network.py` |
| 6 | **PointForgeEncoder** — PointNet encoder for fast latent code initialization | `pointforge_inversion.py` |
| 7 | **Density-aware Chamfer Loss** (DCD) — better point distribution quality | `pointforge_losses.py` |
| 8 | **Smoothness Loss** — enforces uniform surface density | `pointforge_losses.py` |
| 9 | **LR Schedulers** (StepLR every 500 epochs) | `pointforge_train.py` |
| 10 | **Auto-resume** from latest checkpoint on disconnect | `pointforge_train.py` |
| 11 | **Progressive coarse-to-fine completion** (256 → 512 → 2048 pts) | `pointforge_inversion.py` |
| 12 | **W&B logging** — loss curves + 3D shape visualization | train + inversion |
| 13 | **Data augmentation** — random rotation + jitter (`--augment True`) | `pointforge_args.py` |
| 14 | **ModelNet40** dataset support | `pointforge_args.py` |
| 15 | Author headers in all files | all files |

---

## 📁 Project Structure

```
PointForge/
│
├── pointforge_train.py          # Pretraining script (TreeGAN → PointForge)
├── pointforge_trainer.py        # Main inversion entry point
├── pointforge_inversion.py      # Core inversion + progressive completion logic
├── pointforge_losses.py         # DCD, Smoothness, GAN losses
├── pointforge_args.py           # All arguments
│
├── model/
│   ├── pointforge_network.py    # PointForgeGenerator + PointForgeDiscriminator
│   └── pointforge_gcn.py        # PointForgeGCN + PointForgeAttention
│
├── utils/
│   └── pointforge_utils.py      # Utility functions
│
├── external/
│   └── ChamferDistancePytorch/  # Chamfer distance CUDA extension
│
├── evaluation/                  # FPD statistics for evaluation
├── pretrained_models/           # Pretrained PointForge checkpoints
└── data/                        # Dataset folder
```

---

## ⚙️ Setup

### Option A — Google Colab (Recommended)
Use the provided `PointForge_FULL.ipynb` notebook. It sets up everything automatically.

1. Upload `PointForge_FULL.ipynb` to [colab.research.google.com](https://colab.research.google.com)
2. Set runtime → **T4 GPU**
3. Run all cells top to bottom

### Option B — Local Setup

```bash
# Create environment
conda create -n pointforge python=3.9
conda activate pointforge

# Install PyTorch 2.x
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Install dependencies
pip install plyfile h5py matplotlib scipy wandb

# Build Chamfer Distance CUDA extension
cd external/ChamferDistancePytorch/chamfer3D && python setup.py install && cd ../../..
cd external/ChamferDistancePytorch/chamfer2D && python setup.py install && cd ../../..
cd external/ChamferDistancePytorch/chamfer5D && python setup.py install && cd ../../..

# Login to W&B for logging
wandb login
```

---

## 📦 Dataset

### CRN Dataset (Recommended)
The CRN dataset is derived from ShapeNet and is the main benchmark used.

**Direct download link:**
```
https://drive.google.com/file/d/1MzVZLhXOgfaLZjn1jDrwuiCB-XCfaB-w/view?usp=sharing
```

**Download in Google Colab:**
```python
!pip install -q gdown
!gdown --id 1MzVZLhXOgfaLZjn1jDrwuiCB-XCfaB-w -O /content/data/crn.zip
!unzip -q /content/data/crn.zip -d /content/data/
```

### Pretrained Models
Download pretrained PointForge/TreeGAN models:

- **Google Drive:** https://drive.google.com/drive/folders/1FA29POuh5hlg50ulCxSMjCImbgI6wxvR
- **Baidu Cloud:** https://pan.baidu.com/s/1VkRSHuS8hpbcXPzvnN1LfQ (password: `w1n9`)

**Download in Google Colab:**
```python
!pip install -q gdown
!gdown --folder https://drive.google.com/drive/folders/1FA29POuh5hlg50ulCxSMjCImbgI6wxvR \
       -O ./pretrained_models/
```

### Other Supported Datasets
| Dataset | Source |
|---|---|
| CRN (ShapeNet virtual scans) | [Link](https://drive.google.com/file/d/1MzVZLhXOgfaLZjn1jDrwuiCB-XCfaB-w/view) |
| PF-Net (ball-holed shapes) | [Link](https://github.com/zztianzz/PF-Net-Point-Fractal-Network) |
| PartNet | [Link](https://github.com/ChrisWu1997/Multimodal-Shape-Completion) |
| KITTI / MatterPort3D / ScanNet | [Link](https://github.com/xuelin-chen/pcl2pcl-gan-pub) |
| ModelNet40 | Added in PointForge |

---

## ▶️ Run

### 1. Pretrain PointForge Generator

```bash
python pointforge_train.py \
  --dataset_path ./data/ \
  --class_choice chair \
  --split train \
  --epochs 2000 \
  --lr 1e-4 \
  --batch_size 128 \
  --knn_loss True \
  --knn_scalar 0.2 \
  --ckpt_path ./checkpoints/chair \
  --FPD_path ./evaluation/pre_statistics_chair.npz \
  --augment True
```

### 2. Shape Completion

```bash
python pointforge_trainer.py \
  --dataset CRN \
  --dataset_path ./data/ \
  --class_choice chair \
  --split test \
  --inversion_mode completion \
  --mask_type k_mask \
  --ckpt_load pretrained_models/chair.pt \
  --save_inversion_path ./results/CRN_chair_completion \
  --iterations 200 200 200 200 \
  --G_lrs 2e-7 1e-6 1e-6 2e-7 \
  --p2f_chamfer \
  --progressive_complete
```

### 3. Shape Diversity (Multiple Valid Completions)

```bash
python pointforge_trainer.py \
  --dataset CRN \
  --dataset_path ./data/ \
  --class_choice chair \
  --inversion_mode diversity \
  --n_outputs 10 \
  --ckpt_load pretrained_models/chair.pt \
  --save_inversion_path ./results/CRN_chair_diversity
```

### 4. Shape Morphing

```bash
python pointforge_trainer.py \
  --dataset CRN \
  --dataset_path ./data/ \
  --class_choice chair \
  --inversion_mode morphing \
  --ckpt_load pretrained_models/chair.pt \
  --save_inversion_path ./results/CRN_chair_morphing
```

### 5. Shape Jittering

```bash
python pointforge_trainer.py \
  --dataset CRN \
  --dataset_path ./data/ \
  --class_choice plane \
  --inversion_mode jittering \
  --iterations 30 30 30 30 \
  --ckpt_load pretrained_models/plane.pt \
  --save_inversion_path ./results/CRN_plane_jittering
```

### 6. Evaluate Results

```bash
# With ground truth (CRN dataset)
python eval_completion.py \
  --eval_with_GT true \
  --saved_results_path ./results/CRN_chair_completion

# Without ground truth (real scans)
python eval_completion.py \
  --eval_with_GT false \
  --saved_results_path ./results/KITTI_completion
```

---

## 🆕 PointForge-Specific Features

### Progressive Completion
Add `--progressive_complete` to any completion command to use coarse-to-fine inversion:
- Stage 1: completes at **256 points** (coarse)
- Stage 2: completes at **512 points** (medium)  
- Stage 3: completes at **2048 points** (fine)

### Data Augmentation
Add `--augment True` during pretraining to enable random rotation + point jitter.

### W&B Dashboard
After logging in with `wandb login`, every run automatically logs:
- `loss_G` and `loss_D` per epoch
- `cd_loss` per inversion iteration
- 3D completed shapes as interactive `Object3D` widgets

View your dashboard at: **https://wandb.ai/YOUR_USERNAME/PointForge**
