# PointForge 🔷
### 3D Point Cloud Completion via Improved GAN Inversion

**Author:** Mohanned
**Based on:** [ShapeInversion](https://github.com/junzhezhang/shape-inversion) (CVPR 2021)

## Improvements over Original
| Change | File |
|---|---|
| PyTorch 2.x compatibility (Variable, volatile, np.asscalar) | all files |
| Self-Attention in Generator at deep layers | pointforge_gcn.py |
| BatchNorm + Dropout in Discriminator | pointforge_network.py |
| Multi-scale pooling (max+avg) in Discriminator | pointforge_network.py |
| PointForgeEncoder for fast latent init | pointforge_inversion.py |
| Density-aware Chamfer Loss (DCD) | pointforge_losses.py |
| Smoothness Loss | pointforge_losses.py |
| LR Schedulers (StepLR) | pointforge_train.py |
| Auto-resume from latest checkpoint | pointforge_train.py |
| Progressive coarse-to-fine completion | pointforge_inversion.py |
| W&B logging (losses + 3D shapes) | train + inversion |
| ModelNet40 + augmentation support | pointforge_args.py |

## Project Structure
```
PointForge/
├── pointforge_train.py
├── pointforge_trainer.py
├── pointforge_inversion.py
├── pointforge_losses.py
├── pointforge_args.py
├── model/
│   ├── pointforge_network.py
│   └── pointforge_gcn.py
└── utils/
    └── pointforge_utils.py
```

## Run
```bash
# Train
python pointforge_train.py --dataset_path ./data/ --class_choice chair --split train --augment True

# Complete shapes
python pointforge_trainer.py --dataset CRN --dataset_path ./data/ --class_choice chair \
  --inversion_mode completion --mask_type k_mask --progressive_complete
```

## License
MIT — original © Junzhe Zhang et al. | modifications © Mohanned
