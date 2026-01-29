# Transfer Learning Hierarchical Classification Project

This project implements a two-stage (super-class → sub-class) hierarchical classification system for bird/dog/reptile categories and supports open set recognition. The backbone can be ConvNeXt or ViT, and the project provides a complete pipeline for training, evaluation, and visualization.

## Directory Structure

```text
4776TransferLearningProject/
├── TrainAndTestData/           # Dataset (CSV + extracted images; .zip also supported)
│   ├── train_data.csv          # Training labels: image, superclass_index, subclass_index, description
│   ├── train_images/           # Training image directory (or legacy train_images.zip)
│   ├── test_images/            # Test image directory (or legacy test_images.zip)
│   ├── superclass_mapping.csv  # super-class ID ↔ name
│   └── subclass_mapping.csv    # sub-class ID ↔ name
├── scripts/
│   ├── dataset_loader.py       # HierarchicalImageDataset, supports dir/Zip + train/test modes
│   ├── train_convnext.py       # ConvNeXt training script (val split, logs, plots, metrics)
│   ├── train_vit.py            # ViT training script, same functionality as ConvNeXt version
│   ├── evaluate.py             # Inference + optional train-set accuracy + OpenMax
│   └── visualize_results.py    # Visualizations (confusion matrices, open-set ROC, confidence, etc.)
├── models/
│   ├── model.py                # HierarchicalClassifier (ConvNeXt/ViT backbone + super/sub heads)
│   └── open_set.py             # OpenMax implementation
├── utils/
│   ├── utils.py                # Random seeds, CSV logging, class mappings, accuracy, etc.
│   └── metrics.py              # Reusable hierarchical metrics (super/sub pipeline & oracle)
├── logs/                       # Training logs, visualizations, metric JSONs, prediction files
├── saved_models/               # Saved model weights
└── README.md                   # This document
```

## Core Modules

### `scripts/dataset_loader.py`
- `HierarchicalImageDataset`: automatically recognizes directories or zip archives.  
  - Train mode returns `(image_tensor, super_id, sub_id)`.  
  - Test mode returns `(image_tensor, image_id)`.
- Supports nested directories and filters out invalid files such as `__MACOSX` and `._*`.

### `models/model.py`
- Backbones: ConvNeXt (`convnext_tiny/small`) and ViT (`vit_b_16/l_16`) from `torchvision.models`, with ImageNet pretraining enabled by default.
- `HierarchicalClassifier`:
  - `super_head`: linear layer for super-class prediction.
  - `sub_heads`: `ModuleDict` with one classifier per super-class; each only predicts its own sub-classes.
  - During training, the ground-truth super ID selects which second-stage head to use; during inference, the first-stage prediction decides the head.

### Training Scripts (`train_convnext.py` / `train_vit.py`)
- Shared features:
  - Support `--val-ratio` for automatic validation split; Stage 2 only uses the training subset.
  - Stage 1 logs train/val loss and accuracy for each epoch to `logs/training_log.csv` and stores the best weights.
  - Stage 2 trains one sub-head per super-class; `--finetune-stage2` can keep updating the backbone.
- Outputs:
  - Checkpoint: `saved_models/best_*.pth`
  - Loss curves: `logs/*_loss_curve.png`
  - Training summary JSON: `logs/*_metrics.json`
    - Hyperparameters: backbone, batch size, epochs, LR, val ratio, pretrained, finetune, etc.
    - Metrics: final Stage 1 accuracy, hierarchical super/sub accuracy, seen/novel splits, cross-entropy.
    - Efficiency: total training time, average epoch time, throughput, device name, max memory, etc.

### Evaluation Script (`scripts/evaluate.py`)
- Runs inference on `--test-images` (directory or zip) and writes `logs/predictions.csv`.
- With `--enable-openmax`, OpenMax is used for novel-class decisions.
- `--train-accuracy` plus `--metrics-json` runs evaluation on the training set (or a specified dataset) and saves super/sub overall and seen/novel accuracy and cross-entropy, making it easy to compare with JSON outputs.

### Visualization (`scripts/visualize_results.py`)
- Loads a checkpoint and the training set, and generates:
  - Super/sub confusion matrices (high-res, with numeric labels).
  - Per-super-class sub-class accuracy bar charts.
  - Open-set ROC curves and softmax confidence distributions.
- Outputs are saved under `logs/figures/`.

### Open Set (`models/open_set.py`)
- During training it accumulates per-class activations (MAVs) and fits Weibull distributions.  
- During inference it recalibrates softmax probabilities; low-confidence cases are treated as `novel`.

## Pipeline: From Training to Visualization

1. **Prepare environment**
   ```bash
   cd /path/to/4776TransferLearningProject
   # Make sure TrainAndTestData/train_images & test_images are extracted
   # (or point to zip files manually)
   ```

2. **Train ConvNeXt**
   ```bash
   python scripts/train_convnext.py \
       --val-ratio 0.2 \
       --batch-size 16 \
       --stage1-epochs 5 \
       --stage2-epochs 3 \
       --lr 1e-4 \
       --stage2-lr 5e-4 \
       --checkpoint saved_models/best_convnext.pth
   ```

3. **Train ViT**
   ```bash
   python scripts/train_vit.py \
       --val-ratio 0.2 \
       --batch-size 16 \
       --stage1-epochs 5 \
       --stage2-epochs 3 \
       --lr 1e-4 \
       --stage2-lr 5e-4 \
       --backbone vit_b_16 \
       --checkpoint saved_models/best_vit.pth
   ```

4. **Inference and Accuracy Report**
   ```bash
   python scripts/evaluate.py \
       --checkpoint saved_models/best_convnext.pth \
       --test-images TrainAndTestData/test_images \
       --train-accuracy

   python scripts/evaluate.py \
       --checkpoint saved_models/best_vit.pth \
       --backbone vit_b_16 \
       --test-images TrainAndTestData/test_images \
       --train-accuracy
   ```
   Add `--enable-openmax` if you want open set behavior.

5. **Visualization**
   ```bash
   python scripts/visualize_results.py \
       --checkpoint saved_models/best_convnext.pth \
       --backbone convnext_tiny

   python scripts/visualize_results.py \
       --checkpoint saved_models/best_vit.pth \
       --backbone vit_b_16
   ```
   Figures are saved under `logs/figures/`.

## Hyperparameter Tuning Guide

Common training script arguments:

| Argument              | Description                                                |
|-----------------------|------------------------------------------------------------|
| `--backbone`          | Backbone choice (`convnext_tiny/small`, `vit_b_16/l_16`, etc.) |
| `--pretrained/--no-pretrained` | Whether to load ImageNet pretraining (default `True`) |
| `--batch-size`        | Shared batch size for Stage 1 and Stage 2                 |
| `--stage1-epochs` / `--stage2-epochs` | Number of epochs for the two stages      |
| `--lr` / `--stage2-lr`| Learning rate for Stage 1 / Stage 2 (Adam)                |
| `--val-ratio`         | Fraction of training set used as validation                |
| `--finetune-stage2`   | Whether to keep updating the backbone in Stage 2          |
| `--num-workers`       | Number of DataLoader workers                              |
| `--device`            | `cuda` / `cpu` or a specific GPU                          |

All outputs live in `logs/` and `saved_models/`, making it easy to compare runs.

## Version Control Notes

- `.gitignore` already excludes `TrainAndTestData/` and `logs/` (and `log/`) to avoid accidentally pushing data and logs to GitHub.
- If you previously committed these directories, you need to run  
  `git rm -r --cached TrainAndTestData logs log`  
  and commit again to remove them from the index/history.
- If you want to keep multiple local variants of data/logs, you can add more paths to `.gitignore` without changing any scripts.

## Additional Tips

- You can override the data paths via `--data-root`, `--train-images`, `--test-images`, and `--train-csv`.
- If you still use `.zip` files, you can directly point arguments at the zip; the dataset will handle it.
- `--seed` controls randomness (Python/NumPy/PyTorch).
- Use `max_memory_mb` and `throughput` in the JSON summaries to monitor resource usage; if you see OOM, try reducing the batch size.

With this, the whole project – from data loading, training, evaluation, to visualization and metric logging – has clear documentation and runnable commands, and can be extended or tuned as needed.

