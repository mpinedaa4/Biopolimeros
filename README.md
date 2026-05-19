# Biopolymer Deposit Segmentation
## U-Net + ResNet-34 (Transfer Learning) for STIR MRI

---

## Quick Start

```bash
pip install -r requirements.txt

# Place your data:
#   images/  → original PNG files
#   masks/   → mask PNG files named <image_name>_mask.png

# Train:
python train.py

# Run inference on one image:
python inference.py --image images/patient_001.png

# Run on all images and save results:
python inference.py --dir images/ --save results/
```

---

## Project Structure

```
biopolymer_segmentation/
├── dataset.py       ← Image loading, augmentation, train/val/test split
├── losses.py        ← Dice loss + BCE combined loss, evaluation metrics
├── model.py         ← U-Net with pretrained ResNet-34 encoder
├── train.py         ← Full training loop with early stopping
├── inference.py     ← Run trained model on new images
├── requirements.txt
├── README.md
images/              ← Original PNG images (you provide)
masks/               ← Mask PNGs from Label Studio (you provide)
checkpoints/         ← Auto-created: saved model weights
training_plots/      ← Auto-created: loss and metric curves
results/             ← Auto-created: inference output figures
```

---

## Architecture Decisions

### Why U-Net?
Designed for biomedical segmentation with small datasets. Skip connections
preserve spatial detail needed for accurate region localization.

### Why ResNet-34 encoder pretrained on ImageNet?
With only 124 images, training from scratch would overfit.
The pretrained encoder already knows textures, edges, and shapes.
Fine-tuning adapts this to STIR MRI appearance in far fewer epochs.

### Why Dice + BCE loss?
Biopolymer deposits occupy a small fraction of each image (~5% of pixels).
Plain BCE would train the model to predict all-background (95% accuracy,
0% useful). Dice loss directly penalizes missing positive regions.

### Why label smoothing (0.05 / 0.95)?
Masks were drawn by hand with coarse boundaries. Label smoothing tells
the model "I am not certain about every boundary pixel," preventing
overconfident learning of imprecise annotations.

### Why two-phase training (frozen then unfrozen encoder)?
Random decoder weights at initialization produce large gradients that
can destroy pretrained encoder weights if updated simultaneously.
Freezing the encoder for the first 10 epochs lets the decoder stabilize
before full fine-tuning begins.

---

## Handling No-Deposit Images

Images with all-black masks (no deposits) are handled automatically:
- The Dice loss smooth term prevents division-by-zero when both
  prediction and target are all zeros
- The model learns to output low probabilities everywhere for these images
- At inference, no regions will exceed MIN_REGION_PIXELS → "No deposits detected"

---

## Tuning Tips

| Problem | Solution |
|---|---|
| Model predicts deposits everywhere | Increase threshold (try 0.6–0.7) |
| Model misses obvious deposits | Decrease threshold (try 0.3–0.4) |
| Overfitting (train loss down, val Dice flat) | Reduce BATCH_SIZE, increase augmentation |
| Training very slow | Set NUM_WORKERS=4 (Linux/Mac only) |
| Out of GPU memory | Reduce BATCH_SIZE to 4 or IMAGE_SIZE to 224 |
