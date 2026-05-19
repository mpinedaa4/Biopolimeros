"""
==============================================================================
train.py — TRAINING LOOP WITH VALIDATION, METRICS, PLOTS AND VISUALIZATION
==============================================================================

PURPOSE:
    Train the U-Net model and, after training is complete:
      - Track and plot ALL metrics for BOTH train and validation each epoch
      - Save a visual result (predicted mask overlay) for EVERY image
        in the validation and test subsets into separate folders

CHANGES FROM v1:
    1. TRAINING ACCURACY:
       train_one_epoch() now also computes Dice, IoU and pixel accuracy on
       the training set each epoch (in addition to the loss). To do this
       without a full extra forward pass, we reuse the logits computed
       during the training step.

    2. COMPARISON PLOTS:
       save_training_plots() now produces one plot per metric, each showing
       BOTH the training curve and the validation curve on the same axes.
       This makes it immediately obvious whether the model is overfitting
       (train keeps improving, validation plateaus or drops).

       Plots generated:
         - total_loss_comparison.png        (train loss vs val loss)
         - dice_score_comparison.png        (train Dice vs val Dice)
         - iou_score_comparison.png         (train IoU vs val IoU)
         - pixel_accuracy_comparison.png    (train accuracy vs val accuracy)
         - combined_overview.png            (all 4 metrics in one figure)

    3. VALIDATION AND TEST VISUALIZATION FOLDERS:
       After training finishes, visualize_subset() is called for both
       the validation and test datasets. For each image it produces the
       same 4-panel figure as inference.py (original / probability map /
       binary mask / red overlay) and saves it to:
         results_val/   ← one PNG per validation image
         results_test/  ← one PNG per test image

       WHY THIS IS USEFUL:
         You can open these folders and immediately see which specific
         images the model handles well and which it struggles with,
         without having to run inference.py manually on each one.

TRAINING STRATEGY (unchanged from v1):
    Phase 1 (epochs 1..FREEZE_EPOCHS):   train decoder only, encoder frozen.
    Phase 2 (epochs FREEZE_EPOCHS+1..N): fine-tune entire model, lower LR.
    Early stopping on validation Dice score.

DTYPE FIX (from your correction):
    All tensors are explicitly cast to float32 with .float() before
    being passed to the model or loss function. This prevents the
    DoubleTensor vs FloatTensor error that occurs when albumentations
    returns float64 arrays on some platforms.

DEPENDENCIES:
    pip install torch segmentation-models-pytorch albumentations Pillow
    pip install scikit-image matplotlib numpy
==============================================================================
"""

import os
import time
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from PIL import Image

# scikit-image for connected component analysis in the visualization step
from skimage.measure import label as skimage_label, regionprops

from dataset import build_datasets
from losses  import DiceBCELoss, compute_dice_score, compute_iou_score, compute_pixel_accuracy
from model   import build_model


# --------------------------------------------------------------------------
# CONFIGURATION
# --------------------------------------------------------------------------

IMAGE_DIR      = "images"
MASK_DIR       = "masks"
CHECKPOINT_DIR = "checkpoints"
PLOTS_DIR      = "training_plots"

# Output folders for post-training visualizations
VAL_RESULTS_DIR  = "results_val"
TEST_RESULTS_DIR = "results_test"

BATCH_SIZE             = 8
NUM_EPOCHS             = 100
FREEZE_EPOCHS          = 10
LEARNING_RATE_FROZEN   = 1e-3
LEARNING_RATE_UNFROZEN = 1e-4
EARLY_STOP_PATIENCE    = 15
NUM_WORKERS            = 0

BINARIZE_THRESHOLD  = 0.5
MIN_REGION_PIXELS   = 50    # Regions smaller than this are treated as noise in visualizations

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------
# STEP 1: FREEZE / UNFREEZE ENCODER
# --------------------------------------------------------------------------

def freeze_encoder(model: torch.nn.Module):
    """
    Freeze all encoder parameters so they are not updated.

    WHY: The pretrained ResNet-34 encoder already has good features.
    We freeze it initially so the randomly-initialized decoder can
    stabilize before we fine-tune the whole network together.
    """
    for param in model.encoder.parameters():
        param.requires_grad = False
    frozen_count = sum(1 for p in model.encoder.parameters())
    print(f"[INFO] Encoder frozen ({frozen_count} parameter tensors).")


def unfreeze_encoder(model: torch.nn.Module):
    """Unfreeze all encoder parameters for full fine-tuning."""
    for param in model.encoder.parameters():
        param.requires_grad = True
    unfrozen_count = sum(1 for p in model.encoder.parameters())
    print(f"[INFO] Encoder unfrozen ({unfrozen_count} parameter tensors). Full fine-tuning begins.")


# --------------------------------------------------------------------------
# STEP 2: TRAINING FOR ONE EPOCH
# --------------------------------------------------------------------------

def train_one_epoch(model, loader, optimizer, loss_fn, device) -> dict:
    """
    Run one full pass over the training data and update model weights.

    NEW vs v1: Also computes Dice, IoU and pixel accuracy on the training
    set. We compute these directly from the logits already produced during
    the forward pass — no extra inference step needed.

    WHY TRACK TRAINING METRICS (not just loss)?
        Training LOSS is a smooth optimisation signal but it includes
        label-smoothing and is averaged over soft probabilities.
        Training DICE/IOU/ACCURACY use binarized predictions, which is
        what the model will actually produce at inference time. Comparing
        training metrics vs validation metrics is the clearest way to
        spot overfitting.

    Returns:
        Dictionary with keys: "total", "dice_loss", "bce_loss",
                               "dice_score", "iou", "pixel_acc"
    """
    model.train()

    total_loss_sum  = 0.0
    dice_loss_sum   = 0.0
    bce_loss_sum    = 0.0
    dice_score_sum  = 0.0
    iou_score_sum   = 0.0
    pixel_acc_sum   = 0.0
    num_batches     = 0

    for batch in loader:

        # --- Cast to float32 explicitly ---
        # WHY: albumentations can return float64 on some platforms.
        # PyTorch models and loss functions expect float32. Casting here
        # prevents the "expected scalar type Float but found Double" error.
        images = batch["image"].float().to(device)   # (B, 3, H, W)
        masks  = batch["mask"].float().to(device)    # (B, 1, H, W)

        # Forward pass
        raw_logits = model(images)                   # (B, 1, H, W)

        # Compute loss (sigmoid is applied inside loss_fn)
        total_loss, dice_loss, bce_loss = loss_fn(raw_logits, masks)

        # Backward pass
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        # --- Compute training metrics from the same forward pass ---
        # We detach from the computation graph (no gradients needed here)
        with torch.no_grad():
            probabilities   = torch.sigmoid(raw_logits.detach())
            predictions_bin = (probabilities >= BINARIZE_THRESHOLD).float()
            targets_bin     = (masks >= 0.5).float()   # Threshold smoothed labels

            dice_score_sum += compute_dice_score(predictions_bin, targets_bin)
            iou_score_sum  += compute_iou_score(predictions_bin, targets_bin)
            pixel_acc_sum  += compute_pixel_accuracy(predictions_bin, targets_bin)

        total_loss_sum += total_loss.item()
        dice_loss_sum  += dice_loss.item()
        bce_loss_sum   += bce_loss.item()
        num_batches    += 1

    n = max(num_batches, 1)
    return {
        "total":      total_loss_sum / n,
        "dice_loss":  dice_loss_sum  / n,
        "bce_loss":   bce_loss_sum   / n,
        "dice_score": dice_score_sum / n,
        "iou":        iou_score_sum  / n,
        "pixel_acc":  pixel_acc_sum  / n,
    }


# --------------------------------------------------------------------------
# STEP 3: VALIDATION / TEST EVALUATION FOR ONE EPOCH
# --------------------------------------------------------------------------

def evaluate_one_epoch(model, loader, loss_fn, device) -> dict:
    """
    Evaluate the model without updating weights.

    Used for both validation (every epoch) and final test evaluation.

    Returns:
        Dictionary with keys: "loss", "dice_score", "iou", "pixel_acc"
    """
    model.eval()

    total_loss_sum  = 0.0
    dice_score_sum  = 0.0
    iou_score_sum   = 0.0
    pixel_acc_sum   = 0.0
    num_batches     = 0

    with torch.no_grad():
        for batch in loader:

            # Same float32 cast as in training
            images = batch["image"].float().to(device)
            masks  = batch["mask"].float().to(device)

            raw_logits = model(images)

            total_loss, _, _ = loss_fn(raw_logits, masks)
            total_loss_sum  += total_loss.item()

            probabilities   = torch.sigmoid(raw_logits)
            predictions_bin = (probabilities >= BINARIZE_THRESHOLD).float()
            targets_bin     = (masks >= 0.5).float()

            dice_score_sum += compute_dice_score(predictions_bin, targets_bin)
            iou_score_sum  += compute_iou_score(predictions_bin, targets_bin)
            pixel_acc_sum  += compute_pixel_accuracy(predictions_bin, targets_bin)
            num_batches    += 1

    n = max(num_batches, 1)
    return {
        "loss":       total_loss_sum / n,
        "dice_score": dice_score_sum / n,
        "iou":        iou_score_sum  / n,
        "pixel_acc":  pixel_acc_sum  / n,
    }


# --------------------------------------------------------------------------
# STEP 4: SAVE TRAINING PLOTS
# --------------------------------------------------------------------------

def save_training_plots(train_history: list, val_history: list, plots_dir: str):
    """
    Save training curve plots comparing training and validation for each metric.

    NEW vs v1: Every plot now shows BOTH the training and validation curve
    on the same axes so you can immediately see the gap between them.

    A large and growing gap between train and val means overfitting.
    Both curves going down together means healthy learning.
    Both curves flat from epoch 1 means the learning rate is too low.

    PLOTS SAVED:
        total_loss_comparison.png      — train total loss vs val total loss
        dice_score_comparison.png      — train Dice vs val Dice
        iou_score_comparison.png       — train IoU vs val IoU
        pixel_accuracy_comparison.png  — train accuracy vs val accuracy
        combined_overview.png          — all 4 metrics in a 2x2 grid

    Args:
        train_history: List of dicts from train_one_epoch(), one per epoch.
        val_history:   List of dicts from evaluate_one_epoch(), one per epoch.
        plots_dir:     Directory to save all PNG files.
    """
    Path(plots_dir).mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(train_history) + 1)

    # Helper: draw a single comparison plot and save it
    def save_comparison_plot(train_values, val_values, title, ylabel,
                              filename, train_color, val_color, higher_is_better=True):
        """
        Draw one train vs val comparison plot.

        Args:
            train_values:      List of floats, one per epoch (training metric).
            val_values:        List of floats, one per epoch (validation metric).
            title:             Plot title.
            ylabel:            Y-axis label.
            filename:          Output file name (inside plots_dir).
            train_color:       Color for the training curve.
            val_color:         Color for the validation curve.
            higher_is_better:  If True, annotate the best val epoch with a marker.
        """
        fig, ax = plt.subplots(figsize=(10, 5))

        ax.plot(epochs, train_values, label="Training",   color=train_color,
                linewidth=2.0, marker="o", markersize=3)
        ax.plot(epochs, val_values,   label="Validation", color=val_color,
                linewidth=2.0, marker="s", markersize=3, linestyle="--")

        # Mark the best validation epoch
        if higher_is_better:
            best_epoch = int(np.argmax(val_values)) + 1
            best_value = max(val_values)
        else:
            best_epoch = int(np.argmin(val_values)) + 1
            best_value = min(val_values)

        ax.axvline(best_epoch, color="gray", linestyle=":", linewidth=1.2,
                   label=f"Best val epoch: {best_epoch} ({best_value:.4f})")

        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=10)
        ax.grid(alpha=0.3)

        # For metrics in [0,1] set a consistent y-axis so all plots are comparable
        if higher_is_better and max(train_values + val_values) <= 1.0:
            ax.set_ylim(0, 1.05)

        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, filename), dpi=150, bbox_inches="tight")
        plt.close()

    # ---- Individual comparison plots ----

    save_comparison_plot(
        train_values     = [h["total"]      for h in train_history],
        val_values       = [h["loss"]       for h in val_history],
        title            = "Total Loss — Training vs Validation\n(lower is better)",
        ylabel           = "Loss",
        filename         = "total_loss_comparison.png",
        train_color      = "steelblue",
        val_color        = "tomato",
        higher_is_better = False,
    )

    save_comparison_plot(
        train_values     = [h["dice_score"] for h in train_history],
        val_values       = [h["dice_score"] for h in val_history],
        title            = "Dice Score — Training vs Validation\n(higher is better)",
        ylabel           = "Dice Score",
        filename         = "dice_score_comparison.png",
        train_color      = "seagreen",
        val_color        = "mediumseagreen",
        higher_is_better = True,
    )

    save_comparison_plot(
        train_values     = [h["iou"]        for h in train_history],
        val_values       = [h["iou"]        for h in val_history],
        title            = "IoU Score — Training vs Validation\n(higher is better)",
        ylabel           = "IoU Score",
        filename         = "iou_score_comparison.png",
        train_color      = "darkorange",
        val_color        = "orange",
        higher_is_better = True,
    )

    save_comparison_plot(
        train_values     = [h["pixel_acc"]  for h in train_history],
        val_values       = [h["pixel_acc"]  for h in val_history],
        title            = "Pixel Accuracy — Training vs Validation\n(higher is better)",
        ylabel           = "Pixel Accuracy",
        filename         = "pixel_accuracy_comparison.png",
        train_color      = "mediumpurple",
        val_color        = "plum",
        higher_is_better = True,
    )

    # ---- Combined overview: all 4 metrics in one 2x2 figure ----
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Training vs Validation — All Metrics Overview", fontsize=14, fontweight="bold")

    # Each subplot: (ax, train_key, val_key, title, color_train, color_val, higher_better)
    subplot_configs = [
        (axes[0][0], "total",      "loss",       "Total Loss (↓)",       "steelblue",    "tomato",        False),
        (axes[0][1], "dice_score", "dice_score", "Dice Score (↑)",       "seagreen",     "mediumseagreen", True),
        (axes[1][0], "iou",        "iou",        "IoU Score (↑)",        "darkorange",   "orange",         True),
        (axes[1][1], "pixel_acc",  "pixel_acc",  "Pixel Accuracy (↑)",   "mediumpurple", "plum",           True),
    ]

    for ax, train_key, val_key, title, tc, vc, hib in subplot_configs:
        train_vals = [h[train_key] for h in train_history]
        val_vals   = [h[val_key]   for h in val_history]

        ax.plot(epochs, train_vals, label="Train", color=tc, linewidth=2)
        ax.plot(epochs, val_vals,   label="Val",   color=vc, linewidth=2, linestyle="--")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Epoch")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

        if hib and max(train_vals + val_vals) <= 1.0:
            ax.set_ylim(0, 1.05)

    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "combined_overview.png"), dpi=150, bbox_inches="tight")
    plt.close()

    print(f"[INFO] Saved 5 training plots to '{plots_dir}'")


# --------------------------------------------------------------------------
# STEP 5: VISUALIZE A DATASET SUBSET AND SAVE RESULTS TO A FOLDER
# --------------------------------------------------------------------------

def visualize_subset(model, dataset, output_dir: str, subset_name: str):
    """
    Run inference on every image in a dataset (val or test) and save a
    4-panel result figure for each one.

    OUTPUT PER IMAGE (4-panel figure):
        Panel 1: Original image
        Panel 2: Ground truth mask (what you labeled in Label Studio)
        Panel 3: Predicted probability map (heatmap)
        Panel 4: Original with red overlay of predicted deposits

    WHY INCLUDE GROUND TRUTH HERE?
        Unlike inference.py (which handles unknown images), here we always
        have the ground truth mask available. Showing it side-by-side with
        the prediction lets you immediately judge quality per image.

    OUTPUT FILES:
        output_dir/
            patient_001_result.png
            patient_002_result.png
            ...

    Args:
        model:       Trained model in eval mode.
        dataset:     BiopolymerDataset instance (val or test).
        output_dir:  Folder to save result PNGs into.
        subset_name: "Validation" or "Test" — used in figure titles.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    model.eval()

    print(f"\n[INFO] Visualizing {subset_name} subset ({len(dataset)} images)...")
    print(f"       Saving to '{output_dir}/'")

    for idx in range(len(dataset)):

        sample      = dataset[idx]
        image_path  = sample["image_path"]
        image_name  = Path(image_path).stem    # e.g. "patient_042"

        # --- Prepare input tensor ---
        # Add batch dimension: (3, H, W) → (1, 3, H, W)
        image_tensor = sample["image"].float().unsqueeze(0).to(DEVICE)

        # --- Run model inference ---
        with torch.no_grad():
            raw_logits      = model(image_tensor)
            probability_map = torch.sigmoid(raw_logits).squeeze().cpu().numpy()
            binary_mask     = (probability_map >= BINARIZE_THRESHOLD)

        # --- Ground truth mask ---
        # The dataset returns a smoothed mask tensor. Threshold back to binary
        # so it looks correct when visualized.
        ground_truth = (sample["mask"].squeeze().numpy() >= 0.5).astype(np.float32)

        # --- Load original image for display ---
        # We load the original file (not the preprocessed tensor) so the
        # display image has natural colors and is not distorted by normalization.
        original_display = np.array(Image.open(image_path).convert("RGB"))

        # --- Resize original to match model output size for the overlay ---
        original_resized = np.array(
            Image.fromarray(original_display).resize(
                (probability_map.shape[1], probability_map.shape[0])
            )
        ).astype(np.float32) / 255.0

        # --- Build the red overlay ---
        overlay = original_resized.copy()
        overlay[binary_mask, 0] = 1.0    # Max red
        overlay[binary_mask, 1] *= 0.2   # Suppress green
        overlay[binary_mask, 2] *= 0.2   # Suppress blue
        blended = np.clip(0.55 * original_resized + 0.45 * overlay, 0, 1)

        # --- Find predicted regions for annotation ---
        labeled_mask     = skimage_label(binary_mask)
        all_regions      = regionprops(labeled_mask)
        significant      = [r for r in all_regions if r.area >= MIN_REGION_PIXELS]
        deposit_detected = len(significant) > 0
        total_area       = sum(r.area for r in significant)

        # --- Build the 4-panel figure ---
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))

        detection_text = (f"{len(significant)} region(s) | {total_area}px"
                          if deposit_detected else "No deposits predicted")

        fig.suptitle(
            f"{subset_name} Image: {image_name}\n{detection_text}",
            fontsize=12, fontweight="bold"
        )

        # Panel 1: Original image
        axes[0].imshow(original_display)
        axes[0].set_title("(1) Original Image")
        axes[0].axis("off")

        # Panel 2: Ground truth mask
        # Using a green colormap so it is visually distinct from predictions
        axes[1].imshow(ground_truth, cmap="Greens", vmin=0, vmax=1)
        axes[1].set_title("(2) Ground Truth Mask\n(your Label Studio annotation)")
        axes[1].axis("off")

        # Panel 3: Predicted probability heatmap
        im = axes[2].imshow(probability_map, cmap="hot", vmin=0, vmax=1)
        axes[2].set_title("(3) Predicted Probability\n(bright = high deposit confidence)")
        axes[2].axis("off")
        plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

        # Panel 4: Red overlay with bounding boxes
        axes[3].imshow(blended)
        axes[3].set_title(f"(4) Predicted Overlay\n{detection_text}")
        axes[3].axis("off")

        for region_idx, region in enumerate(significant):
            minr, minc, maxr, maxc = region.bbox
            rect = plt.Rectangle(
                (minc, minr), maxc - minc, maxr - minr,
                edgecolor="yellow", linewidth=2, facecolor="none"
            )
            axes[3].add_patch(rect)
            axes[3].text(minc + 2, minr - 4, f"R{region_idx + 1}",
                         color="yellow", fontsize=8, fontweight="bold")

        # Add legend to panel 4
        pred_patch  = mpatches.Patch(color=(1, 0.2, 0.2), label="Predicted deposit")
        norm_patch  = mpatches.Patch(color=(0.4, 0.4, 0.4), label="Normal tissue")
        axes[3].legend(handles=[pred_patch, norm_patch], loc="lower right", fontsize=8)

        plt.tight_layout()

        # Save with the image name so files are easy to identify
        output_path = os.path.join(output_dir, f"{image_name}_result.png")
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()

        print(f"  [{idx + 1:3d}/{len(dataset)}] Saved: {image_name}_result.png")

    print(f"[INFO] {subset_name} visualization complete. {len(dataset)} files saved.")


# --------------------------------------------------------------------------
# STEP 6: FULL TRAINING ORCHESTRATOR
# --------------------------------------------------------------------------

def train(image_dir: str = IMAGE_DIR, mask_dir: str = MASK_DIR):
    """
    Full training pipeline:
      1. Load datasets and DataLoaders.
      2. Build model, loss, optimizer.
      3. Phase 1: Train with frozen encoder for FREEZE_EPOCHS epochs.
      4. Phase 2: Unfreeze encoder, fine-tune with lower LR.
      5. Early stopping on validation Dice score.
      6. Save the best model checkpoint.
      7. Save all comparison plots.
      8. Visualize every val and test image and save to results folders.

    Args:
        image_dir: Directory containing the original PNG images.
        mask_dir:  Directory containing the mask PNG files.
    """
    print("\n" + "="*60)
    print("  BIOPOLYMER SEGMENTATION — TRAINING")
    print("="*60)
    print(f"  Device: {DEVICE}")

    # ---- Create output directories ----
    for directory in [CHECKPOINT_DIR, PLOTS_DIR, VAL_RESULTS_DIR, TEST_RESULTS_DIR]:
        Path(directory).mkdir(parents=True, exist_ok=True)

    # ---- Build datasets ----
    train_dataset, val_dataset, test_dataset = build_datasets(image_dir, mask_dir)

    # ---- Build DataLoaders ----
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda")
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda")
    )

    print(f"\n  Training images:    {len(train_dataset)}")
    print(f"  Validation images:  {len(val_dataset)}")
    print(f"  Test images:        {len(test_dataset)}")

    # ---- Build model and loss function ----
    model   = build_model().to(DEVICE)
    loss_fn = DiceBCELoss()

    # ---- Phase 1: Frozen encoder ----
    print(f"\n  PHASE 1: Decoder-only training for {FREEZE_EPOCHS} epochs...")
    freeze_encoder(model)

    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE_FROZEN
    )

    # History lists: one dict per epoch
    train_history          = []
    val_history            = []
    best_val_dice          = 0.0
    epochs_without_improve = 0
    best_checkpoint_path   = os.path.join(CHECKPOINT_DIR, "best_model.pt")

    # ---- Training loop ----
    for epoch in range(1, NUM_EPOCHS + 1):

        epoch_start = time.time()

        # Switch to Phase 2 when freeze period is over
        if epoch == FREEZE_EPOCHS + 1:
            print(f"\n  PHASE 2: Full fine-tuning begins at epoch {epoch}...")
            unfreeze_encoder(model)
            optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE_UNFROZEN)
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max", patience=7, factor=0.5
            )

        # --- Train ---
        train_metrics = train_one_epoch(model, train_loader, optimizer, loss_fn, DEVICE)
        train_history.append(train_metrics)

        # --- Validate ---
        val_metrics = evaluate_one_epoch(model, val_loader, loss_fn, DEVICE)
        val_history.append(val_metrics)

        # --- LR scheduler step (Phase 2 only) ---
        if epoch > FREEZE_EPOCHS:
            lr_before = optimizer.param_groups[0]["lr"]
            scheduler.step(val_metrics["dice_score"])
            lr_after = optimizer.param_groups[0]["lr"]
            if lr_after < lr_before:
                print(f"  [LR] Reduced: {lr_before:.2e} → {lr_after:.2e}")

        elapsed = time.time() - epoch_start

        # --- Best model checkpoint ---
        if val_metrics["dice_score"] > best_val_dice:
            best_val_dice          = val_metrics["dice_score"]
            epochs_without_improve = 0
            torch.save(model.state_dict(), best_checkpoint_path)
            marker = " ← BEST"
        else:
            epochs_without_improve += 1
            marker = ""

        # --- Print epoch summary ---
        # Training metrics and validation metrics side-by-side for easy comparison
        print(
            f"  Epoch {epoch:3d}/{NUM_EPOCHS} | "
            f"Train — Loss:{train_metrics['total']:.4f} "
            f"Dice:{train_metrics['dice_score']:.4f} "
            f"IoU:{train_metrics['iou']:.4f} "
            f"Acc:{train_metrics['pixel_acc']:.4f} | "
            f"Val — Loss:{val_metrics['loss']:.4f} "
            f"Dice:{val_metrics['dice_score']:.4f} "
            f"IoU:{val_metrics['iou']:.4f} "
            f"Acc:{val_metrics['pixel_acc']:.4f} | "
            f"{elapsed:.1f}s{marker}"
        )

        # --- Early stopping check ---
        if epochs_without_improve >= EARLY_STOP_PATIENCE:
            print(f"\n  Early stopping at epoch {epoch}: "
                  f"val Dice did not improve for {EARLY_STOP_PATIENCE} epochs.")
            break

    # ---- Load best weights ----
    model.load_state_dict(torch.load(best_checkpoint_path, map_location=DEVICE))
    print(f"\n  Best model loaded (val Dice: {best_val_dice:.4f})")
    print(f"  Checkpoint: '{best_checkpoint_path}'")

    # ---- Save all training plots ----
    save_training_plots(train_history, val_history, PLOTS_DIR)

    # ---- Final evaluation on test set ----
    print("\n  Running final evaluation on test set...")
    test_loader  = DataLoader(test_dataset, batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=NUM_WORKERS)
    test_metrics = evaluate_one_epoch(model, test_loader, loss_fn, DEVICE)

    print("\n" + "="*60)
    print("  FINAL TEST RESULTS")
    print("="*60)
    print(f"  Dice Score:     {test_metrics['dice_score']:.4f}")
    print(f"  IoU Score:      {test_metrics['iou']:.4f}")
    print(f"  Pixel Accuracy: {test_metrics['pixel_acc']:.4f}")
    print("="*60)

    # ---- Visualize validation and test subsets ----
    # These produce one figure per image saved to results_val/ and results_test/
    visualize_subset(model, val_dataset,  VAL_RESULTS_DIR,  "Validation")
    visualize_subset(model, test_dataset, TEST_RESULTS_DIR, "Test")

    print("\n" + "="*60)
    print("  TRAINING COMPLETE")
    print("="*60)
    print(f"  Best checkpoint:  {best_checkpoint_path}")
    print(f"  Plots:            {PLOTS_DIR}/")
    print(f"  Val results:      {VAL_RESULTS_DIR}/   ({len(val_dataset)} images)")
    print(f"  Test results:     {TEST_RESULTS_DIR}/  ({len(test_dataset)} images)")
    print("="*60)

    return model, test_metrics


# --------------------------------------------------------------------------
# ENTRY POINT
# --------------------------------------------------------------------------

if __name__ == "__main__":
    trained_model, final_metrics = train()