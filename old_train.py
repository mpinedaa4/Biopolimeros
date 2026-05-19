"""
==============================================================================
train.py — TRAINING LOOP WITH VALIDATION AND EARLY STOPPING
==============================================================================

PURPOSE:
    Train the U-Net model, evaluate it on the validation set after each
    epoch, save the best model checkpoint, and plot training curves.

TRAINING STRATEGY:
    1. FROZEN ENCODER for the first few epochs:
       We start by training ONLY the decoder (the U-Net skip connections
       and upsampling layers) while keeping the pretrained ResNet-34
       encoder frozen. This is called "warm-up" or "stage 1 training."

       WHY: The decoder weights are random at the start. If we update both
       encoder and decoder simultaneously, the large random gradients from
       the decoder can destroy the pretrained encoder weights before the
       decoder has a chance to learn reasonable features.

       By freezing the encoder first, the decoder learns to work with the
       pretrained features. After a few epochs, we unfreeze the encoder
       and fine-tune the entire model together.

    2. UNFROZEN (full fine-tuning) after FREEZE_EPOCHS:
       We unfreeze the encoder and train the entire model with a lower
       learning rate. This allows the encoder to adapt its ImageNet features
       to MRI texture while the decoder continues to improve.

    3. EARLY STOPPING:
       We monitor validation Dice score. If it does not improve for
       PATIENCE epochs, we stop training and restore the best weights.
       This prevents overfitting, which is a real risk with 87 training images.

    4. LEARNING RATE SCHEDULING:
       We use ReduceLROnPlateau: if validation Dice stops improving,
       we reduce the learning rate. This often allows the model to find
       a better local minimum.

METRICS TRACKED EACH EPOCH:
    - Training loss (total, Dice component, BCE component)
    - Validation Dice score    (PRIMARY metric — higher is better)
    - Validation IoU score
    - Validation pixel accuracy

DEPENDENCIES:
    pip install torch segmentation-models-pytorch albumentations Pillow
==============================================================================
"""

import os
import time
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from pathlib import Path

from dataset import build_datasets
from losses  import DiceBCELoss, compute_dice_score, compute_iou_score, compute_pixel_accuracy
from model   import build_model


# --------------------------------------------------------------------------
# CONFIGURATION
# --------------------------------------------------------------------------

# Directories
IMAGE_DIR      = "images"
MASK_DIR       = "masks"
CHECKPOINT_DIR = "checkpoints"
PLOTS_DIR      = "training_plots"

# Training hyperparameters
BATCH_SIZE         = 8       # With 87 training images → ~11 batches per epoch
                             # If you run out of GPU memory, reduce to 4
NUM_EPOCHS         = 100     # Max epochs; early stopping will likely trigger earlier
FREEZE_EPOCHS      = 10      # Train decoder only for the first N epochs
LEARNING_RATE_FROZEN   = 1e-3   # Higher LR when encoder is frozen (only decoder trains)
LEARNING_RATE_UNFROZEN = 1e-4   # Lower LR when fine-tuning the full model
EARLY_STOP_PATIENCE    = 15     # Stop if val Dice doesn't improve for N epochs
NUM_WORKERS            = 0      # Set to 0 on Windows; 4 on Linux/Mac

# Inference threshold for computing binary metrics
BINARIZE_THRESHOLD = 0.5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------
# STEP 1: FREEZE / UNFREEZE ENCODER
# --------------------------------------------------------------------------

def freeze_encoder(model: torch.nn.Module):
    """
    Freeze all parameters in the encoder so they are not updated during training.

    WHY: See module docstring. We freeze the pretrained ResNet-34 encoder
    for the first few epochs to let the decoder stabilize first.

    Args:
        model: The U-Net model (segmentation_models_pytorch Unet).
    """
    for param in model.encoder.parameters():
        param.requires_grad = False

    frozen_count = sum(1 for p in model.encoder.parameters())
    print(f"[INFO] Encoder frozen ({frozen_count} parameter tensors).")


def unfreeze_encoder(model: torch.nn.Module):
    """
    Unfreeze all encoder parameters so they are updated during fine-tuning.

    Also lowers the optimizer learning rate to LEARNING_RATE_UNFROZEN
    to prevent destroying the pretrained weights.
    """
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

    Args:
        model:     The U-Net model.
        loader:    DataLoader for training data.
        optimizer: PyTorch optimizer.
        loss_fn:   DiceBCELoss instance.
        device:    torch.device.

    Returns:
        Dictionary of average losses for this epoch.
    """
    model.train()   # Enables dropout, batchnorm training behavior

    total_loss_sum = 0.0
    dice_loss_sum  = 0.0
    bce_loss_sum   = 0.0
    num_batches    = 0

    for batch in loader:
        # Move data to GPU/CPU
        images  = batch["image"].float().to(device)    # (B, 3, H, W)
        masks   = batch["mask"].float().to(device)     # (B, 1, H, W)

        # Forward pass: model outputs raw logits
        raw_logits = model(images)             # (B, 1, H, W)

        # Compute loss — loss_fn applies sigmoid internally
        total_loss, dice_loss, bce_loss = loss_fn(raw_logits, masks)

        # Backward pass: compute gradients and update weights
        optimizer.zero_grad()    # Clear gradients from previous batch
        total_loss.backward()    # Compute gradients via backpropagation
        optimizer.step()         # Update weights

        total_loss_sum += total_loss.item()
        dice_loss_sum  += dice_loss.item()
        bce_loss_sum   += bce_loss.item()
        num_batches    += 1

    n = max(num_batches, 1)
    return {
        "total": total_loss_sum / n,
        "dice":  dice_loss_sum  / n,
        "bce":   bce_loss_sum   / n,
    }


# --------------------------------------------------------------------------
# STEP 3: VALIDATION FOR ONE EPOCH
# --------------------------------------------------------------------------

def validate_one_epoch(model, loader, loss_fn, device) -> dict:
    """
    Evaluate the model on the validation set without updating weights.

    WHY torch.no_grad()?
        We do not need gradients during validation. Disabling gradient
        computation saves memory and speeds up evaluation by ~30%.

    Returns:
        Dictionary of average metrics for this epoch.
    """
    model.eval()    # Disables dropout, uses running batchnorm statistics

    total_loss_sum  = 0.0
    dice_score_sum  = 0.0
    iou_score_sum   = 0.0
    pixel_acc_sum   = 0.0
    num_batches     = 0

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            masks  = batch["mask"].to(device)

            raw_logits = model(images)

            # Loss (for monitoring — we use Dice score as primary metric)
            total_loss, _, _ = loss_fn(raw_logits, masks)
            total_loss_sum += total_loss.item()

            # Convert to probabilities and binarize for metric computation
            probabilities   = torch.sigmoid(raw_logits)
            predictions_bin = (probabilities >= BINARIZE_THRESHOLD).float()
            targets_bin     = (masks >= 0.5).float()   # Threshold smoothed labels back to binary

            dice_score_sum += compute_dice_score(predictions_bin, targets_bin)
            iou_score_sum  += compute_iou_score(predictions_bin, targets_bin)
            pixel_acc_sum  += compute_pixel_accuracy(predictions_bin, targets_bin)
            num_batches    += 1

    n = max(num_batches, 1)
    return {
        "loss":       total_loss_sum / n,
        "dice":       dice_score_sum / n,
        "iou":        iou_score_sum  / n,
        "pixel_acc":  pixel_acc_sum  / n,
    }


# --------------------------------------------------------------------------
# STEP 4: PLOT AND SAVE TRAINING CURVES
# --------------------------------------------------------------------------

def save_training_plots(train_losses: list, val_metrics: list, plots_dir: str):
    """
    Save two plots:
      1. Training loss over epochs (total, Dice, BCE components)
      2. Validation metrics over epochs (Dice, IoU, pixel accuracy)

    WHY SAVE PLOTS?
        Training curves reveal whether the model is learning, overfitting,
        or underfitting:
          - Both curves decreasing together → healthy training
          - Train loss decreasing, val Dice flat → overfitting
          - Both curves flat from epoch 1 → learning rate too low, or bug

    Args:
        train_losses: List of dicts, one per epoch, with keys "total","dice","bce"
        val_metrics:  List of dicts, one per epoch, with keys "loss","dice","iou","pixel_acc"
        plots_dir:    Directory to save the PNG files.
    """
    Path(plots_dir).mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(train_losses) + 1)

    # --- Plot 1: Training losses ---
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(epochs, [l["total"] for l in train_losses], label="Total Loss",    color="navy",       linewidth=2)
    ax.plot(epochs, [l["dice"]  for l in train_losses], label="Dice Loss",     color="steelblue",  linewidth=1.5, linestyle="--")
    ax.plot(epochs, [l["bce"]   for l in train_losses], label="BCE Loss",      color="lightblue",  linewidth=1.5, linestyle=":")
    ax.set_title("Training Loss per Epoch\n(lower is better)", fontsize=13)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "training_loss.png"), dpi=150)
    plt.close()

    # --- Plot 2: Validation metrics ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("Validation Metrics per Epoch (higher is better)", fontsize=13)

    axes[0].plot(epochs, [m["dice"]      for m in val_metrics], color="green",  linewidth=2)
    axes[0].set_title("Dice Score")
    axes[0].set_ylim(0, 1)
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [m["iou"]       for m in val_metrics], color="darkorange", linewidth=2)
    axes[1].set_title("IoU Score")
    axes[1].set_ylim(0, 1)
    axes[1].grid(alpha=0.3)

    axes[2].plot(epochs, [m["pixel_acc"] for m in val_metrics], color="purple",     linewidth=2)
    axes[2].set_title("Pixel Accuracy")
    axes[2].set_ylim(0, 1)
    axes[2].grid(alpha=0.3)

    for ax in axes:
        ax.set_xlabel("Epoch")

    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "validation_metrics.png"), dpi=150)
    plt.close()

    print(f"[INFO] Training plots saved to '{plots_dir}'")


# --------------------------------------------------------------------------
# STEP 5: FULL TRAINING ORCHESTRATOR
# --------------------------------------------------------------------------

def train(image_dir: str = IMAGE_DIR, mask_dir: str = MASK_DIR):
    """
    Full training pipeline:
      1. Load datasets and create DataLoaders.
      2. Build model, loss, optimizer.
      3. Phase 1: Train with frozen encoder for FREEZE_EPOCHS.
      4. Phase 2: Unfreeze encoder, fine-tune with lower LR.
      5. Early stopping on validation Dice score.
      6. Save best model checkpoint.
      7. Plot training curves.

    Args:
        image_dir: Directory with original PNG images.
        mask_dir:  Directory with mask PNG files.
    """
    print("\n" + "="*60)
    print("  BIOPOLYMER SEGMENTATION — TRAINING")
    print("="*60)
    print(f"  Device: {DEVICE}")

    # ---- Create output directories ----
    Path(CHECKPOINT_DIR).mkdir(parents=True, exist_ok=True)
    Path(PLOTS_DIR).mkdir(parents=True, exist_ok=True)

    # ---- Build datasets ----
    train_dataset, val_dataset, test_dataset = build_datasets(image_dir, mask_dir)

    # ---- Build DataLoaders ----
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,           # Shuffle each epoch to prevent ordering bias
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda")
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,          # Never shuffle val — metrics must be reproducible
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda")
    )

    print(f"\n  Training batches:   {len(train_loader)} ({len(train_dataset)} images)")
    print(f"  Validation batches: {len(val_loader)} ({len(val_dataset)} images)")
    print(f"  Test images:        {len(test_dataset)} (evaluated after training)")

    # ---- Build model and loss ----
    model   = build_model().to(DEVICE)
    loss_fn = DiceBCELoss()

    # ---- Phase 1: Frozen encoder ----
    print(f"\n  PHASE 1: Training decoder only for {FREEZE_EPOCHS} epochs...")
    freeze_encoder(model)

    # Only optimize parameters that require gradients (decoder only)
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE_FROZEN
    )

    # Tracking variables
    best_val_dice          = 0.0
    epochs_without_improve = 0
    best_checkpoint_path   = os.path.join(CHECKPOINT_DIR, "best_model.pt")
    train_loss_history     = []
    val_metric_history     = []

    # ---- Training loop ----
    for epoch in range(1, NUM_EPOCHS + 1):

        epoch_start = time.time()

        # --- Switch to Phase 2 after FREEZE_EPOCHS ---
        if epoch == FREEZE_EPOCHS + 1:
            print(f"\n  PHASE 2: Full fine-tuning begins at epoch {epoch}...")
            unfreeze_encoder(model)

            # Re-create optimizer with all parameters and lower learning rate
            optimizer = optim.Adam(
                model.parameters(),
                lr=LEARNING_RATE_UNFROZEN
            )

            # Learning rate scheduler: reduce LR if val Dice plateaus
            # This is created here so it starts fresh for Phase 2
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max",   # "max" because we monitor Dice (higher = better)
                patience=7,
                factor=0.5
            )
        elif epoch > FREEZE_EPOCHS + 1:
            # Scheduler step happens every epoch in Phase 2
            pass   # Scheduler.step() is called below

        # --- Train one epoch ---
        train_losses = train_one_epoch(model, train_loader, optimizer, loss_fn, DEVICE)
        train_loss_history.append(train_losses)

        # --- Validate ---
        val_metrics = validate_one_epoch(model, val_loader, loss_fn, DEVICE)
        val_metric_history.append(val_metrics)

        # --- LR Scheduler step (Phase 2 only) ---
        if epoch > FREEZE_EPOCHS:
            scheduler.step(val_metrics["dice"])

            # Log LR changes manually (verbose= removed in PyTorch 2.2)
            current_lr = optimizer.param_groups[0]["lr"]

        elapsed = time.time() - epoch_start

        # --- Determine if this is the best epoch ---
        if val_metrics["dice"] > best_val_dice:
            best_val_dice          = val_metrics["dice"]
            epochs_without_improve = 0
            torch.save(model.state_dict(), best_checkpoint_path)
            marker = " ← BEST"
        else:
            epochs_without_improve += 1
            marker = ""

        # --- Print epoch summary ---
        print(
            f"  Epoch {epoch:3d}/{NUM_EPOCHS} | "
            f"Train Loss: {train_losses['total']:.4f} "
            f"(Dice:{train_losses['dice']:.4f} BCE:{train_losses['bce']:.4f}) | "
            f"Val Dice: {val_metrics['dice']:.4f} "
            f"IoU: {val_metrics['iou']:.4f} "
            f"Acc: {val_metrics['pixel_acc']:.4f} | "
            f"{elapsed:.1f}s{marker}"
        )

        # --- Early stopping ---
        if epochs_without_improve >= EARLY_STOP_PATIENCE:
            print(f"\n  Early stopping at epoch {epoch}: "
                  f"val Dice did not improve for {EARLY_STOP_PATIENCE} epochs.")
            break

    # ---- Load best weights ----
    model.load_state_dict(torch.load(best_checkpoint_path, map_location=DEVICE))
    print(f"\n  Best model loaded (val Dice: {best_val_dice:.4f})")
    print(f"  Checkpoint saved at: '{best_checkpoint_path}'")

    # ---- Save training plots ----
    save_training_plots(train_loss_history, val_metric_history, PLOTS_DIR)

    # ---- Run final test evaluation ----
    print("\n  Running final evaluation on test set...")
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS
    )
    test_metrics = validate_one_epoch(model, test_loader, loss_fn, DEVICE)

    print("\n" + "="*60)
    print("  FINAL TEST RESULTS")
    print("="*60)
    print(f"  Dice Score:     {test_metrics['dice']:.4f}")
    print(f"  IoU Score:      {test_metrics['iou']:.4f}")
    print(f"  Pixel Accuracy: {test_metrics['pixel_acc']:.4f}")
    print("="*60)

    return model, test_metrics


# --------------------------------------------------------------------------
# ENTRY POINT
# --------------------------------------------------------------------------

if __name__ == "__main__":
    trained_model, final_metrics = train()
