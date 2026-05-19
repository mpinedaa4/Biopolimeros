"""
==============================================================================
losses.py — LOSS FUNCTIONS FOR MEDICAL IMAGE SEGMENTATION
==============================================================================

PURPOSE:
    Define the loss functions used to train the segmentation model.

WHY NOT JUST BINARY CROSS-ENTROPY (BCE)?
    BCE treats every pixel equally. In medical images, the vast majority
    of pixels are BACKGROUND (no deposit). With our images:
      - Background pixels: ~95% or more
      - Deposit pixels:     ~5% or less

    If we use plain BCE, the model quickly learns to predict "background"
    everywhere and achieves 95% pixel accuracy — but it completely fails
    to detect any deposits. This is called the CLASS IMBALANCE PROBLEM.

    The solution used in virtually all medical segmentation papers is to
    combine BCE with DICE LOSS.

WHAT IS DICE LOSS?
    Dice loss is based on the Dice Similarity Coefficient (DSC), which
    measures the overlap between predicted and ground truth masks:

        DSC = 2 * |Prediction ∩ Ground Truth|
              ──────────────────────────────────
              |Prediction| + |Ground Truth|

    DSC = 1.0 → perfect overlap (ideal)
    DSC = 0.0 → no overlap at all

    Dice Loss = 1 - DSC

    WHY DICE COMPENSATES FOR CLASS IMBALANCE:
        Dice only cares about the POSITIVE REGIONS (deposits). A model that
        predicts all background gets DSC = 0 → Dice Loss = 1 (maximum penalty).
        This forces the model to actually find and predict the positive regions.

COMBINED LOSS (our choice):
    Total Loss = BCE Loss + Dice Loss

    Using both together gives:
      - BCE:  Provides pixel-wise gradient signal, good for training stability
      - Dice: Compensates for class imbalance, directly optimizes overlap

    This combination is the most common approach in medical segmentation
    papers and competitions (e.g., winning solutions on medical datasets
    consistently use Dice + BCE).

SOFT DICE (used during training):
    During training, model predictions are probabilities (0 to 1), not
    hard binary values. "Soft Dice" computes the Dice score using these
    probabilities directly, without binarizing. This makes the loss
    differentiable (needed for backpropagation).

    During evaluation, we binarize with a 0.5 threshold to get hard metrics.

DEPENDENCIES:
    pip install torch
==============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------
# DICE LOSS
# --------------------------------------------------------------------------

class DiceLoss(nn.Module):
    """
    Soft Dice Loss for binary segmentation.

    Computes: Loss = 1 - (2 * sum(pred * target) + smooth)
                         ───────────────────────────────────
                         (sum(pred) + sum(target) + smooth)

    The `smooth` term (also called Laplace smoothing or epsilon) is added
    to the numerator and denominator to:
      1. Prevent division by zero when both prediction and target are all zeros
         (i.e., an image with no deposits where the model correctly predicts nothing)
      2. Act as a regularizer that prevents overconfident predictions

    Args:
        smooth: Smoothing constant. 1.0 is the standard value.
    """

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute Dice loss.

        Args:
            predictions: Model output AFTER sigmoid, values in [0, 1].
                         Shape: (batch_size, 1, H, W)
            targets:     Ground truth masks, values in [0, 1] (or smoothed).
                         Shape: (batch_size, 1, H, W)

        Returns:
            Scalar Dice loss value.
        """
        # Flatten both tensors to 1D for easier computation
        # We process the entire batch at once
        pred_flat   = predictions.reshape(-1)   # (batch * H * W,)
        target_flat = targets.reshape(-1)       # (batch * H * W,)

        # Intersection: pixels where both prediction and target are positive
        intersection = (pred_flat * target_flat).sum()

        # Dice coefficient
        dice_coefficient = (2.0 * intersection + self.smooth) / (
            pred_flat.sum() + target_flat.sum() + self.smooth
        )

        # Dice LOSS = 1 - Dice coefficient
        # (we want to MINIMIZE loss, so we minimize 1 - DSC, which maximizes DSC)
        return 1.0 - dice_coefficient


# --------------------------------------------------------------------------
# COMBINED DICE + BCE LOSS
# --------------------------------------------------------------------------

class DiceBCELoss(nn.Module):
    """
    Combined loss: Dice Loss + Binary Cross-Entropy Loss.

    This is the standard loss function for medical image segmentation.
    Each component compensates for a weakness of the other:

      - BCE alone: Ignores class imbalance, model can predict all-background.
      - Dice alone: Can be unstable early in training when predictions
                    are near 0.5 everywhere (gradient vanishing).
      - Combined:   Stable training (from BCE) + class-imbalance correction (from Dice).

    IMPORTANT — BCE with logits vs BCE after sigmoid:
        We apply sigmoid to the model output BEFORE this loss.
        Then we use standard BCE (not BCEWithLogitsLoss).
        This is because we need the sigmoid output to compute Dice as well.
        Both components see the same sigmoid-activated predictions.

    Args:
        dice_weight: Weight for the Dice component (default 1.0).
        bce_weight:  Weight for the BCE component (default 1.0).
        smooth:      Smoothing for the Dice component.
    """

    def __init__(self, dice_weight: float = 1.0, bce_weight: float = 1.0, smooth: float = 1.0):
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight  = bce_weight
        self.dice_loss   = DiceLoss(smooth=smooth)
        self.bce_loss    = nn.BCELoss()   # Standard BCE (expects inputs in [0, 1])

    def forward(self, raw_logits: torch.Tensor, targets: torch.Tensor) -> tuple:
        """
        Compute combined Dice + BCE loss.

        Args:
            raw_logits: Raw model output (before sigmoid), shape (B, 1, H, W).
                        WHY RAW? We apply sigmoid here so both loss components
                        use the same activated predictions.
            targets:    Ground truth masks, shape (B, 1, H, W), values in [0, 1].

        Returns:
            (total_loss, dice_component, bce_component):
                All three are scalar tensors.
                We return the components separately so you can monitor them
                during training to understand how each is contributing.
        """
        # Apply sigmoid to get probabilities in [0, 1]
        predictions = torch.sigmoid(raw_logits)

        # Compute each loss component
        dice_component = self.dice_loss(predictions, targets)
        bce_component  = self.bce_loss(predictions, targets)

        # Weighted combination
        total_loss = (self.dice_weight * dice_component) + (self.bce_weight * bce_component)

        return total_loss, dice_component, bce_component


# --------------------------------------------------------------------------
# EVALUATION METRICS (not losses — used only for reporting, not training)
# --------------------------------------------------------------------------

def compute_dice_score(predictions_binary: torch.Tensor, targets_binary: torch.Tensor,
                        smooth: float = 1.0) -> float:
    """
    Compute the Dice Similarity Coefficient for EVALUATION.

    DIFFERENCE FROM TRAINING DICE LOSS:
        This function takes BINARY predictions (0 or 1 after thresholding),
        not soft probabilities. It is used for reporting metrics after training,
        not for computing gradients.

    Args:
        predictions_binary: Binarized model output (values: 0 or 1).
        targets_binary:     Ground truth masks (values: 0 or 1).
        smooth:             Smoothing constant.

    Returns:
        Dice score as a Python float in [0, 1]. Higher is better.
    """
    pred_flat   = predictions_binary.reshape(-1).float()
    target_flat = targets_binary.reshape(-1).float()

    intersection      = (pred_flat * target_flat).sum()
    dice_coefficient  = (2.0 * intersection + smooth) / (
        pred_flat.sum() + target_flat.sum() + smooth
    )
    return dice_coefficient.item()


def compute_iou_score(predictions_binary: torch.Tensor, targets_binary: torch.Tensor,
                       smooth: float = 1.0) -> float:
    """
    Compute Intersection over Union (IoU / Jaccard Index) for evaluation.

    IoU = |Prediction ∩ Target| / |Prediction ∪ Target|

    WHY IoU IN ADDITION TO DICE?
        IoU is stricter than Dice — it penalizes both false positives and
        false negatives equally. In medical imaging:
          - Dice is more commonly reported in papers.
          - IoU is often used in competitions.
        Reporting both gives a complete picture.

    Args:
        predictions_binary: Binarized predictions (0 or 1).
        targets_binary:     Ground truth masks (0 or 1).
        smooth:             Smoothing constant.

    Returns:
        IoU score as a Python float in [0, 1]. Higher is better.
    """
    pred_flat   = predictions_binary.reshape(-1).float()
    target_flat = targets_binary.reshape(-1).float()

    intersection = (pred_flat * target_flat).sum()
    union        = pred_flat.sum() + target_flat.sum() - intersection

    iou = (intersection + smooth) / (union + smooth)
    return iou.item()


def compute_pixel_accuracy(predictions_binary: torch.Tensor,
                            targets_binary: torch.Tensor) -> float:
    """
    Compute simple pixel accuracy.

    Pixel accuracy = (correctly classified pixels) / (total pixels)

    WHY REPORT THIS DESPITE ITS KNOWN WEAKNESS?
        Pixel accuracy is easy to interpret for non-experts. Just be aware
        that a model predicting all-background would still score very high
        on this metric (~95%), which is why Dice and IoU are the primary metrics.

    Returns:
        Accuracy as a Python float in [0, 1].
    """
    correct = (predictions_binary == targets_binary).sum().item()
    total   = targets_binary.numel()
    return correct / total


# --------------------------------------------------------------------------
# QUICK TEST
# --------------------------------------------------------------------------

if __name__ == "__main__":
    print("Testing loss functions...")

    loss_fn = DiceBCELoss()

    # Simulate a batch of 4 images, 256x256
    fake_logits = torch.randn(4, 1, 256, 256)    # Raw model output
    fake_targets = (torch.rand(4, 1, 256, 256) > 0.9).float()  # ~10% positive

    total, dice, bce = loss_fn(fake_logits, fake_targets)
    print(f"  Total loss: {total.item():.4f}")
    print(f"  Dice loss:  {dice.item():.4f}")
    print(f"  BCE loss:   {bce.item():.4f}")

    # Test metrics
    preds_binary = (torch.sigmoid(fake_logits) > 0.5).float()
    print(f"  Dice score: {compute_dice_score(preds_binary, fake_targets):.4f}")
    print(f"  IoU score:  {compute_iou_score(preds_binary, fake_targets):.4f}")
    print(f"  Pixel acc:  {compute_pixel_accuracy(preds_binary, fake_targets):.4f}")

    print("\nLoss functions OK.")
