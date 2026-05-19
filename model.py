"""
==============================================================================
model.py — U-NET WITH PRETRAINED RESNET-34 ENCODER
==============================================================================

PURPOSE:
    Define the segmentation model: a U-Net architecture with a ResNet-34
    encoder pretrained on ImageNet, implemented via segmentation-models-pytorch.

WHY U-NET?
    U-Net (Ronneberger et al., 2015) was specifically designed for biomedical
    image segmentation with small datasets. Its key innovation is the
    SKIP CONNECTIONS that connect the encoder and decoder at each resolution
    level. This allows the decoder to use both:
      - High-level semantic information from the deep encoder layers
        (what is this region? texture, context)
      - Low-level spatial information from the shallow encoder layers
        (exactly where is the boundary?)

    This is critical for medical segmentation where precise localization
    matters, but context also matters (a bright region near muscle fascia
    means something different than the same brightness near fat).

WHY RESNET-34 AS ENCODER (instead of training from scratch)?
    With only 124 images, training a full segmentation network from random
    weights is very likely to overfit. The model would memorize the 87
    training images rather than learning generalizable features.

    ResNet-34 pretrained on ImageNet already knows:
      - How to detect edges and textures (early layers)
      - How to detect shapes and patterns (middle layers)
      - How to distinguish different types of regions (deep layers)

    Fine-tuning this on our MRI data gives us a HUGE head start.
    The model does not need to learn "what a boundary looks like" from
    scratch — it already knows. It just needs to learn what biopolymer
    texture looks like specifically.

    WHY RESNET-34 (not ResNet-50 or deeper)?
        With 124 images, a smaller encoder is better. ResNet-34 has
        fewer parameters → less risk of overfitting → better generalization.
        ResNet-50 would be overkill for this dataset size.

WHY segmentation-models-pytorch?
    This library provides well-tested, clean implementations of U-Net
    with various pretrained encoders. It handles all the skip connection
    wiring correctly and supports dozens of pretrained backbones.
    Writing U-Net from scratch would be error-prone and unnecessary.

MODEL OUTPUT:
    Raw logits (before sigmoid), shape (batch, 1, H, W).
    WHY RAW LOGITS? The loss function applies sigmoid internally.
    For inference, we apply sigmoid + threshold manually.

DEPENDENCIES:
    pip install segmentation-models-pytorch torch
==============================================================================
"""

import torch
import torch.nn as nn

# segmentation_models_pytorch provides U-Net with pretrained encoders
import segmentation_models_pytorch as smp


# --------------------------------------------------------------------------
# CONFIGURATION
# --------------------------------------------------------------------------

# Encoder backbone — ResNet-34 pretrained on ImageNet
ENCODER_NAME    = "resnet34"
ENCODER_WEIGHTS = "imagenet"

# Number of input channels (3 = RGB, even though MRI is grayscale —
# we convert to RGB to use the pretrained ImageNet weights)
IN_CHANNELS = 3

# Number of output classes: 1 for binary segmentation (deposit / no deposit)
NUM_CLASSES = 1

# Threshold for converting probabilities to binary predictions at inference
INFERENCE_THRESHOLD = 0.5


# --------------------------------------------------------------------------
# MODEL BUILDER
# --------------------------------------------------------------------------

def build_model() -> nn.Module:
    """
    Build and return the U-Net model with a pretrained ResNet-34 encoder.

    The model will:
      1. Download pretrained ResNet-34 weights from the internet on first run
         (cached locally afterward, usually in ~/.cache/torch/hub/)
      2. Initialize the U-Net decoder with random weights
         (the decoder is task-specific, so there is nothing to pretrain)
      3. Return the full model ready for training

    Returns:
        nn.Module: The U-Net model.
    """
    print(f"[INFO] Building U-Net with encoder: '{ENCODER_NAME}' "
          f"(pretrained on '{ENCODER_WEIGHTS}')")

    model = smp.Unet(
        encoder_name=ENCODER_NAME,          # Which backbone to use as encoder
        encoder_weights=ENCODER_WEIGHTS,    # Use ImageNet pretrained weights
        in_channels=IN_CHANNELS,            # 3-channel RGB input
        classes=NUM_CLASSES,                # 1 output channel (binary mask)
        activation=None,                    # No activation — we output raw logits
                                            # WHY: We apply sigmoid in the loss
                                            # function and manually at inference
    )

    # Count parameters for informational purposes
    total_params    = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"[INFO] Model built successfully.")
    print(f"  Total parameters:     {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")

    return model


# --------------------------------------------------------------------------
# INFERENCE HELPER
# --------------------------------------------------------------------------

def predict_mask(model: nn.Module, image_tensor: torch.Tensor,
                 threshold: float = INFERENCE_THRESHOLD,
                 device: torch.device = None) -> tuple:
    """
    Run inference on a single image tensor and return both the probability
    map and the binary mask.

    This function handles:
      - Moving tensors to the correct device
      - Adding/removing batch dimensions
      - Applying sigmoid to get probabilities
      - Thresholding to get the final binary mask

    Args:
        model:        Trained U-Net model.
        image_tensor: Image tensor, shape (3, H, W) or (1, 3, H, W).
        threshold:    Probability threshold for binarization (default 0.5).
        device:       torch.device to run on (defaults to model's device).

    Returns:
        (probability_map, binary_mask):
            probability_map: numpy array (H, W), values in [0, 1]
                             Higher values = model more confident of deposit.
            binary_mask:     numpy array (H, W), values 0 or 1
                             1 = predicted deposit region.
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()

    with torch.no_grad():
        # Ensure the tensor has a batch dimension: (3, H, W) → (1, 3, H, W)
        if image_tensor.dim() == 3:
            image_tensor = image_tensor.unsqueeze(0)

        image_tensor = image_tensor.to(device)

        # Forward pass — raw logits (1, 1, H, W)
        raw_logits = model(image_tensor)

        # Apply sigmoid to get probability map
        probability_map = torch.sigmoid(raw_logits)

        # Remove batch and channel dimensions: (1, 1, H, W) → (H, W)
        probability_map = probability_map.squeeze()

        # Binarize: pixels above threshold are predicted as deposits
        binary_mask = (probability_map >= threshold).float()

    # Return as numpy arrays for easy visualization and analysis
    return probability_map.cpu().numpy(), binary_mask.cpu().numpy()


# --------------------------------------------------------------------------
# QUICK TEST
# --------------------------------------------------------------------------

if __name__ == "__main__":
    print("Testing model construction...")

    model = build_model()

    # Simulate a batch of 2 images at 256x256
    fake_batch = torch.randn(2, 3, 256, 256)
    output     = model(fake_batch)

    print(f"\n  Input shape:  {fake_batch.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Output range (before sigmoid): [{output.min():.3f}, {output.max():.3f}]")

    # Test inference helper
    prob_map, binary = predict_mask(model, fake_batch[0])
    print(f"\n  Probability map shape: {prob_map.shape}")
    print(f"  Binary mask shape:     {binary.shape}")
    print(f"  Predicted positive pixels: {binary.sum():.0f} / {binary.size}")

    print("\nModel OK.")
