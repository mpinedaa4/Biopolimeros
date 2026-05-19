"""
==============================================================================
inference.py — RUN THE TRAINED MODEL ON NEW IMAGES
==============================================================================

PURPOSE:
    Load the trained U-Net model and run biopolymer segmentation on:
      - A single PNG image (--image flag)
      - An entire directory of PNG images (--dir flag)

    For each image, produces a 4-panel visualization:
      (1) Original image
      (2) Predicted probability map (heatmap)
      (3) Binary predicted mask (thresholded at 0.5)
      (4) Original image with red deposit overlay

    Also prints a summary: how many deposit regions were found, their
    approximate pixel areas, and whether the image appears deposit-free.

USAGE:
    # Single image:
    python inference.py --image path/to/image.png

    # Full directory:
    python inference.py --dir path/to/images/

    # Save output figures instead of displaying:
    python inference.py --image path/to/image.png --save results/

    # Use a custom confidence threshold (default 0.5):
    python inference.py --image path/to/image.png --threshold 0.4

DEPENDENCIES:
    pip install torch segmentation-models-pytorch albumentations Pillow numpy matplotlib scikit-image
==============================================================================
"""

import os
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from PIL import Image

# Albumentations for consistent preprocessing (same as training)
import albumentations as A
from albumentations.pytorch import ToTensorV2

# For connected component analysis (counting distinct deposit regions)
from skimage.measure import label as skimage_label, regionprops

from model import build_model


# --------------------------------------------------------------------------
# CONFIGURATION — must match training settings
# --------------------------------------------------------------------------

DEFAULT_CHECKPOINT  = "checkpoints/best_model.pt"
IMAGE_SIZE          = 256
DEFAULT_THRESHOLD   = 0.5
MIN_REGION_PIXELS   = 50      # Ignore predicted regions smaller than this
                              # (likely noise, not real deposits)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ImageNet normalization (must match training preprocessing)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------
# STEP 1: LOAD TRAINED MODEL
# --------------------------------------------------------------------------

def load_model(checkpoint_path: str) -> torch.nn.Module:
    """
    Build the U-Net architecture and load the saved weights.

    WHY map_location=DEVICE?
        The model may have been trained on GPU but you may be running
        inference on a CPU machine. map_location handles this gracefully
        without errors.

    Args:
        checkpoint_path: Path to the .pt checkpoint file.

    Returns:
        Trained model in evaluation mode.
    """
    if not Path(checkpoint_path).exists():
        print(f"[ERROR] Checkpoint not found: '{checkpoint_path}'")
        print("  Train the model first with: python train.py")
        raise FileNotFoundError(checkpoint_path)

    print(f"[INFO] Loading model from: '{checkpoint_path}'")

    model = build_model()
    model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))

    # Evaluation mode: disables dropout, uses running batch norm statistics
    model.eval()
    model.to(DEVICE)

    print(f"[INFO] Model ready on {DEVICE}")
    return model


# --------------------------------------------------------------------------
# STEP 2: PREPROCESS A SINGLE IMAGE
# --------------------------------------------------------------------------

def preprocess_image(image_path: str) -> tuple:
    """
    Load a PNG image and preprocess it exactly as during training.

    IMPORTANT: The preprocessing here MUST be identical to what was applied
    during training (see dataset.py). If they differ, the model will receive
    inputs in a different distribution than what it was trained on, and
    predictions will be wrong.

    Steps:
      1. Load as RGB (even if grayscale — pretrained ResNet expects 3 channels)
      2. Resize to IMAGE_SIZE x IMAGE_SIZE
      3. Normalize with ImageNet mean/std

    Args:
        image_path: Path to the input PNG file.

    Returns:
        (original_image_np, input_tensor):
            original_image_np: The original image as numpy array for display.
            input_tensor:      Preprocessed tensor (1, 3, H, W) for the model.
    """
    # Load original for display (before normalization)
    original_pil = Image.open(image_path).convert("RGB")
    original_np  = np.array(original_pil)   # (H, W, 3) uint8

    # Build the same preprocessing pipeline used at validation/test time
    preprocess = A.Compose([
        A.Resize(height=IMAGE_SIZE, width=IMAGE_SIZE),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])

    transformed   = preprocess(image=np.array(original_pil.resize((original_np.shape[1],
                                                                     original_np.shape[0]))),)
    # Use original size for display, resized for model
    preprocess_for_model = A.Compose([
        A.Resize(height=IMAGE_SIZE, width=IMAGE_SIZE),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])
    result       = preprocess_for_model(image=np.array(original_pil))
    input_tensor = result["image"].unsqueeze(0)   # Add batch dim: (1, 3, H, W)

    return original_np, input_tensor


# --------------------------------------------------------------------------
# STEP 3: RUN MODEL INFERENCE
# --------------------------------------------------------------------------

def run_inference(model: torch.nn.Module, input_tensor: torch.Tensor,
                  threshold: float = DEFAULT_THRESHOLD) -> tuple:
    """
    Pass the preprocessed image through the model and return predictions.

    Args:
        model:        Trained U-Net model in eval mode.
        input_tensor: Tensor (1, 3, H, W) on CPU.
        threshold:    Probability threshold for binarization.

    Returns:
        (probability_map, binary_mask):
            probability_map: numpy (H, W) float, values in [0, 1]
                             High value = high confidence of biopolymer deposit.
            binary_mask:     numpy (H, W) bool
                             True = predicted biopolymer region.
    """
    with torch.no_grad():
        raw_logits      = model(input_tensor.to(DEVICE))    # (1, 1, H, W)
        probability_map = torch.sigmoid(raw_logits)          # (1, 1, H, W)
        probability_map = probability_map.squeeze().cpu().numpy()   # (H, W)

    binary_mask = probability_map >= threshold

    return probability_map, binary_mask


# --------------------------------------------------------------------------
# STEP 4: ANALYZE PREDICTED REGIONS
# --------------------------------------------------------------------------

def analyze_predicted_regions(binary_mask: np.ndarray) -> tuple:
    """
    Find and describe connected deposit regions in the binary mask.

    A "region" here is a group of connected predicted-positive pixels.
    We filter out very small regions (likely false positives / noise).

    Args:
        binary_mask: 2D boolean numpy array.

    Returns:
        (significant_regions, summary_dict):
            significant_regions: List of skimage regionprops objects.
            summary_dict:        Dict with counts and areas.
    """
    # Label connected components
    labeled      = skimage_label(binary_mask)
    all_regions  = regionprops(labeled)

    # Filter small regions (noise)
    significant  = [r for r in all_regions if r.area >= MIN_REGION_PIXELS]
    areas        = [r.area for r in significant]

    summary = {
        "num_regions":        len(significant),
        "total_pixels":       sum(areas),
        "largest_region_px":  max(areas) if areas else 0,
        "deposit_detected":   len(significant) > 0,
    }

    return significant, summary


# --------------------------------------------------------------------------
# STEP 5: VISUALIZE RESULTS
# --------------------------------------------------------------------------

def visualize_result(original_np: np.ndarray,
                     probability_map: np.ndarray,
                     binary_mask: np.ndarray,
                     significant_regions: list,
                     summary: dict,
                     image_path: str,
                     save_path: str = None):
    """
    Create a 4-panel figure:
      (1) Original image
      (2) Probability heatmap (how confident the model is per pixel)
      (3) Binary mask (predicted deposit regions)
      (4) Original with red deposit overlay and bounding boxes

    Args:
        original_np:         Original image numpy array (H, W, 3).
        probability_map:     Model confidence map (H, W), values [0,1].
        binary_mask:         Thresholded binary prediction (H, W).
        significant_regions: List of regionprops objects.
        summary:             Dict from analyze_predicted_regions().
        image_path:          Source file path (used for the title).
        save_path:           If provided, saves the figure here instead of showing.
    """
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    detected_text = (f"{summary['num_regions']} region(s) detected"
                     if summary["deposit_detected"]
                     else "No deposits detected")

    fig.suptitle(
        f"Biopolymer Segmentation — {Path(image_path).name}\n{detected_text}",
        fontsize=13, fontweight="bold"
    )

    # ---- Panel 1: Original image ----
    axes[0].imshow(original_np)
    axes[0].set_title("(1) Original Image")
    axes[0].axis("off")

    # ---- Panel 2: Probability heatmap ----
    # Shows where the model is confident about deposits (bright = high confidence)
    im = axes[1].imshow(probability_map, cmap="hot", vmin=0, vmax=1)
    axes[1].set_title("(2) Deposit Probability\n(bright = high confidence)")
    axes[1].axis("off")
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    # ---- Panel 3: Binary mask ----
    axes[2].imshow(binary_mask, cmap="Reds", vmin=0, vmax=1)
    axes[2].set_title(f"(3) Predicted Mask\n(threshold = {DEFAULT_THRESHOLD})")
    axes[2].axis("off")

    # Draw bounding boxes around each region
    for idx, region in enumerate(significant_regions):
        minr, minc, maxr, maxc = region.bbox
        rect = plt.Rectangle(
            (minc, minr), maxc - minc, maxr - minr,
            edgecolor="yellow", linewidth=2, facecolor="none"
        )
        axes[2].add_patch(rect)
        axes[2].text(minc + 2, minr - 4, f"R{idx+1}",
                     color="yellow", fontsize=8, fontweight="bold")

    # ---- Panel 4: Overlay on original ----
    # Resize original to match model output size for the overlay
    original_resized = np.array(
        Image.fromarray(original_np).resize((IMAGE_SIZE, IMAGE_SIZE))
    ).astype(np.float32) / 255.0   # Normalize to [0,1] for blending

    overlay = original_resized.copy()
    overlay[binary_mask, 0] = 1.0    # Max red channel
    overlay[binary_mask, 1] *= 0.2   # Suppress green
    overlay[binary_mask, 2] *= 0.2   # Suppress blue

    blended = np.clip(0.55 * original_resized + 0.45 * overlay, 0, 1)
    axes[3].imshow(blended)
    axes[3].set_title(f"(4) Deposit Overlay\n"
                      f"{summary['num_regions']} region(s) | {summary['total_pixels']}px total")
    axes[3].axis("off")

    # Draw bounding boxes on overlay too
    for idx, region in enumerate(significant_regions):
        minr, minc, maxr, maxc = region.bbox
        rect = plt.Rectangle(
            (minc, minr), maxc - minc, maxr - minr,
            edgecolor="yellow", linewidth=2, facecolor="none"
        )
        axes[3].add_patch(rect)

    # Legend
    deposit_patch = mpatches.Patch(color=(1, 0.2, 0.2), label="Predicted deposit")
    normal_patch  = mpatches.Patch(color=(0.4, 0.4, 0.4), label="Normal tissue")
    axes[3].legend(handles=[deposit_patch, normal_patch], loc="lower right", fontsize=8)

    plt.tight_layout()

    if save_path:
        Path(save_path).mkdir(parents=True, exist_ok=True)
        output_file = os.path.join(save_path, Path(image_path).stem + "_result.png")
        plt.savefig(output_file, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved: '{output_file}'")
    else:
        plt.show()
        plt.close()


# --------------------------------------------------------------------------
# STEP 6: PROCESS A SINGLE IMAGE END-TO-END
# --------------------------------------------------------------------------

def process_single_image(model, image_path: str, threshold: float,
                          save_path: str = None):
    """
    Full inference pipeline for one image:
      1. Preprocess
      2. Predict
      3. Analyze regions
      4. Print summary
      5. Visualize

    Args:
        model:      Trained model.
        image_path: Path to the PNG file.
        threshold:  Binarization threshold.
        save_path:  Directory to save result figure (None = display).
    """
    print(f"\n  Processing: {Path(image_path).name}")

    # Preprocess
    original_np, input_tensor = preprocess_image(image_path)

    # Run model
    probability_map, binary_mask = run_inference(model, input_tensor, threshold)

    # Analyze
    significant_regions, summary = analyze_predicted_regions(binary_mask)

    # Print summary
    if summary["deposit_detected"]:
        print(f"    DEPOSITS FOUND: {summary['num_regions']} region(s)")
        print(f"    Total deposit area: {summary['total_pixels']} pixels")
        print(f"    Largest region:     {summary['largest_region_px']} pixels")
        for i, region in enumerate(significant_regions):
            print(f"    Region {i+1}: area={region.area}px | "
                  f"centroid=({region.centroid[0]:.0f}, {region.centroid[1]:.0f})")
    else:
        print(f"    No deposits detected (all regions < {MIN_REGION_PIXELS}px threshold)")

    # Visualize
    visualize_result(
        original_np, probability_map, binary_mask,
        significant_regions, summary, image_path, save_path
    )


# --------------------------------------------------------------------------
# ENTRY POINT — argument parsing
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Run biopolymer deposit segmentation on PNG images.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python inference.py --image images/patient_042.png
  python inference.py --dir images/ --save results/
  python inference.py --image images/patient_042.png --threshold 0.4
        """
    )
    parser.add_argument("--image",      type=str, default=None,
                        help="Path to a single PNG image.")
    parser.add_argument("--dir",        type=str, default=None,
                        help="Path to a directory of PNG images.")
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT,
                        help=f"Model checkpoint path (default: {DEFAULT_CHECKPOINT})")
    parser.add_argument("--threshold",  type=float, default=DEFAULT_THRESHOLD,
                        help=f"Probability threshold for binarization (default: {DEFAULT_THRESHOLD})")
    parser.add_argument("--save",       type=str, default=None,
                        help="Directory to save result figures (default: display interactively)")

    args = parser.parse_args()

    if args.image is None and args.dir is None:
        parser.error("Provide either --image or --dir")

    print("\n" + "="*60)
    print("  BIOPOLYMER INFERENCE")
    print("="*60)
    print(f"  Checkpoint: {args.checkpoint}")
    print(f"  Threshold:  {args.threshold}")
    print(f"  Device:     {DEVICE}")

    # Load model
    model = load_model(args.checkpoint)

    # Process single image
    if args.image:
        process_single_image(model, args.image, args.threshold, args.save)

    # Process entire directory
    if args.dir:
        png_files = sorted(Path(args.dir).glob("*.png"))
        if not png_files:
            print(f"[ERROR] No PNG files found in '{args.dir}'")
            return

        print(f"\n  Found {len(png_files)} images to process...")
        for image_path in png_files:
            process_single_image(model, str(image_path), args.threshold, args.save)

        print(f"\n  Done. Processed {len(png_files)} images.")


if __name__ == "__main__":
    main()
