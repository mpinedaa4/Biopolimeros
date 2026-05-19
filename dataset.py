"""
==============================================================================
dataset.py — DATASET LOADING AND AUGMENTATION
==============================================================================

PURPOSE:
    Define a PyTorch Dataset that loads pairs of (image, mask) PNG files,
    applies preprocessing and augmentation, and returns tensors ready for
    the model.

DIRECTORY STRUCTURE EXPECTED:
    images/
        patient_001.png
        patient_002.png
        ...
    masks/
        patient_001_mask.png    ← same base name + "_mask"
        patient_002_mask.png
        ...

MASK FORMAT:
    - Grayscale PNG
    - Pixel value 255  → biopolymer deposit (positive)
    - Pixel value   0  → background / no deposit (negative)
    We convert this to a binary float mask: 1.0 = deposit, 0.0 = background

LABEL SMOOTHING FOR COARSE ANNOTATIONS:
    Because the masks were drawn by hand and boundaries are approximate,
    we apply "label smoothing": instead of hard 0 and 1 values, we use
    0.05 and 0.95. This tells the model "I am not 100% certain about every
    pixel, especially at the boundaries." This is a standard technique
    when ground truth labels are known to be imperfect.

AUGMENTATION STRATEGY:
    We apply augmentation ONLY to the training set, never val or test.
    For pelvic MRI, safe augmentations are:
      - Horizontal flip (pelvis is roughly symmetric left-right)
      - Small rotation (patient positioning varies slightly)
      - Small brightness/contrast shifts (scanner variability)
    We do NOT apply vertical flips or large deformations because
    the superior-inferior orientation of anatomy is meaningful.

DEPENDENCIES:
    pip install torch torchvision Pillow numpy albumentations
==============================================================================
"""

import os
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset

# Albumentations is the standard library for medical image augmentation.
# It correctly applies the SAME geometric transform to both image and mask.
import albumentations as A
from albumentations.pytorch import ToTensorV2


# --------------------------------------------------------------------------
# CONFIGURATION
# --------------------------------------------------------------------------

# Input directories
IMAGE_DIR = "images"
MASK_DIR  = "masks"

# Model input size — ResNet expects at least 224x224; 256x256 is a good choice
IMAGE_SIZE = 256

# Label smoothing: instead of hard 0/1, use these values
# This accounts for the uncertainty in hand-drawn boundaries
LABEL_SMOOTH_POSITIVE = 0.95   # "Pretty sure this is a deposit"
LABEL_SMOOTH_NEGATIVE = 0.05   # "Pretty sure this is background"


# --------------------------------------------------------------------------
# STEP 1: DISCOVER IMAGE-MASK PAIRS
# --------------------------------------------------------------------------

def find_image_mask_pairs(image_dir: str, mask_dir: str) -> list:
    """
    Scan the image directory and find the corresponding mask for each image.

    NAMING CONVENTION ASSUMED:
        Image: patient_001.png
        Mask:  patient_001_mask.png

    If a mask file is not found for an image, we skip that image and
    print a warning. This prevents silent failures.

    Args:
        image_dir: Directory containing the original PNG images.
        mask_dir:  Directory containing the mask PNG files.

    Returns:
        List of (image_path, mask_path) tuples, both confirmed to exist.
    """
    pairs = []

    # Sort for reproducibility — same order every run
    image_files = sorted(os.listdir(image_dir))

    for image_filename in image_files:

        # Only process PNG files (skip hidden files, .DS_Store, etc.)
        if not image_filename.lower().endswith(".png"):
            continue

        # Build the expected mask filename
        base_name     = os.path.splitext(image_filename)[0]   # "patient_001"
        mask_filename = f"{base_name}_mask.png"               # "patient_001_mask.png"

        image_path = os.path.join(image_dir, image_filename)
        mask_path  = os.path.join(mask_dir, mask_filename)

        if not os.path.exists(mask_path):
            print(f"[WARNING] Mask not found for '{image_filename}', skipping.")
            continue

        pairs.append((image_path, mask_path))

    print(f"[INFO] Found {len(pairs)} valid image-mask pairs.")
    return pairs


# --------------------------------------------------------------------------
# STEP 2: SPLIT INTO TRAIN / VAL / TEST
# --------------------------------------------------------------------------

def split_pairs(pairs: list, train_ratio=0.70, val_ratio=0.15, seed=42) -> tuple:
    """
    Randomly split the image-mask pairs into train, validation, and test sets.

    WHY SLICE-LEVEL SPLIT (not patient-level)?
        See module 05 in the previous pipeline for the full justification.
        Short version: we are doing local texture segmentation, not patient
        classification. Slice-level splitting maximizes training data.

    WHY RANDOM SPLIT HERE (not stratified)?
        With only 124 images, stratification by patient would leave too
        little data per split. Random splitting with a fixed seed is
        reproducible and sufficient.

    Args:
        pairs:       List of (image_path, mask_path) tuples.
        train_ratio: Fraction for training (default 70%).
        val_ratio:   Fraction for validation (default 15%).
        seed:        Random seed for reproducibility.

    Returns:
        (train_pairs, val_pairs, test_pairs)
    """
    rng = np.random.default_rng(seed)

    # Shuffle in place using the seeded RNG
    indices = rng.permutation(len(pairs))
    pairs_shuffled = [pairs[i] for i in indices]

    n_total = len(pairs_shuffled)
    n_train = int(n_total * train_ratio)
    n_val   = int(n_total * val_ratio)
    # Test gets the remainder (avoids rounding errors dropping samples)
    n_test  = n_total - n_train - n_val

    train_pairs = pairs_shuffled[:n_train]
    val_pairs   = pairs_shuffled[n_train : n_train + n_val]
    test_pairs  = pairs_shuffled[n_train + n_val :]

    print(f"[INFO] Split: {len(train_pairs)} train | {len(val_pairs)} val | {len(test_pairs)} test")
    return train_pairs, val_pairs, test_pairs


# --------------------------------------------------------------------------
# STEP 3: DEFINE AUGMENTATION PIPELINES
# --------------------------------------------------------------------------

def get_train_augmentation(image_size: int = IMAGE_SIZE) -> A.Compose:
    """
    Augmentation pipeline applied only during training.

    WHY ALBUMENTATIONS?
        When you augment a segmentation dataset, geometric transforms
        (flip, rotate) must be applied IDENTICALLY to both the image and
        its mask. Albumentations handles this automatically. Using plain
        torchvision transforms would require careful manual synchronization.

    TRANSFORMS CHOSEN AND WHY:
        - Resize: standardize all images to the same size
        - HorizontalFlip: pelvis is roughly left-right symmetric
        - ShiftScaleRotate: small rotation (±10°) and scale (±5%)
          mimics natural variation in patient positioning
        - RandomBrightnessContrast: simulates scanner intensity variability
        - Normalize: apply ImageNet mean/std because we use a pretrained
          ResNet encoder trained on ImageNet
        - ToTensorV2: convert numpy arrays to PyTorch tensors

    Returns:
        Albumentations Compose pipeline.
    """
    return A.Compose([

        # Always resize to the target size
        A.Resize(height=image_size, width=image_size),

        # 50% chance of horizontal flip
        A.HorizontalFlip(p=0.5),

        # Small geometric perturbation: shift up to 5%, scale ±5%, rotate ±10°
        A.ShiftScaleRotate(
            shift_limit=0.05,
            scale_limit=0.05,
            rotate_limit=10,
            border_mode=0,    # Fill new pixels with black (not reflect)
            p=0.5
        ),

        # Simulate scanner brightness/contrast variability
        A.RandomBrightnessContrast(
            brightness_limit=0.15,
            contrast_limit=0.15,
            p=0.4
        ),

        # Normalize with ImageNet statistics because we use a pretrained ResNet.
        # WHY IMAGENET STATS ON MRI?
        #   The ResNet encoder was trained on ImageNet with these statistics.
        #   Applying the same normalization keeps the input distribution
        #   consistent with what the pretrained weights expect.
        #   The encoder will adapt during fine-tuning regardless.
        A.Normalize(
            mean=(0.485, 0.456, 0.406),   # ImageNet mean (R, G, B)
            std=(0.229, 0.224, 0.225),    # ImageNet std  (R, G, B)
        ),

        # Convert numpy (H, W, C) to PyTorch tensor (C, H, W)
        ToTensorV2(),
    ])


def get_val_test_augmentation(image_size: int = IMAGE_SIZE) -> A.Compose:
    """
    Augmentation pipeline for validation and test sets.

    WHY NO RANDOM TRANSFORMS HERE?
        Validation and test metrics must be reproducible and comparable
        across epochs. Random transforms would give different results
        each time, making it impossible to track real improvement.

    We ONLY resize and normalize — no random operations.
    """
    return A.Compose([
        A.Resize(height=image_size, width=image_size),
        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
        ToTensorV2(),
    ])


# --------------------------------------------------------------------------
# STEP 4: PYTORCH DATASET CLASS
# --------------------------------------------------------------------------

class BiopolymerDataset(Dataset):
    """
    PyTorch Dataset for biopolymer segmentation.

    Each item returned is a dict:
        {
            "image":      FloatTensor (3, H, W) — normalized RGB image
            "mask":       FloatTensor (1, H, W) — binary mask with label smoothing
            "image_path": str                   — original file path, for debugging
        }

    WHY RETURN A DICT (not a tuple)?
        Dicts make debugging easier — you can inspect what is in each item
        without remembering the position of each element in a tuple.
    """

    def __init__(self, pairs: list, augmentation, apply_label_smoothing: bool = True):
        """
        Args:
            pairs:                List of (image_path, mask_path) tuples.
            augmentation:         Albumentations Compose pipeline.
            apply_label_smoothing: If True, convert hard 0/1 to 0.05/0.95.
                                  Should be True for training, False for evaluation.
        """
        self.pairs                = pairs
        self.augmentation         = augmentation
        self.apply_label_smoothing = apply_label_smoothing

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> dict:
        image_path, mask_path = self.pairs[index]

        # --- Load image ---
        # Open as RGB even if the PNG is grayscale.
        # WHY RGB? The pretrained ResNet expects 3-channel input.
        # Converting grayscale to RGB simply repeats the channel 3 times.
        image = Image.open(image_path).convert("RGB")
        image_np = np.array(image, dtype=np.uint8)   # (H, W, 3), values 0-255

        # --- Load mask ---
        # Open as grayscale (single channel)
        mask = Image.open(mask_path).convert("L")
        mask_np = np.array(mask, dtype=np.float32)   # (H, W), values 0 or 255

        # Convert mask from {0, 255} to {0.0, 1.0}
        mask_np = mask_np / 255.0

        # --- Apply label smoothing (training only) ---
        # This replaces hard 0/1 boundaries with soft 0.05/0.95.
        # WHY: Our masks were drawn by hand. We are more confident about
        # the CENTER of drawn regions than about the exact edges.
        # Label smoothing prevents the model from being over-confident
        # about pixel-perfect boundaries that we cannot guarantee.
        if self.apply_label_smoothing:
            mask_np = np.where(
                mask_np > 0.5,
                LABEL_SMOOTH_POSITIVE,   # "Almost certainly deposit"
                LABEL_SMOOTH_NEGATIVE    # "Almost certainly background"
            )

        # --- Apply augmentation ---
        # Albumentations expects image as uint8 and mask as float32.
        # It applies the SAME geometric transform to both simultaneously.
        transformed = self.augmentation(image=image_np, mask=mask_np)

        image_tensor = transformed["image"]            # (3, H, W) float32 tensor
        mask_tensor  = transformed["mask"]             # (H, W) float32 tensor

        # Add channel dimension to mask: (H, W) → (1, H, W)
        # WHY: The model output will be (batch, 1, H, W), so masks must match.
        mask_tensor = mask_tensor.unsqueeze(0)

        return {
            "image":      image_tensor,
            "mask":       mask_tensor,
            "image_path": image_path,
        }


# --------------------------------------------------------------------------
# STEP 5: CONVENIENCE FUNCTION TO BUILD ALL THREE DATASETS
# --------------------------------------------------------------------------

def build_datasets(
    image_dir: str = IMAGE_DIR,
    mask_dir:  str = MASK_DIR,
    image_size: int = IMAGE_SIZE,
) -> tuple:
    """
    Find pairs, split, build datasets, return all three.

    Returns:
        (train_dataset, val_dataset, test_dataset)
    """
    # Find all valid image-mask pairs
    all_pairs = find_image_mask_pairs(image_dir, mask_dir)

    if len(all_pairs) == 0:
        raise ValueError(
            f"No image-mask pairs found.\n"
            f"  Image dir: '{image_dir}'\n"
            f"  Mask dir:  '{mask_dir}'\n"
            f"  Expected mask name format: <image_name>_mask.png"
        )

    # Split into train / val / test
    train_pairs, val_pairs, test_pairs = split_pairs(all_pairs)

    # Build augmentation pipelines
    train_aug    = get_train_augmentation(image_size)
    val_test_aug = get_val_test_augmentation(image_size)

    # Build datasets
    # Label smoothing: ON for training (uncertain labels), OFF for val/test (need exact metrics)
    train_dataset = BiopolymerDataset(train_pairs, train_aug,    apply_label_smoothing=True)
    val_dataset   = BiopolymerDataset(val_pairs,   val_test_aug, apply_label_smoothing=False)
    test_dataset  = BiopolymerDataset(test_pairs,  val_test_aug, apply_label_smoothing=False)

    return train_dataset, val_dataset, test_dataset


# --------------------------------------------------------------------------
# QUICK TEST — run this file directly to verify loading works
# --------------------------------------------------------------------------

if __name__ == "__main__":
    print("Testing dataset loading...")

    train_ds, val_ds, test_ds = build_datasets()

    # Inspect the first training sample
    sample = train_ds[0]
    print(f"\nFirst training sample:")
    print(f"  Image tensor shape: {sample['image'].shape}")
    print(f"  Image dtype:        {sample['image'].dtype}")
    print(f"  Image value range:  [{sample['image'].min():.3f}, {sample['image'].max():.3f}]")
    print(f"  Mask tensor shape:  {sample['mask'].shape}")
    print(f"  Mask unique values: {sample['mask'].unique()}")
    print(f"  Source file:        {sample['image_path']}")

    # Count positive masks (images that actually contain deposits)
    positive_count = 0
    for i in range(len(train_ds)):
        if train_ds[i]["mask"].max() > 0.5:
            positive_count += 1
    print(f"\n  Training samples with deposits: {positive_count} / {len(train_ds)}")

    print("\nDataset loading OK.")
