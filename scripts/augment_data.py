#!/usr/bin/env python3
"""Augment pothole dataset from 20 to 300+ images."""

import os
import cv2
import numpy as np
import albumentations as A
from pathlib import Path
import argparse

def create_augmentation_pipeline():
    """Create augmentation pipeline for road/pothole images."""

    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.2),
        A.RandomRotate90(p=0.3),
        A.ShiftScaleRotate(
            shift_limit=0.1,
            scale_limit=0.2,
            rotate_limit=15,
            p=0.5
        ),
        A.OneOf([
            A.RandomBrightnessContrast(
                brightness_limit=0.3,
                contrast_limit=0.3,
                p=1
            ),
            A.CLAHE(clip_limit=4.0, p=1),
            A.ColorJitter(p=1),
        ], p=0.7),
        A.OneOf([
            A.GaussNoise(var_limit=(10, 50), p=1),
            A.GaussianBlur(blur_limit=(3, 5), p=1),
            A.MotionBlur(blur_limit=5, p=1),
        ], p=0.4),
        A.OneOf([
            A.RandomShadow(
                shadow_roi=(0, 0, 1, 1),
                num_shadows_lower=1,
                num_shadows_upper=3,
                shadow_dimension=5,
                p=1
            ),
            A.RandomSunFlare(
                flare_roi=(0, 0, 1, 0.5),
                src_radius=100,
                p=1
            ),
        ], p=0.3),
        A.RandomRain(slant_lower=-10, slant_upper=10, p=0.2),
    ])

def augment_dataset(
    image_dir: str,
    mask_dir: str,
    output_image_dir: str,
    output_mask_dir: str,
    augment_count: int = 15
):
    """
    Augment all images and masks.

    Args:
        image_dir: Input images folder
        mask_dir: Input masks folder
        output_image_dir: Output augmented images folder
        output_mask_dir: Output augmented masks folder
        augment_count: Number of augmented versions per image
    """

    os.makedirs(output_image_dir, exist_ok=True)
    os.makedirs(output_mask_dir, exist_ok=True)

    transform = create_augmentation_pipeline()

    # Get all images
    image_files = [f for f in os.listdir(image_dir)
                   if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    print(f"Found {len(image_files)} images")
    print(f"Creating {augment_count} augmented versions each")
    print(f"Total output: {len(image_files) * (augment_count + 1)} images\n")

    total_created = 0

    for img_file in image_files:
        # Load image
        img_path = os.path.join(image_dir, img_file)
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Load mask
        mask_file = Path(img_file).stem + '.png'
        mask_path = os.path.join(mask_dir, mask_file)

        if not os.path.exists(mask_path):
            print(f"  Warning: Mask not found for {img_file}, skipping...")
            continue

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        # Save original
        base_name = Path(img_file).stem
        cv2.imwrite(
            os.path.join(output_image_dir, f"{base_name}_orig.jpg"),
            cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        )
        cv2.imwrite(
            os.path.join(output_mask_dir, f"{base_name}_orig.png"),
            mask
        )
        total_created += 1

        # Create augmented versions
        for i in range(augment_count):
            augmented = transform(image=image, mask=mask)
            aug_image = augmented['image']
            aug_mask = augmented['mask']

            # Save
            cv2.imwrite(
                os.path.join(output_image_dir, f"{base_name}_aug{i:03d}.jpg"),
                cv2.cvtColor(aug_image, cv2.COLOR_RGB2BGR)
            )
            cv2.imwrite(
                os.path.join(output_mask_dir, f"{base_name}_aug{i:03d}.png"),
                aug_mask
            )
            total_created += 1

        print(f"  ✓ {img_file}: created {augment_count + 1} versions")

    print(f"\nDone! Total images created: {total_created}")
    print(f"   Images: {output_image_dir}")
    print(f"   Masks: {output_mask_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--image-dir', type=str, required=True)
    parser.add_argument('--mask-dir', type=str, required=True)
    parser.add_argument('--output-image-dir', type=str, required=True)
    parser.add_argument('--output-mask-dir', type=str, required=True)
    parser.add_argument('--augment-count', type=int, default=15)
    args = parser.parse_args()

    augment_dataset(
        args.image_dir,
        args.mask_dir,
        args.output_image_dir,
        args.output_mask_dir,
        args.augment_count
    )
