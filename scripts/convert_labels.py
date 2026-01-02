#!/usr/bin/env python3
"""Convert LabelMe JSON annotations to binary masks."""

import os
import json
import numpy as np
from PIL import Image
import cv2
from pathlib import Path

def labelme_to_mask(json_path, output_dir):
    """Convert single LabelMe JSON to binary mask."""

    with open(json_path, 'r') as f:
        data = json.load(f)

    # Get image dimensions
    img_height = data['imageHeight']
    img_width = data['imageWidth']

    # Create empty mask
    mask = np.zeros((img_height, img_width), dtype=np.uint8)

    # Draw each polygon
    for shape in data['shapes']:
        if shape['label'].lower() == 'pothole':
            points = np.array(shape['points'], dtype=np.int32)
            cv2.fillPoly(mask, [points], 255)

    # Save mask
    image_name = Path(data['imagePath']).stem
    mask_path = os.path.join(output_dir, f"{image_name}.png")
    cv2.imwrite(mask_path, mask)

    return mask_path

def convert_all(json_dir, output_dir):
    """Convert all LabelMe JSONs to masks."""

    os.makedirs(output_dir, exist_ok=True)

    json_files = [f for f in os.listdir(json_dir) if f.endswith('.json')]

    print(f"Converting {len(json_files)} annotations...")

    for json_file in json_files:
        json_path = os.path.join(json_dir, json_file)
        mask_path = labelme_to_mask(json_path, output_dir)
        print(f"  ✓ {json_file} → {os.path.basename(mask_path)}")

    print(f"\nDone! Masks saved to: {output_dir}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--json-dir', type=str, required=True, help='LabelMe JSON folder')
    parser.add_argument('--output-dir', type=str, required=True, help='Output masks folder')
    args = parser.parse_args()

    convert_all(args.json_dir, args.output_dir)
