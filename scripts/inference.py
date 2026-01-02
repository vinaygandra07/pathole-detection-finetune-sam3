#!/usr/bin/env python3
"""Run inference with trained pothole model."""

import torch
import numpy as np
from PIL import Image
import cv2
import argparse
import os

# Import model (copy the class from train_sam3.py)
from train_sam3 import PotholeSegmentationModel

def load_model(checkpoint_path, device='cuda'):
    """Load trained model."""
    model = PotholeSegmentationModel(encoder_name='resnet50', pretrained=False)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)

    model.to(device)
    model.eval()

    return model

def predict(model, image_path, device='cuda', threshold=0.5):
    """Run prediction on single image."""

    # Load and preprocess image
    image = Image.open(image_path).convert('RGB')
    original_size = image.size

    image_resized = image.resize((512, 512), Image.BILINEAR)
    image_tensor = torch.tensor(np.array(image_resized), dtype=torch.float32)
    image_tensor = image_tensor.permute(2, 0, 1) / 255.0

    # Normalize
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    image_tensor = (image_tensor - mean) / std

    image_tensor = image_tensor.unsqueeze(0).to(device)

    # Predict
    with torch.no_grad():
        output = model(image_tensor)
        mask = torch.sigmoid(output) > threshold

    # Resize mask back to original size
    mask = mask.cpu().numpy().squeeze()
    mask = cv2.resize(mask.astype(np.uint8), original_size, interpolation=cv2.INTER_NEAREST)

    return mask

def visualize(image_path, mask, output_path):
    """Visualize prediction."""
    image = cv2.imread(image_path)

    # Create colored overlay
    overlay = image.copy()
    overlay[mask == 1] = [0, 0, 255]  # Red for potholes

    # Blend
    result = cv2.addWeighted(image, 0.7, overlay, 0.3, 0)

    # Draw contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(result, contours, -1, (0, 255, 0), 2)

    # Add count
    cv2.putText(result, f"Potholes: {len(contours)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imwrite(output_path, result)

    return len(contours)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True, help='Model checkpoint path')
    parser.add_argument('--image', type=str, required=True, help='Input image path')
    parser.add_argument('--output', type=str, default='prediction.jpg', help='Output path')
    parser.add_argument('--threshold', type=float, default=0.5, help='Detection threshold')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f"Loading model from: {args.model}")
    model = load_model(args.model, device)

    print(f"Running prediction on: {args.image}")
    mask = predict(model, args.image, device, args.threshold)

    count = visualize(args.image, mask, args.output)
    print(f"Found {count} potholes!")
    print(f"Result saved to: {args.output}")
