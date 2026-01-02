#!/usr/bin/env python3
"""
SAM3 Fine-tuning Script for Pothole Detection
Optimized for AWS SageMaker
"""

import os
import sys
import argparse
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from PIL import Image
import numpy as np
from pathlib import Path
from tqdm import tqdm

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================
# DATASET
# ============================================

class PotholeDataset(Dataset):
    """Dataset for pothole segmentation."""

    def __init__(self, image_dir, mask_dir, image_size=1008):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.image_size = image_size

        # Get all images
        self.images = sorted([
            f for f in os.listdir(image_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ])

        logger.info(f"Found {len(self.images)} images in {image_dir}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # Load image
        img_name = self.images[idx]
        img_path = os.path.join(self.image_dir, img_name)
        image = Image.open(img_path).convert('RGB')

        # Load mask
        mask_name = Path(img_name).stem + '.png'
        mask_path = os.path.join(self.mask_dir, mask_name)
        mask = Image.open(mask_path).convert('L')

        # Resize
        image = image.resize((self.image_size, self.image_size), Image.BILINEAR)
        mask = mask.resize((self.image_size, self.image_size), Image.NEAREST)

        # Convert to tensor
        image = torch.tensor(np.array(image), dtype=torch.float32)
        image = image.permute(2, 0, 1) / 255.0  # [C, H, W], normalized

        # Normalize with ImageNet stats
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        image = (image - mean) / std

        mask = torch.tensor(np.array(mask), dtype=torch.float32)
        mask = (mask > 127).float()  # Binary mask

        return {
            'image': image,
            'mask': mask,
            'name': img_name
        }

# ============================================
# LOSS FUNCTIONS
# ============================================

class DiceLoss(nn.Module):
    """Dice loss for segmentation."""

    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred = torch.sigmoid(pred)
        pred = pred.view(-1)
        target = target.view(-1)

        intersection = (pred * target).sum()
        dice = (2. * intersection + self.smooth) / (
            pred.sum() + target.sum() + self.smooth
        )

        return 1 - dice

class CombinedLoss(nn.Module):
    """Combined BCE + Dice loss."""

    def __init__(self, bce_weight=0.5, dice_weight=0.5):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, pred, target):
        bce_loss = self.bce(pred, target)
        dice_loss = self.dice(pred, target)
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss

# ============================================
# SIMPLE SEGMENTATION MODEL (SAM-style decoder)
# ============================================

class ConvBlock(nn.Module):
    """Convolutional block."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)

class PotholeSegmentationModel(nn.Module):
    """
    Segmentation model for potholes.
    Uses pretrained encoder + custom decoder.
    """

    def __init__(self, encoder_name='resnet50', pretrained=True):
        super().__init__()

        # Load pretrained encoder
        import torchvision.models as models

        if encoder_name == 'resnet50':
            resnet = models.resnet50(pretrained=pretrained)
            self.encoder_channels = [64, 256, 512, 1024, 2048]
        elif encoder_name == 'resnet34':
            resnet = models.resnet34(pretrained=pretrained)
            self.encoder_channels = [64, 64, 128, 256, 512]
        else:
            resnet = models.resnet18(pretrained=pretrained)
            self.encoder_channels = [64, 64, 128, 256, 512]

        # Encoder layers
        self.encoder0 = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
        )
        self.pool0 = resnet.maxpool
        self.encoder1 = resnet.layer1
        self.encoder2 = resnet.layer2
        self.encoder3 = resnet.layer3
        self.encoder4 = resnet.layer4

        # Decoder
        self.decoder4 = ConvBlock(
            self.encoder_channels[4] + self.encoder_channels[3], 512
        )
        self.decoder3 = ConvBlock(512 + self.encoder_channels[2], 256)
        self.decoder2 = ConvBlock(256 + self.encoder_channels[1], 128)
        self.decoder1 = ConvBlock(128 + self.encoder_channels[0], 64)
        self.decoder0 = ConvBlock(64, 32)

        # Final output
        self.final = nn.Conv2d(32, 1, kernel_size=1)

        # Freeze encoder for fine-tuning
        self._freeze_encoder()

    def _freeze_encoder(self):
        """Freeze encoder weights."""
        for param in self.encoder0.parameters():
            param.requires_grad = False
        for param in self.encoder1.parameters():
            param.requires_grad = False
        for param in self.encoder2.parameters():
            param.requires_grad = False
        # Keep encoder3 and encoder4 trainable for better adaptation

    def forward(self, x):
        # Encoder
        e0 = self.encoder0(x)      # [B, 64, H/2, W/2]
        e0_pool = self.pool0(e0)   # [B, 64, H/4, W/4]
        e1 = self.encoder1(e0_pool)  # [B, 256, H/4, W/4]
        e2 = self.encoder2(e1)     # [B, 512, H/8, W/8]
        e3 = self.encoder3(e2)     # [B, 1024, H/16, W/16]
        e4 = self.encoder4(e3)     # [B, 2048, H/32, W/32]

        # Decoder with skip connections
        d4 = F.interpolate(e4, size=e3.shape[2:], mode='bilinear', align_corners=True)
        d4 = torch.cat([d4, e3], dim=1)
        d4 = self.decoder4(d4)

        d3 = F.interpolate(d4, size=e2.shape[2:], mode='bilinear', align_corners=True)
        d3 = torch.cat([d3, e2], dim=1)
        d3 = self.decoder3(d3)

        d2 = F.interpolate(d3, size=e1.shape[2:], mode='bilinear', align_corners=True)
        d2 = torch.cat([d2, e1], dim=1)
        d2 = self.decoder2(d2)

        d1 = F.interpolate(d2, size=e0.shape[2:], mode='bilinear', align_corners=True)
        d1 = torch.cat([d1, e0], dim=1)
        d1 = self.decoder1(d1)

        d0 = F.interpolate(d1, size=(x.shape[2], x.shape[3]), mode='bilinear', align_corners=True)
        d0 = self.decoder0(d0)

        out = self.final(d0)

        return out.squeeze(1)  # [B, H, W]

# ============================================
# TRAINING
# ============================================

def calculate_iou(pred, target, threshold=0.5):
    """Calculate IoU metric."""
    pred = (torch.sigmoid(pred) > threshold).float()

    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection

    if union == 0:
        return 1.0

    return (intersection / union).item()

def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch):
    """Train for one epoch."""
    model.train()

    total_loss = 0
    total_iou = 0

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")

    for batch in pbar:
        images = batch['image'].to(device)
        masks = batch['mask'].to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, masks)

        loss.backward()
        optimizer.step()

        # Metrics
        total_loss += loss.item()
        total_iou += calculate_iou(outputs, masks)

        pbar.set_postfix({
            'loss': f"{loss.item():.4f}",
            'iou': f"{calculate_iou(outputs, masks):.4f}"
        })

    avg_loss = total_loss / len(dataloader)
    avg_iou = total_iou / len(dataloader)

    return avg_loss, avg_iou

def validate(model, dataloader, criterion, device):
    """Validate model."""
    model.eval()

    total_loss = 0
    total_iou = 0

    with torch.no_grad():
        for batch in dataloader:
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)

            outputs = model(images)
            loss = criterion(outputs, masks)

            total_loss += loss.item()
            total_iou += calculate_iou(outputs, masks)

    avg_loss = total_loss / len(dataloader)
    avg_iou = total_iou / len(dataloader)

    return avg_loss, avg_iou

def train(args):
    """Main training function."""

    logger.info("=" * 60)
    logger.info("POTHOLE DETECTION - SAM-STYLE TRAINING")
    logger.info("=" * 60)

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # Dataset
    train_dataset = PotholeDataset(
        image_dir=os.path.join(args.train, 'images'),
        mask_dir=os.path.join(args.train, 'masks'),
        image_size=args.image_size
    )

    # Split into train/val (90/10)
    train_size = int(0.9 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_subset, val_subset = torch.utils.data.random_split(
        train_dataset, [train_size, val_size]
    )

    train_loader = DataLoader(
        train_subset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )

    logger.info(f"Train samples: {len(train_subset)}")
    logger.info(f"Val samples: {len(val_subset)}")

    # Model
    model = PotholeSegmentationModel(
        encoder_name=args.encoder,
        pretrained=True
    )
    model.to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")

    # Loss
    criterion = CombinedLoss(bce_weight=0.5, dice_weight=0.5)

    # Optimizer
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )

    # Scheduler
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.learning_rate * 0.01
    )

    # Training loop
    best_iou = 0

    for epoch in range(1, args.epochs + 1):
        logger.info(f"\n{'='*60}")
        logger.info(f"EPOCH {epoch}/{args.epochs}")
        logger.info(f"{'='*60}")
        logger.info(f"Learning rate: {scheduler.get_last_lr()[0]:.6f}")

        # Train
        train_loss, train_iou = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )

        # Validate
        val_loss, val_iou = validate(model, val_loader, criterion, device)

        # Step scheduler
        scheduler.step()

        # Log metrics
        logger.info(f"\nTrain Loss: {train_loss:.4f}, Train IoU: {train_iou:.4f}")
        logger.info(f"Val Loss: {val_loss:.4f}, Val IoU: {val_iou:.4f}")

        # Save best model
        if val_iou > best_iou:
            best_iou = val_iou
            model_path = os.path.join(args.model_dir, 'best_model.pt')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_iou': val_iou,
                'val_loss': val_loss,
            }, model_path)
            logger.info(f"Saved best model (IoU: {val_iou:.4f})")

        # Save checkpoint every N epochs
        if epoch % args.save_interval == 0:
            checkpoint_path = os.path.join(
                args.model_dir, f'checkpoint_epoch_{epoch}.pt'
            )
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_iou': val_iou,
            }, checkpoint_path)
            logger.info(f"Saved checkpoint: {checkpoint_path}")

    # Save final model
    final_path = os.path.join(args.model_dir, 'final_model.pt')
    torch.save(model.state_dict(), final_path)
    logger.info(f"\nTraining complete! Best IoU: {best_iou:.4f}")
    logger.info(f"Final model saved to: {final_path}")

# ============================================
# MAIN
# ============================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    # SageMaker specific arguments
    parser.add_argument('--train', type=str,
                        default=os.environ.get('SM_CHANNEL_TRAIN', './data/train'))
    parser.add_argument('--model-dir', type=str,
                        default=os.environ.get('SM_MODEL_DIR', './models'))

    # Training arguments
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--learning-rate', type=float, default=1e-4)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--image-size', type=int, default=512)
    parser.add_argument('--encoder', type=str, default='resnet50',
                        choices=['resnet18', 'resnet34', 'resnet50'])
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--save-interval', type=int, default=10)

    args = parser.parse_args()

    # Create model dir
    os.makedirs(args.model_dir, exist_ok=True)

    train(args)
