from pathlib import Path
import torch
import torch.nn as nn
import torchvision.models as models


class DecoderBlock(nn.Module):
    """Upsamples by 2x, concatenates encoder skip features, and refines with two 3x3 convs."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(
            in_channels, in_channels // 2, kernel_size=2, stride=2
        )
        self.conv = nn.Sequential(
            nn.Conv2d((in_channels // 2) + skip_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        x = self.up(x)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class ResNet18UNetColorizer(nn.Module):
    """
    Task 2.1 U-Net Colorization model built on top of the Milestone 1 ResNet-18 visual encoder.
    Input:  3-channel grayscale L tensor [B, 3, 224, 224] in [-1, 1]
    Output: 2-channel chrominance ab tensor [B, 2, 224, 224] in [-1, 1]
    """

    def __init__(
        self,
        pretrained_imagenet: bool = True,
        encoder_checkpoint: str | Path | None = "outputs/checkpoints/cls_resnet18.pt",
        freeze_encoder: bool = True,
    ):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained_imagenet else None
        backbone = models.resnet18(weights=weights)

        # Load Milestone 1 fine-tuned classification checkpoint into backbone if provided
        if encoder_checkpoint is not None and Path(encoder_checkpoint).exists():
            self._load_milestone1_weights(backbone, encoder_checkpoint)

        # Split ResNet-18 into multi-scale encoder stages for U-Net skip connections
        self.enc0 = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)  # [B, 64, 112, 112]
        self.pool0 = backbone.maxpool
        self.enc1 = backbone.layer1  # [B, 64, 56, 56]
        self.enc2 = backbone.layer2  # [B, 128, 28, 28]
        self.enc3 = backbone.layer3  # [B, 256, 14, 14]
        self.enc4 = backbone.layer4  # [B, 512, 7, 7] (Bottleneck)

        # U-Net Decoder stages
        self.dec4 = DecoderBlock(in_channels=512, skip_channels=256, out_channels=256)  # -> [B, 256, 14, 14]
        self.dec3 = DecoderBlock(in_channels=256, skip_channels=128, out_channels=128)  # -> [B, 128, 28, 28]
        self.dec2 = DecoderBlock(in_channels=128, skip_channels=64, out_channels=64)    # -> [B, 64, 56, 56]
        self.dec1 = DecoderBlock(in_channels=64, skip_channels=64, out_channels=64)     # -> [B, 64, 112, 112]
        self.dec0 = DecoderBlock(in_channels=64, skip_channels=0, out_channels=32)      # -> [B, 32, 224, 224]

        # Final 1x1 conv predicting 2 channels (a, b) bounded to [-1, 1]
        self.head = nn.Sequential(
            nn.Conv2d(32, 2, kernel_size=1),
            nn.Tanh(),
        )

        self.set_encoder_trainable(not freeze_encoder)

    def _load_milestone1_weights(self, backbone: nn.Module, checkpoint_path: str | Path) -> None:
        """Maps weights saved from TransferLearningEncoder (encoder.features.0..7) into ResNet-18."""
        state = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]

        # TransferLearningEncoder stored children[:-2] as encoder.features.0 through encoder.features.7
        prefix_map = {
            "encoder.features.0.": "conv1.",
            "encoder.features.1.": "bn1.",
            "encoder.features.4.": "layer1.",
            "encoder.features.5.": "layer2.",
            "encoder.features.6.": "layer3.",
            "encoder.features.7.": "layer4.",
        }

        mapped_state = {}
        for k, v in state.items():
            for old_prefix, new_prefix in prefix_map.items():
                if k.startswith(old_prefix):
                    mapped_state[new_prefix + k[len(old_prefix):]] = v

        if mapped_state:
            backbone.load_state_dict(mapped_state, strict=False)
            print(f"Loaded {len(mapped_state)} Milestone 1 encoder tensors from {checkpoint_path}")

    def set_encoder_trainable(self, trainable: bool) -> None:
        """Freeze or unfreeze all ResNet-18 encoder layers."""
        for stage in (self.enc0, self.enc1, self.enc2, self.enc3, self.enc4):
            for param in stage.parameters():
                param.requires_grad = trainable

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder forward pass
        s0 = self.enc0(x)               # [B, 64, 112, 112]
        s1 = self.enc1(self.pool0(s0))  # [B, 64, 56, 56]
        s2 = self.enc2(s1)              # [B, 128, 28, 28]
        s3 = self.enc3(s2)              # [B, 256, 14, 14]
        b = self.enc4(s3)               # [B, 512, 7, 7]

        # Decoder forward pass with skip connections
        d4 = self.dec4(b, s3)           # [B, 256, 14, 14]
        d3 = self.dec3(d4, s2)          # [B, 128, 28, 28]
        d2 = self.dec2(d3, s1)          # [B, 64, 56, 56]
        d1 = self.dec1(d2, s0)          # [B, 64, 112, 112]
        d0 = self.dec0(d1, None)        # [B, 32, 224, 224]

        return self.head(d0)            # [B, 2, 224, 224]