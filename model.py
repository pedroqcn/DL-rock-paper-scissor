import torch
from torch import nn

CLASS_NAMES = ("rock", "paper", "scissors")


def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2),
    )


class GestureCNN(nn.Module):
    """Classify an RGB hand crop into rock, paper, or scissors."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32),
            conv_block(32, 64),
            conv_block(64, 128),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(start_dim=1),
            nn.Dropout(p=0.2),
            nn.Linear(128, len(CLASS_NAMES)),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images))


class SpatialGestureCNN(GestureCNN):
    """Retain the position of hand features on a 4 × 4 grid."""

    def __init__(self):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(4)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 4 * 4, 128), nn.LayerNorm(128),
            nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, len(CLASS_NAMES)),
        )

    def forward(self, images):
        return self.classifier(self.pool(self.features(images)))
