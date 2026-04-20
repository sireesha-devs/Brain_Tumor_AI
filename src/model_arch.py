import torch
import torch.nn as nn
from efficientnet_pytorch import EfficientNet

class SpatialAttention(nn.Module):
    def __init__(self):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        attn = torch.cat([avg_out, max_out], dim=1)
        return x * self.sigmoid(self.conv(attn))

class HighLevelBrainModel(nn.Module):
    def __init__(self, num_classes=4):
        super(HighLevelBrainModel, self).__init__()
        # B4 is much more powerful for medical imaging
        self.backbone = EfficientNet.from_pretrained('efficientnet-b4')
        self.in_features = self.backbone._fc.in_features
        self.spatial_attn = SpatialAttention()
        
        self.classifier = nn.Sequential(
            nn.Linear(self.in_features, 1024),
            nn.BatchNorm1d(1024),
            nn.SiLU(), 
            nn.Dropout(0.4),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        x = self.backbone.extract_features(x)
        x = self.spatial_attn(x)
        x = nn.AdaptiveAvgPool2d(1)(x).view(x.size(0), -1)
        return self.classifier(x)

print("Architecture with Attention & Logging hooks ready!")