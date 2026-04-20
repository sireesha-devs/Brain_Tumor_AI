import torch
import torch.nn as nn
from torchvision import models

class DenseBrainModel(nn.Module):
    def __init__(self, num_classes=4):
        super(DenseBrainModel, self).__init__()
        # DenseNet-121 is very memory efficient for your 6GB VRAM
        self.backbone = models.densenet121(weights='IMAGENET1K_V1')
        in_features = self.backbone.classifier.in_features
        
        self.backbone.classifier = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)