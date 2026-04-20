import torch
import torch.nn as nn
from torchvision import models

class AttentionBrainModel(nn.Module):
    def __init__(self, num_classes=4):
        super(AttentionBrainModel, self).__init__()
        # Load the champion B4
        self.backbone = models.efficientnet_b4(weights='IMAGENET1K_V1')
        
        # Get the feature size (1792 for B4)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity() # Remove the old head

        # The "Brain Upgrade": Multi-Head Self-Attention
        self.attention = nn.MultiheadAttention(embed_dim=in_features, num_heads=8, batch_first=True)
        
        self.classifier = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Linear(in_features, 512),
            nn.GELU(), # Better than ReLU for Transformers
            nn.Dropout(0.4),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        features = self.backbone(x) # [Batch, 1792]
        features = features.unsqueeze(1) # Add a sequence dimension for Attention
        
        # Apply Attention
        attn_output, _ = self.attention(features, features, features)
        attn_output = attn_output.squeeze(1)
        
        return self.classifier(attn_output)