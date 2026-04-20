import torch
import torch.nn as nn
import torchvision.models as models

class DenseNetAttention(nn.Module):
    def __init__(self, num_classes=4):
        super(DenseNetAttention, self).__init__()
        # Load a powerful DenseNet-121 backbone
        self.backbone = models.densenet121(weights='IMAGENET1K_V1')
        
        # Remove the original classifier
        num_features = self.backbone.classifier.in_features
        self.backbone.classifier = nn.Identity()

        # Add your custom Attention layer (The IEEE 'special sauce')
        self.attention = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Linear(512, num_features),
            nn.Sigmoid()
        )

        # Final Classification Head
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(num_features, num_classes)
        )

    def forward(self, x):
        features = self.backbone(x)
        # Apply self-attention to the feature vector
        attn_weights = self.attention(features)
        focused_features = features * attn_weights
        return self.classifier(focused_features)

# Test it
model = DenseNetAttention(num_classes=4)
print("✅ Hybrid DenseNet-Attention initialized for IEEE-level accuracy!")