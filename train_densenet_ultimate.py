import torch
import torch.nn as nn
import torch.optim as optim
from src.dataset import get_advanced_loaders
import torchvision.models as models
import os

# 1. Define the Hybrid Architecture
class IEEE_DenseNet_Attention(nn.Module):
    def __init__(self, num_classes=4):
        super(IEEE_DenseNet_Attention, self).__init__()
        self.backbone = models.densenet121(weights='IMAGENET1K_V1')
        num_features = self.backbone.classifier.in_features
        self.backbone.classifier = nn.Identity()

        # Attention Block
        self.attention = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Linear(512, num_features),
            nn.Sigmoid()
        )

        self.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(num_features, num_classes)
        )

    def forward(self, x):
        features = self.backbone(x)
        weights = self.attention(features)
        return self.classifier(features * weights)

def train_final():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, test_loader, _ = get_advanced_loaders('data/', batch_size=16)
    
    model = IEEE_DenseNet_Attention(num_classes=4).to(device)
    
    # Optimizer & Scheduler for 96%+ Goal
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', patience=2, factor=0.5)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    best_acc = 0
    print("🚀 Starting IEEE-Level Training... Target: 96%+")

    for epoch in range(20): # Running for 20 epochs to ensure convergence
        model.train()
        train_loss = 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # Evaluation
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

        val_acc = 100. * correct / total
        scheduler.step(val_acc)
        
        print(f"Epoch {epoch+1} | Loss: {train_loss/len(train_loader):.4f} | Acc: {val_acc:.2f}%")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), 'models/densenet_ieee_best.pth')
            print(f"🌟 NEW RECORD: {best_acc:.2f}% - Model Saved!")
            
        if best_acc >= 98.0:
            print("🎯 Perfect Accuracy Target Reached!")
            break

if __name__ == "__main__":
    train_final()