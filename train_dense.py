import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from src.dataset import get_advanced_loaders
from src.model_arch_dense import DenseBrainModel

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    BATCH_SIZE = 12 # DenseNet is lighter than B4, so we can use a slightly larger batch
    
    train_loader, test_loader, classes = get_advanced_loaders('data/', batch_size=BATCH_SIZE)
    model = DenseBrainModel(num_classes=len(classes)).to(device)
    
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4)
    scaler = GradScaler()

    best_acc = 0.0
    print("🚀 Training Expert #2: DenseNet-121")

    for epoch in range(20): # 20 epochs is enough for a secondary expert
        model.train()
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            with autocast():
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        # Simple Validation
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        acc = 100. * correct / total
        print(f"Epoch {epoch+1}: Val Acc {acc:.2f}%")
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), 'models/dense_expert.pth')
            print(f"🌟 Saved new Dense Expert: {best_acc:.2f}%")

if __name__ == "__main__":
    main()