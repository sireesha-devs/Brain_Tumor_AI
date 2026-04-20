import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import GradScaler, autocast
import os
from tqdm import tqdm

from src.dataset import get_advanced_loaders
from src.model_arch import HighLevelBrainModel

# --- Utility Functions ---
def train_one_epoch(model, dataloader, criterion, optimizer, scaler, device, writer, epoch):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    loop = tqdm(dataloader, desc=f"Epoch {epoch+1} [Train]")
    
    for inputs, labels in loop:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()

        with autocast(): # Mixed Precision
            outputs = model(inputs)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    
    acc = 100. * correct / total
    writer.add_scalar('Loss/Train', running_loss/len(dataloader), epoch)
    writer.add_scalar('Acc/Train', acc, epoch)
    return acc

def validate(model, dataloader, criterion, device, writer, epoch):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            with autocast():
                outputs = model(inputs)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    acc = 100. * correct / total
    writer.add_scalar('Acc/Val', acc, epoch)
    return acc

# --- Main Execution ---
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 IEEE-Standard Training on: {device}")

    # B4 at 384x384 needs a smaller batch size for 6GB VRAM
    BATCH_SIZE = 8 
    train_loader, test_loader, classes = get_advanced_loaders('data/', batch_size=BATCH_SIZE)

    model = HighLevelBrainModel(num_classes=len(classes)).to(device)
    
    # Label Smoothing 0.1 is key for medical accuracy
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1) 
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)
    scaler = GradScaler()
    writer = SummaryWriter('logs/BrainNet_V2_EfficientB4')

    best_acc, patience = 0.0, 0
    for epoch in range(30):
        train_acc = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device, writer, epoch)
        val_acc = validate(model, test_loader, criterion, device, writer, epoch)
        scheduler.step()

        print(f"Epoch {epoch+1}: Train {train_acc:.2f}% | Val {val_acc:.2f}%")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), 'models/best_brain_model.pth')
            patience = 0
            print(f"🌟 New Record: {best_acc:.2f}%")
        else:
            patience += 1
            if patience >= 8: break

    print(f"✅ Final Best Accuracy: {best_acc:.2f}%")
    writer.close()

if __name__ == "__main__":
    main()