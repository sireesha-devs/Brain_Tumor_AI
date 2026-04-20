import torch
import torch.nn as nn
import torch.optim as optim
from src.model_arch_attention import AttentionBrainModel
from src.dataset import get_advanced_loaders

def fine_tune():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, test_loader, classes = get_advanced_loaders('data/', batch_size=8)
    
    model = AttentionBrainModel(num_classes=4).to(device)
    
    # 🔄 LOAD THE SAVED PROGRESS FROM EPOCH 3
    model.load_state_dict(torch.load('models/ultimate_attention_best.pth'))
    
    for param in model.parameters():
        param.requires_grad = True
    
    optimizer = optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    
    print("🔓 RESUMING FROM 87.56%. Starting Surgical Fine-Tuning...")

    best_acc = 87.56 # Your new baseline
    for epoch in range(7): # Starting from your best Epoch 10 score
        model.train()
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        # Validation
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
        print(f"Fine-Tune Epoch {epoch+1} | Accuracy: {val_acc:.2f}%")
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), 'models/ultimate_attention_best.pth')
            print(f"🚀 BREAKTHROUGH! Saved: {best_acc:.2f}%")

if __name__ == "__main__":
    fine_tune()