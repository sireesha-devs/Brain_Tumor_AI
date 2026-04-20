import torch
import torch.nn as nn
import torch.optim as optim
from src.model_arch_attention import AttentionBrainModel
from src.dataset import get_advanced_loaders

def train_attention():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Load Data
    train_loader, test_loader, classes = get_advanced_loaders('data/', batch_size=8)
    
    # 2. Initialize Model
    model = AttentionBrainModel(num_classes=4).to(device)
    
    # 3. FREEZE BACKBONE: Only train the new Attention + Classifier
    for name, param in model.backbone.named_parameters():
        param.requires_grad = False
    
    # 4. Optimizer (Only for parameters that require grad)
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=3e-4, weight_decay=1e-2)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    
    print("🧠 Training the Attention Head (Backbone Frozen)...")

    best_acc = 0.0
    for epoch in range(15): # 15 epochs is enough for just the head
        model.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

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
        print(f"Epoch {epoch+1} | Loss: {running_loss/len(train_loader):.4f} | Val Acc: {val_acc:.2f}%")
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), 'models/attention_model.pth')
            print(f"⭐ New Best Attention Accuracy: {best_acc:.2f}%")

if __name__ == "__main__":
    train_attention()