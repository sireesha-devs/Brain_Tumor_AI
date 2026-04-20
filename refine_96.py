import torch
import torch.nn as nn
import torch.optim as optim
from src.model_arch_attention import AttentionBrainModel
from src.dataset import get_advanced_loaders

def refine():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Batch size 4 for more frequent weight updates
    train_loader, test_loader, _ = get_advanced_loaders('data/', batch_size=4)
    
    model = AttentionBrainModel(num_classes=4).to(device)
    model.load_state_dict(torch.load('models/ultimate_attention_best.pth'))
    
    # ULTRA-LOW Learning Rate to prevent oscillations
    optimizer = optim.AdamW(model.parameters(), lr=5e-6, weight_decay=1e-5)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1) # Higher smoothing for better generalization

    print("🎯 STARTING ENDGAME REFINEMENT. Goal: 96%+")
    best_acc = 90.62

    for epoch in range(5):
        model.train()
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            # Teaching the model to handle flips
            if torch.rand(1) > 0.5:
                inputs = torch.flip(inputs, [3])
            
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
        print(f"Refine Epoch {epoch+1} | Accuracy: {val_acc:.2f}%")
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), 'models/ultimate_attention_best.pth')
            print(f"🔥 TOTAL BREAKTHROUGH! Saved: {best_acc:.2f}%")

if __name__ == "__main__":
    refine()