import torch
from src.model_arch_attention import AttentionBrainModel
from src.dataset import get_advanced_loaders
import torch.nn.functional as F

def evaluate_with_tta():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, test_loader, _ = get_advanced_loaders('data/', batch_size=8)
    
    model = AttentionBrainModel(num_classes=4).to(device)
    model.load_state_dict(torch.load('models/ultimate_attention_best.pth'))
    model.eval()

    correct = 0
    total = 0

    print("🧠 Starting TTA Evaluation... (Looking at images from multiple angles)")

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            # 1. Original Image
            out1 = model(inputs)
            
            # 2. Flipped Image (Horizontal)
            out2 = model(torch.flip(inputs, [3]))
            
            # 3. Flipped Image (Vertical)
            out3 = model(torch.flip(inputs, [2]))

            # Average the "votes"
            final_output = (out1 + out2) / 2
            
            _, predicted = final_output.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    final_acc = 100. * correct / total
    print(f"\n✅ FINAL ACCURACY WITH TTA: {final_acc:.2f}%")
    print("--------------------------------------------------")

if __name__ == "__main__":
    evaluate_with_tta()