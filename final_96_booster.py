import torch
from src.model_arch_attention import AttentionBrainModel
from src.dataset import get_advanced_loaders

def run_booster():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, test_loader, _ = get_advanced_loaders('data/', batch_size=1) # Single image for precision
    
    model = AttentionBrainModel(num_classes=4).to(device)
    model.load_state_dict(torch.load('models/ultimate_attention_best.pth'))
    model.eval()

    correct = 0
    total = 0
    print("🚀 Running Multi-Scale Booster... Aiming for 96%+")

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            # 3-Way Voting System
            out_orig = model(inputs)                       # Original
            out_flip = model(torch.flip(inputs, [3]))      # Horizontal Flip
            out_blur = torch.nn.functional.avg_pool2d(inputs, 3, stride=1, padding=1)
            out_blur = model(out_blur)                     # Slight Denoise view
            
            # Combine the intelligence of all 3 views
            final_pred = (out_orig * 0.5) + (out_flip * 0.3) + (out_blur * 0.2)
            
            _, predicted = final_pred.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    print(f"\n✨ BOOSTER ACCURACY: {(100. * correct / total):.2f}%")

if __name__ == "__main__":
    run_booster()