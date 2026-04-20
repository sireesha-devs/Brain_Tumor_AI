import torch
import torch.nn as nn
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
from src.model_arch import HighLevelBrainModel
from src.model_arch_dense import DenseBrainModel
import os

def run_ultimate_inference():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Load the Two Experts
    model_b4 = HighLevelBrainModel(num_classes=4).to(device)
    model_b4.load_state_dict(torch.load('models/best_brain_model.pth'))
    model_b4.eval()

    model_dense = DenseBrainModel(num_classes=4).to(device)
    model_dense.load_state_dict(torch.load('models/dense_expert.pth'))
    model_dense.eval()

    # 2. Setup Data (384x384 resolution)
    test_transform = transforms.Compose([
        transforms.Resize((384, 384)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    test_dataset = datasets.ImageFolder('data/Testing', transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False) # Smaller batch for VRAM safety

    # 3. Define TTA Transforms (The 5 Views)
    tta_ops = [
        lambda x: x,                                  # Original
        lambda x: torch.flip(x, dims=[3]),            # Horizontal Flip
        lambda x: torch.flip(x, dims=[2]),            # Vertical Flip
        lambda x: transforms.functional.rotate(x, 15), # Rotation +
        lambda x: transforms.functional.rotate(x, -15) # Rotation -
    ]

    correct, total = 0, 0
    print("🚀 Running Ultimate TTA-Ensemble (B4 + DenseNet + 5-View TTA)...")

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            # This variable stores the "Total Wisdom" of all models and views
            final_probabilities = torch.zeros(inputs.size(0), 4).to(device)

            for op in tta_ops:
                aug_img = op(inputs)
                
                # Get soft-probs from both models (weighted 70/30)
                prob_b4 = torch.softmax(model_b4(aug_img), dim=1)
                prob_dense = torch.softmax(model_dense(aug_img), dim=1)
                
                # Cumulative addition of probabilities
                final_probabilities += (0.7 * prob_b4) + (0.3 * prob_dense)

            # Average and find the winner
            _, predicted = torch.max(final_probabilities, 1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    final_acc = 100. * correct / total
    print(f"\n🏆 ULTIMATE ACCURACY REACHED: {final_acc:.2f}%")

if __name__ == "__main__":
    run_ultimate_inference()