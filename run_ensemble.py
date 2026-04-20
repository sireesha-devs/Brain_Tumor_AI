import torch
from src.model_arch import HighLevelBrainModel
from src.model_arch_dense import DenseBrainModel
from src.dataset import get_advanced_loaders

def run_ensemble():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, test_loader, classes = get_advanced_loaders('data/', batch_size=8)

    # Load Model 1 (EfficientNet-B4)
    model1 = HighLevelBrainModel(num_classes=4).to(device)
    model1.load_state_dict(torch.load('models/best_brain_model.pth'))
    model1.eval()

    # Load Model 2 (DenseNet-121)
    model2 = DenseBrainModel(num_classes=4).to(device)
    model2.load_state_dict(torch.load('models/dense_expert.pth'))
    model2.eval()

    correct, total = 0, 0
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            # Get predictions from both
            out1 = torch.softmax(model1(inputs), dim=1)
            out2 = torch.softmax(model2(inputs), dim=1)
            
            # ENSEMBLE: Average the wisdom of both experts
            final_probs = (0.7 * out1) + (0.3 * out2)
            _, predicted = final_probs.max(1)
            
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    print(f"🔥 FINAL ENSEMBLE ACCURACY: {100. * correct / total:.2f}%")

if __name__ == "__main__":
    run_ensemble()