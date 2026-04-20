import torch
import torch.nn as nn
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import os
from src.model_arch import HighLevelBrainModel

def evaluate_with_tta(model, test_loader, device):
    model.eval()
    all_preds = []
    all_labels = []

    # Define the 5 TTA transforms
    tta_transforms = [
        lambda x: x,                              # Original
        lambda x: torch.flip(x, dims=[3]),        # Horizontal Flip
        lambda x: torch.flip(x, dims=[2]),        # Vertical Flip
        lambda x: transforms.functional.rotate(x, 10),  # Slight Rotation +
        lambda x: transforms.functional.rotate(x, -10)  # Slight Rotation -
    ]

    print("🧠 Starting TTA Evaluation (5-view averaging)...")
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            # Batch-wise TTA ensemble
            batch_outputs = torch.zeros(inputs.size(0), 4).to(device) # 4 = num_classes
            
            for t in tta_transforms:
                augmented_inputs = t(inputs)
                outputs = model(augmented_inputs)
                batch_outputs += torch.softmax(outputs, dim=1) # Average the probabilities
            
            batch_outputs /= len(tta_transforms)
            _, preds = torch.max(batch_outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return all_labels, all_preds

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = 'data/'
    model_path = 'models/best_brain_model.pth'

    # Standard testing transform (ensure 384x384 is used)
    test_transform = transforms.Compose([
        transforms.Resize((384, 384)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    test_dataset = datasets.ImageFolder(os.path.join(data_dir, 'Testing'), transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)
    
    # Load your trained model
    model = HighLevelBrainModel(num_classes=len(test_dataset.classes)).to(device)
    model.load_state_dict(torch.load(model_path))
    
    labels, preds = evaluate_with_tta(model, test_loader, device)

    # Print New Results
    print("\n📊 --- TTA ENHANCED RESULTS ---")
    print(classification_report(labels, preds, target_names=test_dataset.classes))
    
    cm = confusion_matrix(labels, preds)
    print("Confusion Matrix:")
    print(cm)

if __name__ == "__main__":
    main()