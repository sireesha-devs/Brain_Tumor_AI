import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from train_densenet_ultimate import IEEE_DenseNet_Attention
from src.dataset import get_advanced_loaders

def plot_confusion_matrix():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, test_loader, _ = get_advanced_loaders('data/', batch_size=16)
    
    # Load your best model
    model = IEEE_DenseNet_Attention(num_classes=4).to(device)
    model.load_state_dict(torch.load('models/densenet_ieee_best.pth'))
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # Generate Matrix
    cm = confusion_matrix(all_labels, all_preds)
    classes = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix - Forensix AI (DenseNet-Attention)')
    plt.savefig('confusion_matrix.png')
    plt.show()

    print("\n--- Classification Report ---")
    print(classification_report(all_labels, all_preds, target_names=classes))

if __name__ == "__main__":
    plot_confusion_matrix()