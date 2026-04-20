import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image
import cv2

def plot_confusion_matrix(model, test_loader, classes, device):
    model.eval()
    y_true = []
    y_pred = []
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
            
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=classes, yticklabels=classes, cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Brain Tumor Classification: Confusion Matrix')
    plt.savefig('results/confusion_matrix.png')
    print("✅ Confusion Matrix saved to results/")
    print("\nClassification Report:\n", classification_report(y_true, y_pred, target_names=classes))

def generate_gradcam(model, image_tensor, original_image, target_layer, label_name):
    # Grad-CAM highlights the "Attention" areas
    cam = GradCAM(model=model, target_layers=[target_layer])
    targets = [ClassifierOutputTarget(0)] # Change based on class index
    
    grayscale_cam = cam(input_tensor=image_tensor.unsqueeze(0), targets=targets)[0, :]
    visualization = show_cam_on_image(original_image, grayscale_cam, use_rgb=True)
    
    plt.imshow(visualization)
    plt.title(f"Grad-CAM: Explaining {label_name} detection")
    plt.axis('off')
    plt.savefig(f'results/gradcam_{label_name}.png')
    print(f"✅ Grad-CAM for {label_name} saved!")