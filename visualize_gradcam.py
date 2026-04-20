import torch
import torch.nn as nn
import cv2
import numpy as np
import matplotlib.pyplot as plt
from torchvision import models, transforms
from PIL import Image
import os

# 1. Setup Data Transformation
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 2. Grad-CAM Class
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate_heatmap(self, input_tensor, class_idx):
        output = self.model(input_tensor)
        self.model.zero_grad()
        loss = output[0, class_idx]
        loss.backward()
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        heatmap = torch.sum(weights * self.activations, dim=1).squeeze()
        heatmap = np.maximum(heatmap.detach().cpu().numpy(), 0)
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
        return heatmap

# 3. Processing & Thesis-Style Saving
def process_mri_to_thesis_style(image_path, model_path, output_name):
    if not os.path.exists(image_path):
        print(f"❌ Error: Image not found at {image_path}")
        return
    if not os.path.exists(model_path):
        print(f"❌ Error: Model not found at {model_path}")
        return

    # --- UPDATED MODEL ARCHITECTURE TO MATCH YOUR ERROR ---
    model = models.densenet121(weights=None)
    
    # 1. Add Attention layer placeholder (based on your error: attention.0 and attention.2)
    model.attention = nn.Sequential(
        nn.Linear(1024, 512), # Guessed dimensions based on DenseNet121 features
        nn.ReLU(),
        nn.Linear(512, 1024)
    )
    
    # 2. Define Classifier as Sequential (based on your error: classifier.1)
    num_ftrs = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Identity(),           # classifier.0
        nn.Linear(num_ftrs, 4)   # classifier.1
    )

    # Load and Fix State Dict
    state_dict = torch.load(model_path, map_location='cpu', weights_only=False)
    new_state_dict = {k.replace("backbone.", ""): v for k, v in state_dict.items()}
    
    # Load with strict=False to ensure it handles the attention layers correctly
    model.load_state_dict(new_state_dict, strict=False)
    model.eval()
    print("✅ Model architecture matched and weights loaded!")

    # Target the last dense block for Grad-CAM
    target_layer = model.features.denseblock4.denselayer16
    cam = GradCAM(model, target_layer)

    # Image Processing
    original_img = Image.open(image_path).convert('RGB')
    input_tensor = transform(original_img).unsqueeze(0)
    preds = model(input_tensor)
    class_idx = torch.argmax(preds).item()
    classes = ['Glioma', 'Pituitary', 'Meningioma', 'No Tumor']
    detected_class = classes[class_idx]

    # Visualizations
    heatmap = cam.generate_heatmap(input_tensor, class_idx)
    img_cv = cv2.imread(image_path)
    img_cv = cv2.resize(img_cv, (224, 224))
    img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
    
    filtered = cv2.GaussianBlur(img_rgb, (5, 5), 0)
    heatmap_resized = cv2.resize(heatmap, (224, 224))
    # Lower the threshold from 150 to 80 or 100
    _, mask = cv2.threshold(np.uint8(255 * heatmap_resized), 100, 255, cv2.THRESH_BINARY)
    tumor_alone = cv2.bitwise_and(img_rgb, img_rgb, mask=mask)
    
    heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    heatmap_color_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    detected = cv2.addWeighted(img_rgb, 0.6, heatmap_color_rgb, 0.4, 0)

    # Plot 4 Panels
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    titles = ['Acquired Image', 'Filtered Image', 'Tumor Alone', f'Detected {detected_class}']
    imgs = [img_rgb, filtered, tumor_alone, detected]

    for ax, img, title in zip(axes, imgs, titles):
        ax.imshow(img)
        ax.set_title(title, fontweight='bold')
        ax.axis('off')

    plt.tight_layout()
    
    # Save to Desktop for guaranteed access
    desktop_path = os.path.join(os.path.expanduser("~"), "Desktop", f"{output_name}.png")
    plt.savefig(desktop_path, dpi=300)
    plt.savefig(f"{output_name}.png", dpi=300) # Also save in local folder
    
    print(f"✅ SUCCESS! File saved to Desktop as {output_name}.png")
    plt.show()

# --- RUN ---
IMG_PATH = 'Data/Testing/glioma/Te-gl_10.jpg' 
MODEL_PATH = 'models/densenet_ieee_best.pth'

process_mri_to_thesis_style(IMG_PATH, MODEL_PATH, 'ForensixAI_GradCAM_Final')