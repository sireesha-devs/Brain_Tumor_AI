import torch
import os
from src.dataset import get_advanced_loaders
from src.model_arch import HighLevelBrainModel
from src.evaluate import plot_confusion_matrix, generate_gradcam
import matplotlib.pyplot as plt
from torchvision import transforms
from PIL import Image
import numpy as np

def main():
    # 1. Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔍 Evaluating on: {device}")
    
    if not os.path.exists('results'):
        os.makedirs('results')

    # 2. Load Data & Model
    data_dir = 'data/'
    _, test_loader, classes = get_advanced_loaders(data_dir, batch_size=32)
    
    model = HighLevelBrainModel(num_classes=len(classes)).to(device)
    
    # Load your trained weights
    model_path = 'models/best_brain_model.pth'
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path))
        print("✅ Trained weights loaded successfully!")
    else:
        print("❌ Error: best_brain_model.pth not found in models/ folder.")
        return

    # 3. Generate Confusion Matrix & Classification Report
    print("📊 Generating Confusion Matrix...")
    plot_confusion_matrix(model, test_loader, classes, device)

    # 4. Generate Grad-CAM (Pick one image from the Test folder)
    print("🧠 Generating Grad-CAM Heatmap...")
    # Let's pick a 'pituitary' tumor image for the example
    sample_path = os.path.join(data_dir, 'Testing/pituitary/Te-pi_357.jpg') # Verify this file exists
    
    if os.path.exists(sample_path):
        # Prepare image for Grad-CAM
        img = Image.open(sample_path).convert('RGB')
        img_resized = img.resize((224, 224))
        img_array = np.array(img_resized) / 255.0
        
        preprocess = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        input_tensor = preprocess(img_resized).to(device)
        
        # We target the last layer of the EfficientNet backbone
        target_layer = model.backbone._conv_head
        
        generate_gradcam(model, input_tensor, img_array, target_layer, "Pituitary_Tumor")
    else:
        print("⚠️ Sample image for Grad-CAM not found. Check the file path in run_evaluation.py")

    print("\n🎉 All results are saved in the 'results/' folder!")

if __name__ == "__main__":
    main()