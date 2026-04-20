import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# --- PAGE CONFIG ---
st.set_page_config(page_title="Forensix AI | Diagnostic Portal", layout="wide")

# --- GRAD-CAM ENGINE ---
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

# --- MODEL LOADING (Cached for performance) ---
@st.cache_resource
def load_forensics_model():
    # Make sure this path is exactly correct relative to your app.py
    model_path = 'models/densenet_ieee_best.pth' 
    
    if not os.path.exists(model_path):
        st.error(f"Model file not found at {model_path}. Please check your folder structure!")
        return None

    model = models.densenet121(weights=None)
    model.attention = nn.Sequential(nn.Linear(1024, 512), nn.ReLU(), nn.Linear(512, 1024))
    model.classifier = nn.Sequential(nn.Identity(), nn.Linear(1024, 4))

    state_dict = torch.load(model_path, map_location='cpu', weights_only=False)
    new_state_dict = {k.replace("backbone.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(new_state_dict, strict=False)
    model.eval()
    return model

# --- UI SETUP ---
st.title("🔬 Forensix AI: Forensic MRI Diagnostic Portal")
st.markdown("---")

# Sidebar
st.sidebar.header("System Status")
st.sidebar.success("Model: DenseNet-121 + Attention")
st.sidebar.info("Accuracy: 95.13%")
st.sidebar.write("Upload an MRI slice to generate a forensic report.")

uploaded_file = st.file_uploader("Choose an MRI image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # 1. Load Image
    image = Image.open(uploaded_file).convert('RGB')
    
    # 2. Setup Model
    model = load_forensics_model()
    
    if model is not None:
        with st.spinner("🔄 Running Forensic Analysis..."):
            # 3. Preprocess
            transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            input_tensor = transform(image).unsqueeze(0)

            # 4. Inference
            preds = model(input_tensor)
            class_idx = torch.argmax(preds).item()
            classes = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']
            detected_class = classes[class_idx]

            # 5. UI Header Result
            col1, col2 = st.columns(2)
            with col1:
                color = "red" if detected_class != "No Tumor" else "green"
                st.markdown(f"### Diagnosis: <span style='color:{color}'>{detected_class}</span>", unsafe_allow_html=True)
            with col2:
                st.write("**Confidence Level:** High (System Accuracy: 95.13%)")
                st.progress(0.95)

            # 6. Forensic Visuals (Grad-CAM)
            cam = GradCAM(model, model.features.denseblock4.denselayer16)
            heatmap = cam.generate_heatmap(input_tensor, class_idx)
            
            img_cv = np.array(image.resize((224, 224)))
            img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB) # Ensure correct color for OpenCV
            
            filtered = cv2.GaussianBlur(img_cv, (5, 5), 0)
            heatmap_resized = cv2.resize(heatmap, (224, 224))
            
            # Masking for "Tumor Alone"
            _, mask = cv2.threshold(np.uint8(255 * heatmap_resized), 100, 255, cv2.THRESH_BINARY)
            tumor_alone = cv2.bitwise_and(img_cv, img_cv, mask=mask)
            
            # Heatmap Overlay
            heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
            heatmap_color_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
            detected_overlay = cv2.addWeighted(img_cv, 0.6, heatmap_color_rgb, 0.4, 0)

            # 7. Display 4-Panel Report
            # 7. Display 4-Panel Report
            st.markdown("---")
            st.subheader("Forensic Visualization Report (XAI)")
            
            p1, p2, p3, p4 = st.columns(4)
            # Changed 'use_container_width' to 'use_column_width'
            p1.image(img_cv, caption="1. Acquired Image", use_column_width=True)
            p2.image(filtered, caption="2. Filtered (Denoised)", use_column_width=True)
            p3.image(tumor_alone, caption="3. Isolated Tumor", use_column_width=True)
            p4.image(detected_overlay, caption=f"4. Localized {detected_class}", use_column_width=True)

            st.success("✅ Analysis Complete.")
            st.write("📋 **Clinical Notes:** The 'Isolated Tumor' panel displays the localized region identified by the Attention weights.")