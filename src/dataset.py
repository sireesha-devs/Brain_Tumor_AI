import os
import torch
from torchvision import transforms, datasets
from torch.utils.data import DataLoader

def get_advanced_loaders(data_dir, batch_size=8):
    transform = transforms.Compose([
        transforms.Resize((384, 384)), # High-resolution for B4
        transforms.AutoAugment(transforms.AutoAugmentPolicy.IMAGENET), # Professional Augmentation
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    # Load from the Training and Testing folders you set up
    train_dataset = datasets.ImageFolder(os.path.join(data_dir, 'Training'), transform=transform)
    test_dataset = datasets.ImageFolder(os.path.join(data_dir, 'Testing'), transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    return train_loader, test_loader, train_dataset.classes