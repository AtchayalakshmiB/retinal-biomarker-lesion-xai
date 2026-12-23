import cv2
import numpy as np
from PIL import Image
import torchvision.transforms as transforms

def crop_retina_circle(image: np.ndarray) -> np.ndarray:
    """
    Crops the retinal image tightly around the active circular fundus as a square,
    removing surrounding black padding.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    _, thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        if w > image.shape[1] * 0.3 and h > image.shape[0] * 0.3:
            # Create a square bounding box centered at the contour's centroid
            cx, cy = x + w // 2, y + h // 2
            side = max(w, h)
            
            # Find coordinates
            x1 = max(0, cx - side // 2)
            y1 = max(0, cy - side // 2)
            
            # Ensure it fits image bounds
            x2 = min(image.shape[1], x1 + side)
            y2 = min(image.shape[0], y1 + side)
            
            # Adjust x1, y1 again if side bounds were truncated
            x1 = max(0, x2 - side)
            y1 = max(0, y2 - side)
            
            return image[y1:y2, x1:x2]
    return image

def apply_clahe(image: np.ndarray, clip_limit: float = 2.0, tile_grid_size: tuple = (8, 8)) -> np.ndarray:
    """
    Applies CLAHE (Contrast Limited Adaptive Histogram Equalization) on the L channel of LAB space.
    This enhances local contrast while maintaining color balance.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    cl = clahe.apply(l)
    enhanced_lab = cv2.merge((cl, a, b))
    enhanced_rgb = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)
    return enhanced_rgb

def get_train_transforms(target_size: tuple = (224, 224)):
    """
    Returns torchvision transforms for training data, including data augmentation.
    Uses RandomResizedCrop to break border bias.
    """
    return transforms.Compose([
        transforms.RandomResizedCrop(target_size, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

def get_val_transforms(target_size: tuple = (224, 224)):
    """
    Returns torchvision transforms for validation/test data (no augmentation, only preprocessing).
    """
    return transforms.Compose([
        transforms.Resize(target_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
