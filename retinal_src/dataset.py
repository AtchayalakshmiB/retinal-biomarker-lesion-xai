import os
import pandas as pd
import numpy as np
import cv2
from PIL import Image
import torch
from torch.utils.data import Dataset
from retinal_src.preprocessing import apply_clahe, crop_retina_circle

class RFMiDDataset(Dataset):
    def __init__(self, csv_file: str, img_dir: str, transform=None, use_clahe: bool = True):
        """
        Args:
            csv_file (str): Path to the RFMiD labels CSV file.
            img_dir (str): Directory containing the PNG image files.
            transform (callable, optional): Optional transform to be applied on a sample.
            use_clahe (bool): Whether to apply CLAHE preprocessing on image load.
        """
        self.labels_df = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform
        self.use_clahe = use_clahe
        
        # Determine target disease classes (from index 2 onwards)
        # RFMiD headers: ID, Disease_Risk, DR, ARMD, MH, DN, ...
        self.classes = self.labels_df.columns[2:].tolist()
        
    def __len__(self):
        return len(self.labels_df)
        
    def __getitem__(self, idx):
        row = self.labels_df.iloc[idx]
        img_id = int(row['ID'])
        img_name = f"{img_id}.png"
        img_path = os.path.join(self.img_dir, img_name)
        
        # Load image
        image = cv2.imread(img_path)
        if image is None:
            # Try lowercase extension or other extension if necessary
            img_path_alt = os.path.join(self.img_dir, f"{img_id}.PNG")
            image = cv2.imread(img_path_alt)
            if image is None:
                raise FileNotFoundError(f"Retinal image path not found: {img_path}")
                
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Downscale to speed up preprocessing (CLAHE and cropping)
        image = cv2.resize(image, (512, 512), interpolation=cv2.INTER_AREA)
        
        # Crop the retina circle tightly to remove background black padding
        image = crop_retina_circle(image)
        
        # Apply contrast enhancement CLAHE
        if self.use_clahe:
            image = apply_clahe(image)
            
        # Convert to PIL Image for torchvision transforms
        image_pil = Image.fromarray(image)
        
        # Label is the multi-label vector of shape (45,) representing disease columns
        labels = row[2:].values.astype(np.float32)
        labels_tensor = torch.tensor(labels)
        
        if self.transform:
            image_pil = self.transform(image_pil)
            
        return image_pil, labels_tensor, img_id
