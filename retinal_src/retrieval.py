import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from retinal_src.preprocessing import get_val_transforms
from retinal_src.dataset import RFMiDDataset

class RetinalRetrievalSystem:
    def __init__(self, model, train_csv: str, train_img_dir: str, device):
        self.model = model.to(device)
        self.model.eval()
        self.device = device
        
        # Load training labels metadata
        self.labels_df = pd.read_csv(train_csv)
        self.train_img_dir = train_img_dir
        
        # Create dataset to lookup classes
        self.dataset = RFMiDDataset(csv_file=train_csv, img_dir=train_img_dir, transform=get_val_transforms(), use_clahe=True)
        self.classes = self.dataset.classes
        
        self.embeddings = None
        self.img_ids = None
        
    def precompute_database(self, batch_size: int = 32, save_path: str = None, max_samples: int = None):
        """
        Extracts embeddings for all training images in the dataset and indexes them.
        """
        print("Precomputing embeddings database for retrieval...")
        
        if max_samples is not None:
            from torch.utils.data import Subset
            dataset_to_use = Subset(self.dataset, range(min(max_samples, len(self.dataset))))
        else:
            dataset_to_use = self.dataset
            
        loader = DataLoader(dataset_to_use, batch_size=batch_size, shuffle=False, num_workers=2)
        
        all_embeddings = []
        all_ids = []
        
        with torch.no_grad():
            for images, _, ids in loader:
                images = images.to(self.device)
                features = self.model.extract_features(images)
                # Normalize features to unit vectors for fast cosine similarity calculation
                features = features / torch.norm(features, dim=1, keepdim=True)
                
                all_embeddings.append(features.cpu().numpy())
                all_ids.extend(ids.tolist())
                
        self.embeddings = np.vstack(all_embeddings)
        self.img_ids = np.array(all_ids)
        
        if save_path:
            torch.save({
                'embeddings': self.embeddings,
                'img_ids': self.img_ids
            }, save_path)
            print(f"Embedding database saved to {save_path}")

    def load_database(self, load_path: str):
        """
        Loads precomputed embeddings database.
        """
        if not os.path.exists(load_path):
            raise FileNotFoundError(f"Embeddings file not found: {load_path}")
        data = torch.load(load_path, map_location='cpu', weights_only=False)
        self.embeddings = data['embeddings']
        self.img_ids = data['img_ids']
        print(f"Loaded embeddings database of shape {self.embeddings.shape}")
        
    def retrieve_similar_cases(self, query_tensor: torch.Tensor, top_n: int = 5) -> list:
        """
        Computes cosine similarity between query image and database, returning top N matches.
        """
        self.model.eval()
        with torch.no_grad():
            query_tensor = query_tensor.to(self.device)
            # Add batch dimension if missing
            if query_tensor.dim() == 3:
                query_tensor = query_tensor.unsqueeze(0)
                
            query_emb = self.model.extract_features(query_tensor)
            query_emb = query_emb / torch.norm(query_emb, dim=1, keepdim=True)
            query_emb = query_emb.cpu().numpy()
            
        if self.embeddings is None:
            raise ValueError("Retrieval database is empty. Precompute or load database first.")
            
        # Cosine similarity matrix multiplication (since vectors are normalized, dot product is cosine similarity)
        similarities = np.dot(self.embeddings, query_emb.T).squeeze()
        
        # Sort indices descending
        top_indices = np.argsort(similarities)[::-1][:top_n]
        
        results = []
        for idx in top_indices:
            match_id = int(self.img_ids[idx])
            sim_score = float(similarities[idx])
            
            # Fetch annotations from training dataframe
            row = self.labels_df[self.labels_df['ID'] == match_id].iloc[0]
            # Retrieve active diseases
            active_diseases = []
            for col in self.classes:
                if row[col] == 1:
                    active_diseases.append(col)
                    
            results.append({
                "id": match_id,
                "similarity": sim_score * 100.0, # percentage representation
                "diseases": active_diseases if active_diseases else ["Normal"],
                "image_path": os.path.join(self.train_img_dir, f"{match_id}.png")
            })
            
        return results
