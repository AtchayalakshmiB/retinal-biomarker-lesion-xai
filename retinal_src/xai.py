import cv2
import numpy as np
import torch

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.target_layer.register_forward_hook(self.save_activation)
        # Register full backward hook if available, otherwise backward hook
        if hasattr(self.target_layer, 'register_full_backward_hook'):
            self.target_layer.register_full_backward_hook(self.save_gradient)
        else:
            self.target_layer.register_backward_hook(self.save_gradient)
            
    def save_activation(self, module, input, output):
        self.activations = output
        
    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]
        
    def generate_heatmap(self, input_tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        """
        Generates a 2D float Grad-CAM heatmap in range [0, 1].
        """
        self.model.eval()
        # Forward pass
        output = self.model(input_tensor)
        
        # Zero gradients
        self.model.zero_grad()
        
        # Calculate loss on target class
        loss = output[0, class_idx]
        loss.backward()
        
        # Get gradients and activations
        gradients = self.gradients.cpu().data.numpy()[0]
        activations = self.activations.cpu().data.numpy()[0]
        
        # Global Average Pooling of gradients (weights)
        weights = np.mean(gradients, axis=(1, 2))
        
        # Weighted combination of activations
        cam = np.zeros(activations.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * activations[i, :, :]
            
        # ReLU to keep features with positive influence
        cam = np.maximum(cam, 0)
        
        # Resize to input tensor image size (224x224)
        cam = cv2.resize(cam, (input_tensor.shape[2], input_tensor.shape[3]))
        
        # Normalize between [0, 1]
        denom = np.max(cam) - np.min(cam)
        if denom > 0:
            cam = (cam - np.min(cam)) / denom
        else:
            cam = np.zeros_like(cam)
            
        return cam

def overlay_heatmap(original_img: np.ndarray, heatmap: np.ndarray, alpha: float = 0.6) -> np.ndarray:
    """
    Overlays a Grad-CAM heatmap on the original RGB image.
    Args:
        original_img: RGB image, shape (H, W, 3), range [0, 255], uint8
        heatmap: 2D float array, shape (H, W), range [0, 1]
        alpha: weight of the original image in blending
    Returns:
        RGB blended image, shape (H, W, 3)
    """
    # Resize heatmap to match original image dimensions if they differ
    h, w, _ = original_img.shape
    heatmap_resized = cv2.resize(heatmap, (w, h))
    
    # Create mask of the retina circle (non-black pixels)
    gray = cv2.cvtColor(original_img, cv2.COLOR_RGB2GRAY)
    _, retina_mask = cv2.threshold(gray, 15, 255, cv2.THRESH_BINARY)
    # Smooth the mask to remove noise in the corners
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    retina_mask = cv2.morphologyEx(retina_mask, cv2.MORPH_CLOSE, kernel)
    retina_mask = cv2.morphologyEx(retina_mask, cv2.MORPH_OPEN, kernel)
    
    # Zero out the heatmap in the background (where retina_mask is 0)
    heatmap_resized[retina_mask == 0] = 0.0
    
    # Scale heatmap to [0, 255] and convert to uint8
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    
    # Apply JET color map (OpenCV applies in BGR space)
    heatmap_color_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color_rgb = cv2.cvtColor(heatmap_color_bgr, cv2.COLOR_BGR2RGB)
    
    # Blend images
    blended = cv2.addWeighted(original_img, alpha, heatmap_color_rgb, 1.0 - alpha, 0)
    
    # Force original background pixels to stay completely original/black
    blended[retina_mask == 0] = original_img[retina_mask == 0]
    
    return blended
