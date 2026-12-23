import torch
import torch.nn as nn
import torchvision.models as models

class MultiLabelEfficientNet(nn.Module):
    def __init__(self, num_classes: int):
        super(MultiLabelEfficientNet, self).__init__()
        # Load pre-trained EfficientNet-B0
        # PyTorch torchvision version dependent weight loading
        try:
            self.backbone = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        except AttributeError:
            # Fallback for older torchvision versions
            self.backbone = models.efficientnet_b0(pretrained=True)
            
        in_features = self.backbone.classifier[1].in_features
        
        # Replace the final classification head
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.2, inplace=True),
            nn.Linear(in_features, num_classes)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)
        
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extracts raw feature representation (embeddings) from the global average pooling layer.
        This represents a 1280-dimensional embedding vector used for image similarity search.
        """
        features = self.backbone.features(x)
        features = self.backbone.avgpool(features)
        features = torch.flatten(features, 1)
        return features

    def get_last_conv_layer(self):
        """
        Returns the last convolutional layer in EfficientNetB0 for Grad-CAM.
        For EfficientNetB0, it is the last block of the features list (features[8]).
        """
        return self.backbone.features[-1]
