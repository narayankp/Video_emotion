# src/model.py
import torch
import torch.nn as nn
import torchvision.models as models


class EmotionModel(nn.Module):
    def __init__(self, num_classes=7, pretrained=True):
        super().__init__()
        self.backbone = models.resnet18(pretrained=pretrained)
        # Replace the final fully connected layer
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)


if __name__ == '__main__':
    m = EmotionModel(7)
    x = torch.randn(1, 3, 224, 224)
    y = m(x)
    print(y.shape)
