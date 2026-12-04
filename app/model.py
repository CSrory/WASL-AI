from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision import transforms

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "arasl_cnn.pt"


class ArASLCNN(nn.Module):
    def __init__(self, num_classes=32):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(128, 192, 3, padding=1), nn.BatchNorm2d(192), nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.25), nn.Linear(192, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


PREPROCESS = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])


def load_model():
    if not MODEL_PATH.exists():
        return None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ArASLCNN()
    state = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()
    return model, device


def center_square(image: Image.Image) -> Image.Image:
    """Crop the centre square so a wide camera photo is not squashed into 64×64 (ArASL images are square)."""
    w, h = image.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    return image.crop((left, top, left + side, top + side))


def predict(image: Image.Image, loaded):
    model, device = loaded
    x = PREPROCESS(center_square(image.convert("RGB"))).unsqueeze(0).to(device)
    with torch.inference_mode():
        scores = torch.softmax(model(x), dim=1)[0]
    confidence, index = torch.max(scores, dim=0)
    return int(index.item()), float(confidence.item())
