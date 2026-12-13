"""Gradio demo: upload a leaf photo -> top-3 predicted classes with confidence.

Run from the project root:
    python app/app.py
Then open http://127.0.0.1:7860
"""
import json
from pathlib import Path

import gradio as gr
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
CKPT_PATH = ROOT / "models" / "resnet18_pretrained" / "best.pth"
CLASSES_PATH = ROOT / "classes.json"

# Must be identical to how the model was trained / evaluated (224x224, ImageNet mean/std).
IMG_SIZE = (224, 224)
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
TOP_K = 3
THRESHOLD = 0.7

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EXAMPLES = sorted(str(p) for p in (ROOT / "assets" / "examples").glob("*.*"))


def build_resnet18(num_classes):
    model = models.resnet18(weights=None)          # weights come from the checkpoint
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def load_model():
    classes = json.loads(CLASSES_PATH.read_text())
    model = build_resnet18(len(classes))
    ckpt = torch.load(CKPT_PATH, weights_only=True, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(DEVICE).eval()
    print(f"Loaded {CKPT_PATH.name} (epoch {ckpt.get('epoch')}, val_acc {ckpt.get('val_acc')}) on {DEVICE}")
    return model, classes


MODEL, CLASSES = load_model()
TRANSFORM = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def pretty(name: str) -> str:
    """'Tomato___Late_blight' -> 'Tomato - Late blight'"""
    return name.replace("___", " - ").replace("_", " ")


@torch.no_grad()
def predict(image):
    if image is None:
        return {}, ""
    x = TRANSFORM(image.convert("RGB")).unsqueeze(0).to(DEVICE)
    probs = torch.softmax(MODEL(x), dim=1)[0]
    top = probs.topk(TOP_K)
    result = {pretty(CLASSES[i]): float(p) for p, i in zip(top.values, top.indices)}
    note = ""
    if float(top.values[0]) < THRESHOLD:
        note = "Low confidence: this may not be one of the 39 supported classes."
    return result, note

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Leaf image"),
    outputs=[
        gr.Label(num_top_classes=TOP_K, label="Prediction"),   
        gr.Textbox(label="Note"),                              
    ],
    title="Plant Leaf Disease Classifier",
    description=(
        "ResNet18 fine-tuned on PlantVillage (39 classes, 224x224 input). "
        "Trained on lab-style photos with a plain background, so photos taken in the field "
        "may be less reliable. The class 'Background without leaves' means no leaf was detected."
    ),
    examples=EXAMPLES,      
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
