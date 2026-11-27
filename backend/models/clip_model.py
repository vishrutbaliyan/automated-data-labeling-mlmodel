
from PIL import Image
import torch
from transformers import CLIPProcessor, CLIPModel

MODEL_ID = "openai/clip-vit-base-patch32"

device = "cuda" if torch.cuda.is_available() else "cpu"

model = CLIPModel.from_pretrained(MODEL_ID).to(device)
processor = CLIPProcessor.from_pretrained(MODEL_ID)

model.eval()


def predict_image(image_path: str, labels: list[str]):
    image = Image.open(image_path).convert("RGB")

    inputs = processor(
        text=labels,
        images=image,
        return_tensors="pt",
        padding=True
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = outputs.logits_per_image.softmax(dim=1)[0]

    results = [
        {
            "label": label,
            "score": round(prob.item(), 4)
        }
        for label, prob in zip(labels, probabilities)
    ]

    results.sort(key=lambda x: x["score"], reverse=True)

    return results

def predict_batch(images, labels: list[str]):
    inputs = processor(
        text=[f"a photo of a {label}" for label in labels],
        images=list(images),
        return_tensors="pt",
        padding=True
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = outputs.logits_per_image.softmax(dim=1)

    return probabilities
