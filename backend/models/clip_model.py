from PIL import Image
import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor

MODEL_ID = "openai/clip-vit-base-patch32"

device = "cuda" if torch.cuda.is_available() else "cpu"

model = CLIPModel.from_pretrained(MODEL_ID).to(device)
processor = CLIPProcessor.from_pretrained(MODEL_ID)

model.eval()


def extract_image_embeddings(images: list[Image.Image]) -> torch.Tensor:
    """Return L2-normalized CLIP image embeddings of shape (N, D)."""
    rgb_images = [img.convert("RGB") for img in images]
    inputs = processor(images=rgb_images, return_tensors="pt").to(device)
    with torch.no_grad():
        features = model.get_image_features(**inputs)
    tensor = features.pooler_output if hasattr(features, "pooler_output") else features
    return F.normalize(tensor.float(), p=2, dim=-1)


def predict_image(image_path: str, labels: list[str], use_active_learning: bool = True):
    image = Image.open(image_path).convert("RGB")

    inputs = processor(
        text=labels,
        images=image,
        return_tensors="pt",
        padding=True,
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = outputs.logits_per_image.softmax(dim=1)

    if use_active_learning:
        from backend.active_learning.learner import CLIP_ADAPTER_PATH, apply_clip_adapter

        if CLIP_ADAPTER_PATH.is_file():
            embeddings = extract_image_embeddings([image])
            probabilities = apply_clip_adapter(embeddings, probabilities, labels)

    probs_row = probabilities[0]
    results = [
        {
            "label": label,
            "score": round(prob.item(), 4),
        }
        for label, prob in zip(labels, probs_row)
    ]

    results.sort(key=lambda x: x["score"], reverse=True)
    return results


def predict_batch(images, labels: list[str], use_active_learning: bool = True):
    image_list = [img.convert("RGB") for img in images]
    inputs = processor(
        text=[f"a photo of a {label}" for label in labels],
        images=image_list,
        return_tensors="pt",
        padding=True,
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = outputs.logits_per_image.softmax(dim=1)

    if use_active_learning and image_list:
        from backend.active_learning.learner import CLIP_ADAPTER_PATH, apply_clip_adapter

        if CLIP_ADAPTER_PATH.is_file():
            embeddings = extract_image_embeddings(image_list)
            probabilities = apply_clip_adapter(embeddings, probabilities, labels)

    return probabilities
