"""
CLIP-based Zero-Shot Cloud Classifier
Loads CLIP, predicts cloud type for images using zero-shot classification
against candidate labels, and reports confidence scores.
"""

import os
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

# ---- Config ----
MODEL_NAME = "openai/clip-vit-base-patch32"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# CCSN short-code to full meteorological name mapping
CANDIDATE_LABELS = {
    "Ci": "cirrus clouds",
    "Cs": "cirrostratus clouds",
    "Cc": "cirrocumulus clouds",
    "Ac": "altocumulus clouds",
    "As": "altostratus clouds",
    "Cu": "cumulus clouds",
    "Cb": "cumulonimbus storm clouds",
    "Ns": "nimbostratus rain clouds",
    "Sc": "stratocumulus clouds",
    "St": "stratus clouds",
    "Ct": "contrail clouds",
}

def load_model():
    print(f"Loading CLIP model on {DEVICE}...")
    model = CLIPModel.from_pretrained(MODEL_NAME).to(DEVICE)
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)
    print("Model loaded.\n")
    return model, processor

def predict_single_image(image_path, model, processor):
    image = Image.open(image_path).convert("RGB")
    label_texts = list(CANDIDATE_LABELS.values())
    label_codes = list(CANDIDATE_LABELS.keys())

    inputs = processor(text=label_texts, images=image, return_tensors="pt", padding=True).to(DEVICE)

    with torch.no_grad():
        outputs = model(**inputs)
        logits_per_image = outputs.logits_per_image
        probs = logits_per_image.softmax(dim=1).cpu().numpy()[0]

    # Sort predictions by confidence, highest first
    results = sorted(zip(label_codes, label_texts, probs), key=lambda x: x[2], reverse=True)
    return results

if __name__ == "__main__":
    model, processor = load_model()

    # Test on one sample image (pick from Cu folder)
    test_image = "data/raw/clouds/CCSN_v2/Cu"
    sample_file = os.listdir(test_image)[0]
    sample_path = os.path.join(test_image, sample_file)

    print(f"Testing image: {sample_path}")
    print(f"(Ground truth folder: Cu — Cumulus)\n")

    results = predict_single_image(sample_path, model, processor)

    print("Predictions (sorted by confidence):")
    for code, label, prob in results:
        print(f"  {code:4s} ({label:30s}) — {prob*100:.2f}%")

    top_code, top_label, top_conf = results[0]
    print(f"\nTop prediction: {top_code} ({top_label}) with {top_conf*100:.2f}% confidence")