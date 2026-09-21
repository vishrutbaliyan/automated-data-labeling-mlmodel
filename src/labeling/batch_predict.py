"""
Batch CLIP Prediction over the full CCSN cloud dataset.
Reads labels.csv (ground truth), runs CLIP zero-shot prediction on every image,
records the predicted label + confidence, and saves results + accuracy summary.
"""

import os
import csv
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

# ---- Config ----
MODEL_NAME = "openai/clip-vit-base-patch32"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
INPUT_CSV = os.path.join("data", "labels", "cloud_labels.csv")
OUTPUT_CSV = os.path.join("outputs", "predictions", "cloud_predictions.csv")
CONFIDENCE_THRESHOLD = 0.35  # below this = "weak label", flagged for review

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

def read_ground_truth(csv_path):
    rows = []
    with open(csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows

def predict_batch(rows, model, processor):
    label_codes = list(CANDIDATE_LABELS.keys())
    label_texts = list(CANDIDATE_LABELS.values())

    results = []
    correct_count = 0
    weak_label_count = 0

    total = len(rows)
    for i, row in enumerate(rows):
        image_path = row["image_path"]
        ground_truth = row["ground_truth_label"]

        try:
            image = Image.open(image_path).convert("RGB")
            inputs = processor(text=label_texts, images=image, return_tensors="pt", padding=True).to(DEVICE)

            with torch.no_grad():
                outputs = model(**inputs)
                probs = outputs.logits_per_image.softmax(dim=1).cpu().numpy()[0]

            best_idx = probs.argmax()
            predicted_label = label_codes[best_idx]
            confidence = float(probs[best_idx])

            is_correct = (predicted_label == ground_truth)
            is_weak = confidence < CONFIDENCE_THRESHOLD

            if is_correct:
                correct_count += 1
            if is_weak:
                weak_label_count += 1

            results.append({
                "image_path": image_path,
                "ground_truth_label": ground_truth,
                "predicted_label": predicted_label,
                "confidence": round(confidence, 4),
                "correct": is_correct,
                "weak_label": is_weak
            })

        except Exception as e:
            print(f"  Error on {image_path}: {e}")

        if (i + 1) % 200 == 0 or (i + 1) == total:
            print(f"Processed {i+1}/{total} images...")

    return results, correct_count, weak_label_count

def write_results(results, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "image_path", "ground_truth_label", "predicted_label",
            "confidence", "correct", "weak_label"
        ])
        writer.writeheader()
        writer.writerows(results)

if __name__ == "__main__":
    model, processor = load_model()

    print("Reading ground truth labels...")
    rows = read_ground_truth(INPUT_CSV)
    print(f"Total images to process: {len(rows)}\n")

    results, correct_count, weak_label_count = predict_batch(rows, model, processor)

    write_results(results, OUTPUT_CSV)

    total = len(results)
    accuracy = (correct_count / total) * 100 if total > 0 else 0
    weak_pct = (weak_label_count / total) * 100 if total > 0 else 0

    print("\n---- Summary ----")
    print(f"Total images processed: {total}")
    print(f"Correct predictions: {correct_count} ({accuracy:.2f}%)")
    print(f"Weak labels (confidence < {CONFIDENCE_THRESHOLD*100:.0f}%): {weak_label_count} ({weak_pct:.2f}%)")
    print(f"\nResults saved to: {OUTPUT_CSV}")