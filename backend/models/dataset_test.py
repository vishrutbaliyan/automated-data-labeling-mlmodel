
import time
import torch
import pandas as pd

from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from backend.models.clip_model import predict_batch

# 1. Dataset settings
DATASET_DIR = "data/datasets"
BATCH_SIZE = 32

# 2. Load CIFAR-10 test dataset
dataset = datasets.CIFAR10(
    root=DATASET_DIR,
    train=False,
    download=False,
    transform=None
)

classes = dataset.classes

# 3. Batch loader
loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    collate_fn=lambda batch: (
        [item[0] for item in batch],
        torch.tensor([item[1] for item in batch])
    )
)

results = []
correct = 0
total = 0

start_time = time.time()

# 4. Process batches
for batch_index, (images, actual_labels) in enumerate(loader):

    probabilities = predict_batch(images, classes)

    predictions = probabilities.argmax(dim=1).cpu()

    for image_index in range(len(images)):
        actual = actual_labels[image_index].item()
        predicted = predictions[image_index].item()

        if actual == predicted:
            correct += 1

        total += 1

        results.append({
            "image_id": total,
            "actual_label": classes[actual],
            "predicted_label": classes[predicted],
            "score": round(
                probabilities[image_index, predicted].item(), 4
            ),
            "correct": actual == predicted
        })

    if (batch_index + 1) % 50 == 0:
        print(f"Processed: {total}/10000")

# 5. Calculate metrics
elapsed_time = time.time() - start_time
accuracy = (correct / total) * 100

# 6. Save results
df = pd.DataFrame(results)
df.to_csv("data/datasets/clip_results.csv", index=False)

print("\n===== CLIP BENCHMARK RESULTS =====")
print("Total images:", total)
print("Correct predictions:", correct)
print("Incorrect predictions:", total - correct)
print(f"Accuracy: {accuracy:.2f}%")
print(f"Processing time: {elapsed_time:.2f} seconds")
print("Results saved: data/datasets/clip_results.csv")
