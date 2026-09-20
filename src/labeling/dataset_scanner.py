"""
Dataset Scanner — CCSN Cloud Dataset
Scans the folder structure, builds a labels.csv (image_path + ground_truth_label),
and validates every image by actually opening it (catches corrupt files).
"""

import os
import csv
from PIL import Image

# ---- Config ----
DATASET_ROOT = os.path.join("data", "raw", "clouds", "CCSN_v2")
OUTPUT_CSV = os.path.join("data", "labels", "cloud_labels.csv")

def scan_dataset(root_folder):
    records = []
    corrupt_files = []
    total_checked = 0

    categories = sorted(os.listdir(root_folder))
    print(f"Found {len(categories)} categories: {categories}\n")

    for category in categories:
        category_path = os.path.join(root_folder, category)
        if not os.path.isdir(category_path):
            continue

        image_files = os.listdir(category_path)
        print(f"Scanning '{category}' — {len(image_files)} files...")

        for filename in image_files:
            file_path = os.path.join(category_path, filename)
            total_checked += 1

            # Validate the image actually opens (this is the sanity-check part)
            try:
                with Image.open(file_path) as img:
                    img.verify()  # checks for corruption without fully loading
                records.append({
                    "image_path": file_path.replace("\\", "/"),
                    "ground_truth_label": category
                })
            except Exception as e:
                corrupt_files.append((file_path, str(e)))

    return records, corrupt_files, total_checked


def write_csv(records, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path", "ground_truth_label"])
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    print("Starting dataset scan...\n")
    records, corrupt_files, total_checked = scan_dataset(DATASET_ROOT)

    write_csv(records, OUTPUT_CSV)

    print("\n---- Summary ----")
    print(f"Total files checked: {total_checked}")
    print(f"Valid images written to CSV: {len(records)}")
    print(f"Corrupt/unreadable files: {len(corrupt_files)}")

    if corrupt_files:
        print("\nCorrupt file details:")
        for path, error in corrupt_files:
            print(f"  - {path}: {error}")

    print(f"\nLabels CSV saved to: {OUTPUT_CSV}")