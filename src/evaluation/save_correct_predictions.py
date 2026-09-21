"""
Copies correctly predicted images into a separate output folder,
organized by predicted label (full name), for review/demo purposes.
"""

import os
import csv
import shutil

INPUT_CSV = os.path.join("outputs", "predictions", "cloud_predictions.csv")
OUTPUT_FOLDER = os.path.join("outputs", "correct_predictions")

# Short code -> Full readable cloud type name
LABEL_NAMES = {
    "Ci": "Cirrus",
    "Cs": "Cirrostratus",
    "Cc": "Cirrocumulus",
    "Ac": "Altocumulus",
    "As": "Altostratus",
    "Cu": "Cumulus",
    "Cb": "Cumulonimbus",
    "Ns": "Nimbostratus",
    "Sc": "Stratocumulus",
    "St": "Stratus",
    "Ct": "Contrail",
}

def copy_correct_predictions():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    copied_count = 0
    with open(INPUT_CSV, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["correct"] == "True":
                code = row["predicted_label"]
                full_name = LABEL_NAMES.get(code, code)  # fallback to code if not found
                src_path = row["image_path"]

                # Create a subfolder per full cloud type name
                label_folder = os.path.join(OUTPUT_FOLDER, full_name)
                os.makedirs(label_folder, exist_ok=True)

                filename = os.path.basename(src_path)
                dest_path = os.path.join(label_folder, filename)

                try:
                    shutil.copy2(src_path, dest_path)
                    copied_count += 1
                except Exception as e:
                    print(f"Error copying {src_path}: {e}")

    print(f"\nDone. {copied_count} correctly predicted images copied to '{OUTPUT_FOLDER}'")

if __name__ == "__main__":
    copy_correct_predictions()