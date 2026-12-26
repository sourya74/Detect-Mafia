"""Download the base detection model from Hugging Face once and save it to ./models.

After this, no internet connection is required.

    python download_model.py
"""
from pathlib import Path

from transformers import AutoImageProcessor, AutoModelForObjectDetection

MODEL_ID = "PekingU/rtdetr_v2_r18vd"  # RT-DETRv2 (ResNet-18), Apache-2.0, 80 COCO classes
OUT_DIR = Path(__file__).parent / "models" / "rtdetr_v2_r18vd"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {MODEL_ID} ...")
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForObjectDetection.from_pretrained(MODEL_ID)
    processor.save_pretrained(OUT_DIR)
    model.save_pretrained(OUT_DIR)
    print(f"Saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
