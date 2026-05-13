"""
Read folders of images (Dataset) and return list of image paths
Other utilities to load and preprocess images
"""
from pathlib import Path
import pandas as pd
import logging

IMAGE_SUFFIX = {".jpg", ".jpeg", ".png"}

def list_images(folder: Path):
    imgs = [x.name for x in folder.iterdir() if x.suffix.lower() in IMAGE_SUFFIX and x.is_file()]
    return imgs

def write_metadata(folder: Path):
    imgs = list_images(folder)
    df = pd.DataFrame({"image": imgs})
    out = folder / "metadata.csv"
    df.to_csv(out, index=False)
    logging.info("Wrote metadata.csv with %d images to %s", len(imgs), out)
    return df

def save_predictions_info(folder: Path, rows: list, model: str = None):
    """rows: list of dicts with keys image, num_predictions, prediction_classes, prediction_confidences, bounding_boxes"""
    out = folder / f"predictions_info_{model}.csv"
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    logging.info("Saved predictions_info.csv to %s", out)
    return df