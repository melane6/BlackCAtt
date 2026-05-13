# src/analysis.py
import os
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import logging

from PIL import Image, ImageFilter

from causal_attack.metrics import bbox_to_mask, overlap_metrics_from_masks
from causal_attack.model import run_model, load_model, ModelType


class CausalAttack:
    def __init__(self, model=None, model_name="yolo"):
        self.model = model
        self.model_name = model_name
        # dynamic fields per-image:
        self.image_path = None
        self.bbox = None
        self.bbox_mask = None
        self.explanation_path = None
        self.exp_mask = None
        self.responsibility_path = None
        self.resp_mask = None
        self.inside_mask = None
        self.outside_mask = None
        self.confidence = None
        self.total_passing = None
        self.total_failing = None

    def load_from_rex_row(self, row: pd.Series):
        self.image_path = row['path'] if 'path' in row else row['image']
        self.bbox = row.get('bounding_box', None)
        self.confidence = row.get('confidence', 0.0)
        self.total_passing = row.get('total_passing', None)
        self.total_failing = row.get('total_failing', None)
        self.explanation_path = row.get('sufficiency_mask', row.get('explanation', None))
        self.responsibility_path = row.get('responsibility', None) or row.get('responsibility_path', None)
        self.resp_mask = np.load(self.responsibility_path) if self.responsibility_path else None
        # parse bbox to numbers
        print(f"Loading image {self.image_path} with bbox {self.bbox} with type {type(self.bbox)}, explanation {self.explanation_path}, responsibility {self.responsibility_path}")
        # load explanation mask
        self.exp_mask = np.load(self.explanation_path) if self.explanation_path else None
        if self.exp_mask is not None and self.exp_mask.ndim == 3:
            if self.exp_mask.shape[0] == 3:
                self.exp_mask = self.exp_mask[0,:,:]
            elif self.exp_mask.shape[2] == 3:
                self.exp_mask = self.exp_mask[:,:,0]
            else:
                logging.warning(f"Explanation mask has shape {self.exp_mask.shape}, expected (3,h,w) or (h,w,3)")
        elif self.exp_mask is not None and self.exp_mask.ndim == 2:
            pass
        else:
            raise ValueError(f"Explanation mask has shape {self.exp_mask.shape}, expected (3,h,w) or (h,w,3) or (h,w)")
        h,w = self.exp_mask.shape
        self.bbox_mask = bbox_to_mask(self.bbox, h, w)
        self.inside_mask = self.exp_mask & self.bbox_mask
        self.outside_mask = self.exp_mask & (1 - self.bbox_mask)
        print(f"Loaded image {self.image_path} with bbox {self.bbox}, explanation {self.explanation_path}, responsibility {self.responsibility_path}")


    def create_mask_to_attack(self, attack_on='outside', use_responsibility=False):
        if self.inside_mask is None or self.outside_mask is None:
            raise ValueError("Load data first")
        if attack_on == 'outside':
            mask = self.outside_mask.copy()
        elif attack_on == 'inside':
            mask = self.inside_mask.copy()
        elif attack_on == 'both':
            mask = np.ones_like(self.outside_mask)
        else:
            raise ValueError("Unknown area")
        if use_responsibility and self.responsibility_path:
            resp = np.load(self.responsibility_path)
            resp_mask = np.where(mask == 1, resp, 0)
            mask = mask + resp_mask # mask is weighted by responsibility
        return mask

    def attack(self, image_path: str, mask: np.ndarray, inside: bool, method: str = 'blur', **kwargs):
        """
               Apply attack on pixels outside the bounding box
               method: 'blur', 'blackout', 'noise'
               kwargs: parameters for the attack method
               """
        img = Image.open(image_path).convert("RGB")
        img_np = np.asarray(img).astype(np.float32)
        # ensure mask shape matches image shape and has 3 channels
        if len(img_np.shape) == 3:
            h, w, c = img_np.shape
        elif len(img_np.shape) == 2:
            h, w = img_np.shape
            img_np = np.repeat(img_np[:, :, np.newaxis], 3, axis=2)
        else:
            raise ValueError(f"weird shape {img_np.shape}")
        print(mask.shape)
        if mask.shape == (h, w):
            mask = np.repeat(mask[:, :, np.newaxis], 3, axis=2)
        elif mask.shape == (h, w, 1):
            mask = np.repeat(mask, 3, axis=2)
        elif mask.shape == (3, h, w):
            mask = mask.transpose(1, 2, 0)
            logging.info(f"Transposed mask shape {mask.shape}")
        else:
            raise ValueError("Mask shape {} does not match image shape {}".format(mask.shape, img_np.shape))
        attacked_img = img_np.copy()
        if 'blur' in method:
            ksize = kwargs.get('ksize', (15, 15))
            blurred_img = img.filter(ImageFilter.GaussianBlur(radius=15))
            blurred_img = np.asarray(blurred_img).astype(np.float32)
            # mask has value 0 and 1 or weighted values for area to attack (1> means attack, 0 means keep original)
            attacked_img = np.where(mask >= 1, blurred_img, attacked_img)
            attacked_img = np.clip(attacked_img, 0, 255).astype(np.uint8)
        if 'blackout' in method:
            attacked_img = np.where(mask == 0, attacked_img, 0)
        if 'noise' in method:
            noise_level = kwargs.get('noise_level', 60)
            noise = np.random.normal(0, noise_level, (h, w, 3)).astype(np.float32)
            attacked_img = np.where(mask == 0, attacked_img, img_np + (noise * mask))
            attacked_img = np.clip(attacked_img, 0, 255).astype(np.uint8)
        if 'shift' in method:
            shift_x = kwargs.get('shift_x', 10)
            shift_y = kwargs.get('shift_y', 10)
            M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
            src_uint8 = np.clip(attacked_img, 0, 255).astype(np.uint8)
            src_bgr = cv2.cvtColor(src_uint8, cv2.COLOR_RGB2BGR)
            shifted_bgr = cv2.warpAffine(src_bgr, M, (w, h))
            shifted_rgb = cv2.cvtColor(shifted_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
            attacked_img = attacked_img * (1.0 - mask) + shifted_rgb * mask
            attacked_img = np.clip(attacked_img, 0, 255).astype(np.uint8)
        if 'pixel_value' in method:
            value = kwargs.get('value', 43)
            # weight it by mask
            attacked_img = np.where(mask == 0, attacked_img, attacked_img + value * mask)
            attacked_img = np.clip(attacked_img, 0, 255).astype(np.uint8)
        if method == "none":
            # apply mask
            attacked_img = np.where(mask == 0, attacked_img, 0)

        # add channel dimension back
        # make directory for img in attack folder if not exists
        attacked_img = np.clip(attacked_img, 0, 255).astype(np.uint8)
        print(np.min(attacked_img), np.max(attacked_img), np.mean(attacked_img), np.median(attacked_img))
        p = Path(image_path)
        output_dir = kwargs.get('output_dir', Path("attack"))
        output_dir.mkdir(parents=True, exist_ok=True)
        part = "inside" if inside else "outside"
        fname = f"{p.stem}_{h}_attacked_{part}_{method}{p.suffix}"
        attacked_image_path = output_dir / fname
        # use pil to save image
        Image.fromarray(attacked_img).save(str(attacked_image_path))
        #cv2.imwrite(str(attacked_image_path), attacked_img)
        print(f"Saved attacked image to {str(attacked_image_path)}")
        # run model on attacked image
        predictions = run_model(self.model, self.model_name, str(attacked_image_path))
        # draw bbox on attacked image
        if predictions is not None and "NONE" not in predictions.classifications:
            for pred in predictions:
                x1, y1, x2, y2 = map(float, pred.bounding_box)
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                attacked_img = cv2.rectangle(attacked_img, (x1, y1), (x2, y2), (255, 0, 200), 1)
                # # label
                # label = f"{pred.classification} {pred.confidence:.2f}"
                # attacked_img = cv2.putText(attacked_img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
                # save image with bbox with pil
                Image.fromarray(attacked_img).save(str(attacked_image_path))
        print(f"Predictions on attacked image: {predictions}")
        return attacked_image_path, attacked_img, predictions


    def run_attacks(self, output_dir: Path = Path("attack")):
        print(f"Output dir: {output_dir}")
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        attack_results = {}
        for j in ['inside', 'outside']:
            for i in ['none', 'blur', 'noise', 'shift', 'pixel_value', 'noise_blur_pixel_value']:
                use_resp = True if i != 'none' else False
                mask = self.create_mask_to_attack(attack_on=j, use_responsibility=use_resp)
                inside = True if j == 'inside' else False
                print(f"Running attack {i} on {j} area, use_resp={use_resp}")
                attacked_image_path, attacked_img, predictions = self.attack(self.image_path, mask, inside=inside, method=i, ksize=(15, 15),
                                                                         noise_level=50, shift_x=10, shift_y=10,
                                                                         value=10, output_dir=output_dir)
                print(f"Predictions on attacked image with inside area only ({i}): {predictions}")
                if predictions is None:
                    attack_results[f'{j}_{i}'] = "None"
                else:
                    format_conf = [f"{conf:.3f}" for conf in predictions.confidences]
                    attack_results[f'{j}_{i}'] = predictions.classifications + format_conf

        return attack_results

def analyse_rex_dump(dump_csv: str, output_csv: str, model=None, model_name: str = "yolo", num_images: int = None, visualise: str = None, dataset_path = None, **kwargs):
    df = pd.read_csv(dump_csv)
    # remove nan rows
    df = df.dropna(subset=['path'])
    if dataset_path is not None:
        for idx, row in df.iterrows():
            try:
                basename = os.path.basename(row['path'])
                row['path'] = os.path.join(dataset_path, basename)
                df.at[idx, 'path'] = row['path']
                logging.info(f"Updated path {row['path']} for image {basename}")
            except Exception:
                raise ValueError(f"Failed to update path for image {row['path']}, {row}")
    if num_images is not None:
        df = df.head(num_images)
    results = []
    ca = CausalAttack(model, model_name)
    for idx, row in df.iterrows():
        if row['target'] == 'NONE':
            print(f"Skipping image {row['path']} with target NONE")
            continue
        try:
            ca.load_from_rex_row(row)
        except Exception:
            logging.exception("Failed loading row %s", row.get('image', row.get('path')))
            continue
        metrics = overlap_metrics_from_masks(ca.exp_mask, ca.bbox_mask)
        out_dir = Path(kwargs.get("output_dir", "attack"))
        if dataset_path is not None:
            # create subdir for dataset
            dataset_name = Path(dataset_path).stem
            out_dir = out_dir / dataset_name
        out_dir = out_dir / Path(ca.image_path).stem
        print(f"Running attacks for image {ca.image_path}, output dir {out_dir}")
        attack_results = ca.run_attacks(out_dir)
        results.append({
            "image": ca.image_path,
            "bbox": ca.bbox,
            "conf": row.get('confidence', 0.0),
            "target": row.get('target', 'UNKNOWN'),
            'total_passing': ca.total_passing,
            'total_failing': ca.total_failing,
            'explanation_path': ca.explanation_path,
            'responsibility_path': ca.responsibility_path,
        } | metrics | attack_results)
    out = pd.DataFrame(results)
    out.to_csv(output_csv, index=False)
    return out


def extraction_analysis(extraction_csv_files: dict, result_analysis: str, output_analysis_file: str, **kwargs):
    """
    Analyze the explanation extraction process.
    The Different Extraction Methods - ExtractionType - can be compared here.
    Each method will have a csv file which should have the values for Metrics for each image.
    The analysis will compare the different methods based on these metrics.
    1. Load the CSV files for each extraction method.
    2. For each image, compare the metrics across different methods.
    3. Generate summary statistics and visualizations to compare the methods -  mean, median, variance of metrics.
    4. Save the analysis results to a new CSV file or generate plots for visualization.
    """
    all_dfs = {}
    for method, csv_file in extraction_csv_files.items():
        df = pd.read_csv(csv_file)
        all_dfs[method] = df

    # Merge dataframes on image column
    merged_df = None
    for method, df in all_dfs.items():
        df = df.add_prefix(f"{method}_")
        df = df.rename(columns={f"{method}_image": "image"})
        if merged_df is None:
            merged_df = df
        else:
            merged_df = pd.merge(merged_df, df, on="image", how="outer")

    # Compute summary statistics
    summary_stats = {}
    # for each image and best method by dist, lowest distance, frac_exp_inside, frac_bbox_covered_by_exp

    dataset_stats = {}
    # for all images, mean, median, variance of distances(l2, lpips) for each method,
    return merged_df, summary_stats, dataset_stats