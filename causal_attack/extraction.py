import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List, Iterable

import numpy as np
import pandas as pd
from PIL import Image
from rex_xai.responsibility.prediction import Predictions, Prediction

from causal_attack.metrics import l1_norm, l2_norm, compute_lpips, bbox_to_mask
from causal_attack.model import load_model
from causal_attack.model import run_model
from causal_attack.rex_runner import run_rex_with_attack, drise_runner, extract_explanation


@dataclass
class Metrics:
    # Boolean flags
    no_pred: bool = False
    pred_changed: bool = False
    added_new_pred: bool = False

    # Image paths
    no_pred_best_img_path: Optional[str] = None
    pred_changed_best_img_path: Optional[str] = None
    added_new_pred_best_img_path: Optional[str] = None

    # Mask paths
    no_pred_best_mask_path: Optional[str] = None
    pred_changed_best_mask_path: Optional[str] = None
    added_new_pred_best_mask_path: Optional[str] = None

    # Metric values
    no_pred_l1: Optional[float] = None
    no_pred_l2: Optional[float] = None
    no_pred_lpips: Optional[float] = None

    pred_changed_l1: Optional[float] = None
    pred_changed_l2: Optional[float] = None
    pred_changed_lpips: Optional[float] = None

    added_new_pred_l1: Optional[float] = None
    added_new_pred_l2: Optional[float] = None
    added_new_pred_lpips: Optional[float] = None

    time_taken: float = 0.0
    number_of_inferences: int = 0

    # Optional utility method
    def to_dict(self) -> dict:
        """Convert the dataclass instance to a dictionary."""
        return self.__dict__

    def reset(self):
        """Reset all fields to default values."""
        for field_name, field_def in self.__dataclass_fields__.items():
            setattr(self, field_name, field_def.default)


def _standardise_sigmas(img_shape, base_alphas: Iterable[float] = None, n_trials: int = 5):
    """
    Return a list of sigma values (std dev on pixel range 0..255) to use across all methods.
    - base_alphas: list of fractional amplitudes (0..1) to convert to sigma via alpha*255.
    - n_trials: number of random seeds per alpha (we return alpha repeated n_trials times).
    Ensures all methods use the same set of sigma values for a fair comparison.
    """
    if base_alphas is None:
        base_alphas = [0.02, 0.05, 0.1]  # conservative -> moderate perturbation strengths
    sigmas = []
    for alpha in base_alphas:
        sigma = float(alpha) * 255.0
        for t in range(n_trials):
            sigmas.append((sigma, t))  # return (sigma, trial_seed) pairs
    return sigmas


def _existing_best_path(output_dir: str, method: str, name: str):
    """
    Check for an already saved best image for the given method and image name.
    Convention: <output_dir>/<method>/<name>/<name>_best.png
    """
    p = Path(output_dir) / method / name / f"{name}_best.png"
    return p if p.exists() else None


# helper comparator: return True if (lpips_new, l2_new) is better than (lpips_cur, l2_cur)
def _is_better(lpips_new: Optional[float], l2_new: float, lpips_cur: Optional[float], l2_cur: float,
               tol: float = 1e-6) -> bool:
    # If both have LPIPS, choose smaller LPIPS (tie-breaker: smaller L2)
    if lpips_new is not None and lpips_cur is not None:
        if abs(lpips_new - lpips_cur) > tol:
            return lpips_new < lpips_cur
        return l2_new < l2_cur
    # If only new has LPIPS -> prefer it
    if lpips_new is not None and lpips_cur is None:
        return True
    # If only current has LPIPS -> keep current
    if lpips_new is None and lpips_cur is not None:
        return False
    # Neither has LPIPS -> compare L2
    return l2_new < l2_cur

def _save_mask(mask, path):
    if type(mask) is np.ndarray:
        np.save(path, mask)

def _save_image(img, path):
    if img:
        if type(img) is np.ndarray:
            img = Image.fromarray(img)
        elif type(img) is Image.Image:
            img = img.convert("RGB")
        else:
            raise TypeError("img must be a PIL image or a numpy array, got", type(img))
        img.save(path)

def _check_model_outcome(preds, target, metrics: Metrics, lpips, l2, l1, path, mask=None, img=None):
    """
    Check if the model predictions indicate success.
    If so, check if the new image is better than the best so far.
    Returns ("none"|"changed_pred"|"added_new_pred"|"same_pred", is_better, updated metrics)
    """
    if "NONE" in preds.classifications or preds.classifications == []:
        metrics.no_pred = True
        # check if better
        is_better = _is_better(lpips, l2, metrics.no_pred_lpips, metrics.no_pred_l2)
        if is_better:
            logging.info("New best image found that removes bounding box with lpips=%s l2=%s", lpips, l2)
            path = f"{path}_none.png"
            _save_image(img, path)
            metrics.no_pred_l1 = l1
            metrics.no_pred_l2 = l2
            metrics.no_pred_lpips = lpips
            metrics.no_pred_best_img_path = path
            if mask is not None:
                _save_mask(mask, f"{path}_none_mask.npy")
                metrics.no_pred_best_mask_path = f"{path}_mask.npy"
        return "none", is_better, metrics
    elif target not in preds.classifications:
        metrics.pred_changed = True
        is_better = _is_better(lpips, l2, metrics.pred_changed_lpips, metrics.pred_changed_l2)
        if is_better:
            logging.info("New best image found that changes prediction with lpips=%s l2=%s", lpips, l2)
            path = f"{path}_changed_pred.png"
            _save_image(img, path)
            metrics.pred_changed_l1 = l1
            metrics.pred_changed_l2 = l2
            metrics.pred_changed_lpips = lpips
            metrics.pred_changed_best_img_path = path
            if mask is not None:
                _save_mask(mask, f"{path}__changed_pred_mask.npy")
                metrics.pred_changed_best_mask_path = f"{path}_mask.npy"
        return "changed_pred", is_better, metrics
    elif len(preds.classifications) > 1:
        metrics.added_new_pred = True
        is_better = _is_better(lpips, l2, metrics.added_new_pred_lpips, metrics.added_new_pred_l2)
        if is_better:
            logging.info("New best image found that adds new prediction with lpips=%s l2=%s", lpips, l2)
            path = f"{path}_added_new_pred.png"
            _save_image(img, path)
            metrics.added_new_pred_l1 = l1
            metrics.added_new_pred_l2 = l2
            metrics.added_new_pred_lpips = lpips
            metrics.added_new_pred_best_img_path = path
            if mask is not None:
                _save_mask(mask, f"{path}_added_new_pred_mask.npy")
                metrics.added_new_pred_best_mask_path = f"{path}_mask.npy"
        return "added_new_pred", is_better, metrics
    else:
        return "same_pred", False, metrics


def _apply_noise(img_array: np.ndarray, sigma: float, mask: Optional[np.ndarray] = None, seed: Optional[int] = None):
    """
    Apply Gaussian noise with standard deviation sigma to img_array and return the noisy image array and PIL Image.
    """
    if seed is not None:
        np.random.seed(seed)
    noise = np.random.normal(0.0, sigma, img_array.shape).astype(np.float32)
    if mask is None:
        noisy_img_array = np.clip(img_array + noise, 0, 255)
    else:
        noisy_img_array = np.clip(img_array + (noise * mask[:, :, None]), 0, 255)
    noisy_img_array = np.round(noisy_img_array).astype(np.uint8)
    noisy_img = Image.fromarray(noisy_img_array)
    return noisy_img_array, noisy_img


# enum for extraction type - mixture of gaussian, greedy, just add noise(baseline)
class ExtractionType:
    GREEDY = "greedy"  # change chunks of pixels according to resp_map
    MIXTURE_GAUSSIAN = "mixture_of_gaussian"
    NOISE = "noise"  # at random
    NOISE_TARGETED = "noise_targeted"  # slightly better and uses the bounding box for example
    SALIENCY = "saliency"  # don't use resp map but a saliency map from other tools like shap and d-rise
    SQUARE = "square" # using the art one
    ROBUSTDPATCH = "robustdpatch"
    PARALLELFLIP = "parallel_rect_flip"
    SPARSE_RS = "sparse_rs"
    JSMA = "jacobian_saliency"
    SPARSEFOOL = "sparsefool"


def load_rex_result(image_path: str, results_csv_path: pd.DataFrame) -> Optional[dict]:
    """
    Load the ReX result for a given image from the results CSV.
    Results CSV is expected to have columns:
        'image', 'target', 'bbox', 'conf', 'explanation_path',
       'responsibility_path', 'intersection_area', 'outside_area',
       'explanation_area', 'bbox_area', 'union_area', 'iou', 'inside_none',
       'inside_blur', 'inside_noise', 'inside_shift', 'inside_pixel_value',
       'inside_noise_blur_pixel_value', 'outside_none', 'outside_blur',
       'outside_noise', 'outside_shift', 'outside_pixel_value',
       'outside_noise_blur_pixel_value'
    Returns a dictionary with keys:
    - the row from the CSV as a dict
    - which resp_maps need to be generated
    - new resp_map paths
    """
    image_name = os.path.basename(image_path)
    # find the row for the image
    if image_name in results_csv_path['image'].values:
        row = results_csv_path[results_csv_path['image'] == image_name]
    elif image_path in results_csv_path['image'].values:
        row = results_csv_path[results_csv_path['image'] == image_path]
    else:
        # pattern match - sometimes image names are different
        row = results_csv_path[results_csv_path['image'].str.contains(image_name.split("/")[-1].split(".")[0])]

    if row.empty:
        logging.warning("No ReX result found for image %s", image_name)
        return None
    if len(row) > 1:
        logging.warning("Multiple ReX results found for image %s, taking the first one", image_name)
        row = row.iloc[0]
    else:
        row = row.iloc[0]

    result = row.to_dict()

    # Determine which resp_maps need to be generated
    resp_maps_to_generate = []
    # manipulations to check
    attacks = ['none', 'blur', 'noise', 'shift', 'pixel_value', 'noise_blur_pixel_value']
    for attack in attacks:
        inside_key = f'inside_{attack}'
        outside_key = f'outside_{attack}'
        if row[inside_key] != "['NONE', '0.000']":
            resp_maps_to_generate.append(f'inside_{attack}')
        if row[outside_key] != "['NONE', '0.000']":
            resp_maps_to_generate.append(f'outside_{attack}')

    if not resp_maps_to_generate:
        logging.info("No resp_maps need to be generated for image %s", image_name)
        return result

    # did any of the outside manipulations work?
    outside_worked = len(["outside" in map for map in resp_maps_to_generate]) > 0
    inside_worked = len(["inside" in map for map in resp_maps_to_generate]) > 0
    result['outside_worked'] = outside_worked
    result['inside_worked'] = inside_worked
    result['resp_maps_to_generate'] = resp_maps_to_generate

    return result


def generate_resp_map(image_path: str, result: dict, output_dir: str = "./resp_maps", rex_script: str = "yolo", model: str = "yolo") -> \
        Optional[List[str]]:
    """
    Generate the resp_map image for the given image and result dict.
    The result dict is expected to have keys as returned by load_rex_result.
    """
    if result['resp_maps_to_generate'] is None:
        logging.info("No resp_maps to generate for image %s", image_path)
        return
    resp_maps = []
    # check if the map is already generated
    if os.path.exists(f"{output_dir}/dumps/NONE_target_yolo_dump.csv"):
        resp_map_path = pd.read_csv(f"{output_dir}/dumps/NONE_target_yolo_dump.csv")
        row = resp_map_path[resp_map_path['path'] == image_path]
        if row.empty:
            logging.info("No existing resp_map found for image %s, generating new one", image_path)
            resp_map = run_rex_with_attack(image_path, output_dir, rex_script, model=model)
            resp_maps.append(resp_map)
            resp_maps.append(result['responsibility_path'])
            return resp_maps
        else:
            row = row.iloc[0]
            logging.info("Resp map already exists at %s", row['responsibility'])
            resp_maps.append(row['responsibility'])
            resp_maps.append(result['responsibility_path'])
    else:
        logging.info("No existing resp_map dump found, generating new one for image %s", image_path)
        resp_map = run_rex_with_attack(image_path, output_dir, rex_script, model=model)
        resp_maps.append(resp_map)
        resp_maps.append(result['responsibility_path'])
    return resp_maps

def load_drise_saliency(results: dict, output_dir: str, rex_script: str, model, model_name: str):
    img_path = results['image']
    img_name = os.path.basename(img_path)
    name = img_name.split(".")[0]
    out_dir = Path(output_dir) / "DRISE"
    out_dir.mkdir(parents=True, exist_ok=True)
    saliency_path = out_dir / f"{name}_saliency.npy"
    if saliency_path.exists():
        logging.info("Loading saliency map from %s", saliency_path)
        saliency = np.load(saliency_path)
        if model_name == "fasterrcnn":
            saliency.transpose((1, 2, 0))
        if saliency is not None and saliency.ndim == 3 and saliency.shape[2] == 3:
            saliency = saliency[:, :, 0]
    else:
        logging.warning("No saliency map found for image %s", img_name)
        saliency = None

    print(saliency.shape)
    sufficiency_mask, sufficiency_confidence = extract_explanation(
        img_path,
        str(out_dir),
        saliency,
        Predictions([Prediction(results['target'], results['conf'])]),
        rex_script,
        model,
        model_name,
    )
    results["explanation_path"] = out_dir / f"{name}_rex_explanation.npy"
    results["responsibility_path"] = out_dir / f"{name}_saliency.npy"
    return sufficiency_mask, sufficiency_confidence, saliency, results



def noise_extraction(image_path: str, row: dict, output_dir: str, noise_levels=None, n_trials: int = 3, metric="l2",
                     targeted: bool = False, base_alphas: Iterable[float] = None, trials_per_alpha: int = 3, model: str = "yolo"):
    """
    Baseline extraction method that adds random noise to the image at standardised sigma values.
    Uses the same set of sigma values (via _standardise_sigmas) for fairness across methods.
    Saves/looks for best image at: <output_dir>/noise/<name>/<name>_best.png and skips if already present.
    """
    img_name = os.path.basename(image_path)
    name = img_name.split(".")[0]
    metrics = Metrics()

    if targeted:
        out_dir = Path(output_dir) / "noise_targeted" / name
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = Path(output_dir) / "noise" / name
        out_dir.mkdir(parents=True, exist_ok=True)

    start_time = time.time()
    model_name = model
    model = load_model(model_name)
    original_img = Image.open(image_path).convert("RGB")
    img_array = np.array(original_img).astype(np.float32)
    bbox_mask = bbox_to_mask(row['bbox'], img_array.shape[0], img_array.shape[1])

    inferences = 0

    if noise_levels is None:
        noise_levels = [0.05, 0.25]
    elif noise_levels == "linear":
        noise_levels = np.linspace(0.05, 0.25, 30)
    elif noise_levels == "log":
        noise_levels = np.logspace(-2, -0.6, 30)  # from 0.01 to ~0.25
    else:
        noise_levels = noise_levels  # use as is
    # noise level sort low to high
    noise_levels = sorted(noise_levels)
    sigmas = _standardise_sigmas(img_array.shape, noise_levels, n_trials=trials_per_alpha)

    for (sigma, seed) in sigmas:
        np.random.seed(seed)
        logging.info("Noise trial sigma=%s seed=%s for %s", sigma, seed, img_name)
        edge_mask = None
        if targeted:
            banded_mask = np.zeros_like(bbox_mask)
            band_width = np.random.randint(2, 40)
            y_indices, x_indices = np.where(bbox_mask == 1)
            for y, x in zip(y_indices, x_indices):
                y1 = max(0, y - band_width)
                y2 = min(banded_mask.shape[0], y + band_width + 1)
                x1 = max(0, x - band_width)
                x2 = min(banded_mask.shape[1], x + band_width + 1)
                banded_mask[y1:y2, x1:x2] = 1
            edge_mask = banded_mask - bbox_mask
            noise = np.random.normal(0.0, sigma, img_array.shape).astype(np.float32)
            noisy_img_array = np.clip(img_array + noise * edge_mask[:, :, None], 0, 255)
        else:
            noise = np.random.normal(0.0, sigma, img_array.shape).astype(np.float32)
            noisy_img_array = np.clip(img_array + noise, 0, 255)

        noisy_img_array = np.round(noisy_img_array).astype(np.uint8)
        noisy_img = Image.fromarray(noisy_img_array)
        noisy_img_path = out_dir / f"{name}_noise_sigma_{int(sigma)}_s{seed}"

        preds = run_model(model, model_name, noisy_img)
        inferences += 1
        l2_new = l2_norm(img_array, noisy_img_array)
        lpips_val = compute_lpips(original_img, noisy_img)
        l1_new = l1_norm(img_array, noisy_img_array)
        logging.info("Noise image sigma=%s seed=%s l1=%s l2=%s lpips=%s preds=%s", sigma, seed, l1_new, l2_new,
                     lpips_val, preds.classifications)
        # check if better
        outcome, is_better, metrics = _check_model_outcome(preds, row['target'], metrics, lpips_val, l2_new, l1_new,
                                                           str(noisy_img_path), img=noisy_img, mask=edge_mask)

    end_time = time.time()
    metrics.time_taken = end_time - start_time
    metrics.number_of_inferences = inferences
    if metrics.no_pred or metrics.pred_changed or metrics.added_new_pred:
        logging.info("Refinement successful for image %s", name)
        if metrics.no_pred and metrics.no_pred_best_img_path:
            best_path = Path(out_dir) / f"{name}_best_no_pred.png"
            Image.fromarray(np.array(Image.open(metrics.no_pred_best_img_path).convert("RGB"))).save(best_path)
        if metrics.pred_changed and metrics.pred_changed_best_img_path:
            best_path = Path(out_dir) / f"{name}_best_pred_changed.png"
            Image.fromarray(np.array(Image.open(metrics.pred_changed_best_img_path).convert("RGB"))).save(
                best_path)
        if metrics.added_new_pred and metrics.added_new_pred_best_img_path:
            best_path = Path(out_dir) / f"{name}_best_added_new_pred.png"
            Image.fromarray(np.array(Image.open(metrics.added_new_pred_best_img_path).convert("RGB"))).save(
                best_path)
        return metrics.to_dict()
    else:
        logging.info("No refined image found that removes the bounding box or changes prediction for image %s", name)
        return metrics.to_dict()


def refine_mask(image_path: str, resp_map: List[str], row: dict, chunks: int|str = 100, base_alphas: Iterable[float] = None,
                trials_per_alpha: int = 2, **kwargs):
    """
    Refine the mask using the same sigma candidates as other methods. For each chunk size (k)
    we try the same set of sigmas (with different seeds) for fairness.
    Skips if greedy best already exists at <output_dir>/greedy/<name>/<name>_best.png.
    """
    start_time = time.time()
    img_name = os.path.basename(image_path)
    name = img_name.split(".")[0]
    model_name = kwargs.get("model_name", "yolo")
    model = load_model(model_name)
    output_dir = kwargs.get("output_dir", "./greedy_attack")
    out_dir = Path(output_dir) / "greedy" / name
    out_dir.mkdir(parents=True, exist_ok=True)

    image_metrics = Metrics()

    original_img = Image.open(image_path).convert("RGB")
    img_array = np.array(original_img).astype(np.float32)
    resp_maps = [np.load(rm) for rm in resp_map if rm is not None]
    if len(resp_maps) >= 2:
        logging.info("Combining Responsibility maps for image %s", name)
        resp_maps[0] = resp_maps[0] + resp_maps[1]

    # normalise resp map 0 - 1
    resp_maps[0] = resp_maps[0] / np.max(resp_maps[0])
    exp_mask = np.load(row['explanation_path']).astype(bool)
    if exp_mask.ndim == 3 and exp_mask.shape[2] == 3:
        exp_mask = exp_mask[:, :, 0]
    elif exp_mask.ndim == 3 and exp_mask.shape[0] == 3:
        exp_mask = exp_mask[0, :, :]
    bbox_mask = bbox_to_mask(row['bbox'], img_array.shape[0], img_array.shape[1])
    outside_mask = exp_mask & (1 - bbox_mask)
    inside_mask = exp_mask & bbox_mask

    if not outside_mask.any():
        logging.info("No outside area in explanation mask for image %s,so using inside", name)
        outside_mask = exp_mask & bbox_mask

    # HYPERPARAMETER:
    total_budget = 1000
    k_steps = 35
    no_improve = 0
    early_patience = 100 # patience for early stopping if no improvement is found

    h, w = resp_maps[0].shape

    inferences = 0
    # standardised sigma choices
    noise_levels = np.linspace(0.05, 0.25, 5)
    sigmas = _standardise_sigmas(img_array.shape, noise_levels, n_trials=trials_per_alpha)
    checkpoints = {
        "outside": (False, "same_pred", outside_mask, None),
        "inside": (False, "same_pred", inside_mask, None),
        "exp": (False, "same_pred", exp_mask, None),
    }
    for (sigma, seed) in sigmas:
        for mask_type, (_, _, mask, _) in checkpoints.items():
            np.random.seed(seed)
            comb_rm = np.where(mask, resp_maps[0], 0)
            binary_mask = mask.reshape(h, w).copy()
            mask = np.where(comb_rm < 0, False, binary_mask)
            noisy_img_array, noisy_img = _apply_noise(img_array, sigma, mask=mask, seed=seed)
            noisy_img_path = out_dir / f"{name}_check_sigma_{int(sigma)}_s{seed}_{mask_type}"
            preds = run_model(model, model_name, noisy_img)
            inferences += 1
            outcome, is_better, image_metrics = _check_model_outcome(preds, row['target'], image_metrics,
                                                                     compute_lpips(original_img, noisy_img),
                                                                     l2_norm(img_array, noisy_img_array),
                                                                     l1_norm(img_array, noisy_img_array),
                                                                     str(noisy_img_path), mask, noisy_img)

            if is_better:
                checkpoints[mask_type] = (True, outcome, mask, sigma)
                noisy_img.save(f"{noisy_img_path}_{mask_type}_{outcome}.png")
                logging.info(f"Check noisy image saved to {noisy_img_path}")

    logging.info(f"Mask work check results - outside: {checkpoints['outside'][0]}, inside: {checkpoints['inside'][0]}, exp: {checkpoints['exp'][0]} for image {name}")
    # if none worked, add new mask with all
    if not (checkpoints['outside'][0] or checkpoints['inside'][0] or checkpoints['exp'][0]):
        checkpoints["all"] = (True, "all", np.ones_like(exp_mask), sigmas[0][0] + 40.0)
    # actual refinement:
    for (worked, outcome, mask, best_sigma) in checkpoints.values():
        if not worked:
            best_sigma = sigmas[0][0] + 40.0
        comb_rm = np.where(mask, resp_maps[0], 0)

        # ranking with resp map
        flat = comb_rm.ravel()
        order = np.argsort(flat)[::-1]
        ks = [int(flat.size * p) for p in np.linspace(0.01, 1, k_steps + 1)]

        # start with the best sigma - generate a set of sigmas to test from the best sigma descending
        min_sigma = max(0.01, best_sigma * 0.05)
        n = 20
        sigmas_geom = np.geomspace(best_sigma, min_sigma, n)  # geometric spacing
        sigmas_lin = np.linspace(best_sigma, min_sigma, n)
        sigmas_to_test = np.unique(np.concatenate([sigmas_geom, sigmas_lin]))
        sigmas_to_test = np.sort(sigmas_to_test)
        for k in ks:
            if inferences >= total_budget:
                logging.info("Reached budget for image %s", name)
                break
            if no_improve >= early_patience:
                logging.info("Reached patience for image %s", name)
                no_improve = 0
                break
            mask_flat = np.zeros_like(flat, dtype=bool)
            mask_flat[order[:k]] = True
            mask = mask_flat.reshape(h, w)
            mask = np.where(comb_rm < 0, False, mask)
            for sigma in sigmas_to_test:
                noisy_img_array, noisy_img = _apply_noise(img_array, sigma, mask=mask, seed=42)
                noisy_img_path = out_dir / f"{name}_refine_k_{k}_sigma_{int(sigma)}"
                preds = run_model(model, model_name, noisy_img)
                inferences += 1
                outcome_new, is_better, image_metrics = _check_model_outcome(preds, row['target'], image_metrics,
                                                                             compute_lpips(original_img, noisy_img),
                                                                             l2_norm(img_array, noisy_img_array),
                                                                             l1_norm(img_array, noisy_img),
                                                                             str(noisy_img_path), mask, noisy_img)
                if is_better:
                    no_improve = 0
                    logging.info(f"Refinement: New best found for image {name} at k={k} sigma={sigma} outcome={outcome_new}")
                else:
                    no_improve += 1

    end_time = time.time()
    image_metrics.time_taken = end_time - start_time
    image_metrics.number_of_inferences = inferences
    if image_metrics.no_pred or image_metrics.pred_changed or image_metrics.added_new_pred:
        logging.info("Refinement successful for image %s", name)
        # save best image(s)
        if image_metrics.no_pred and image_metrics.no_pred_best_img_path:
            best_path = Path(out_dir) / f"{name}_best_no_pred.png"
            Image.fromarray(np.array(Image.open(image_metrics.no_pred_best_img_path).convert("RGB"))).save(best_path)
        if image_metrics.pred_changed and image_metrics.pred_changed_best_img_path:
            best_path = Path(out_dir) / f"{name}_best_pred_changed.png"
            Image.fromarray(np.array(Image.open(image_metrics.pred_changed_best_img_path).convert("RGB"))).save(best_path)
        if image_metrics.added_new_pred and image_metrics.added_new_pred_best_img_path:
            best_path = Path(out_dir) / f"{name}_best_added_new_pred.png"
            Image.fromarray(np.array(Image.open(image_metrics.added_new_pred_best_img_path).convert("RGB"))).save(best_path)
        return image_metrics.to_dict()
    else:
        logging.info("No refined image found that removes the bounding box or changes prediction for image %s", name)
        return image_metrics.to_dict()


def topk_peaks(resp, k=3, min_dist=30):
    """Return coordinates of top-k peaks with basic suppression to enforce distance.
       resp: 2D numpy array.
    """
    flat = resp.flatten()
    idxs = np.argsort(flat)[::-1]  # descending
    coords = []
    H, W = resp.shape
    for idx in idxs:
        if len(coords) >= k:
            break
        y, x = divmod(int(idx), W)
        # enforce min dist
        ok = True
        for (yy, xx) in coords:
            if (yy - y) ** 2 + (xx - x) ** 2 < min_dist ** 2:
                ok = False
                break
        if ok and resp[y, x] > 0:
            coords.append((y, x))
    return coords


def gaussian_blob(h, w, cy, cx, sigma_y, sigma_x=None):
    if sigma_x is None: sigma_x = sigma_y
    ys = np.arange(h).reshape(-1, 1)
    xs = np.arange(w).reshape(1, -1)
    g = np.exp(-((ys - cy) ** 2) / (2 * sigma_y ** 2) - ((xs - cx) ** 2) / (2 * sigma_x ** 2))
    return g / (g.max() + 1e-12)


def apply_responsibility_mog_noise(img_np, resp_map, topk=3, sigma=10, alpha=0.1, trial_seed=None, distance=20):
    """
    img_np: HxWxC uint8 or float [0,255] depends on dataset
    resp_map: HxW float (non-negative) — responsibility map or [-1, 1] responsibility map
    topk: number of Gaussian blobs
    sigma: base Gaussian sigma for blobs
    alpha: global amplitude scaling of perturbation (0..1 => fraction of 255)
    returns (mutant_image, perturbation_map)
    """
    np.random.seed(trial_seed)
    H, W = resp_map.shape
    r = resp_map.astype(np.float32)
    r = r / (r.max() + 1e-12)
    if r.max() <= 0:
        logging.warning("Somehow the responsibility map is all zeros, returning original image.")
        return img_np.astype(np.uint8), np.zeros((H, W), dtype=np.float32)

    # get peaks
    peaks = topk_peaks(r, k=topk, min_dist=min(20, int(distance)))

    # build mixture-of-gaussians mask
    mixture = np.zeros((H, W), dtype=np.float32)
    for (y, x) in peaks:
        amp = float(r[y, x])  # amplitude proportional to resp at peak
        s = max(1.0, sigma * (1.0 + 0.2 * (1 - r[y, x])))
        mixture += amp * gaussian_blob(H, W, y, x, s )

    if mixture.max() > 0:
        mixture = mixture / (mixture.max() + 1e-12)


    mutant, noisy_img_np = _apply_noise(img_np, sigma*70, mask=mixture, seed=trial_seed)
    mutant = np.clip(mutant, 0, 255).astype(np.uint8)
    return mutant, mixture


def refine_mask_mog(image_path: str, resp_map: np.ndarray, row: dict, trials: int = 1, extraction_type: ExtractionType = ExtractionType.MIXTURE_GAUSSIAN, **kwargs):
    """
    Refine the mask using a mixture of Gaussian noise application.
    Skips if mog best already exists at <output_dir>/mixture_of_gaussian/<name>/<name>_best.png.
    """
    start_time = time.time()
    img_name = os.path.basename(image_path)
    name = img_name.split(".")[0]
    model_name = kwargs.get("model_name", "yolo")
    model = load_model(model_name)
    if extraction_type == ExtractionType.MIXTURE_GAUSSIAN:
        output_dir = kwargs.get("output_dir", "./mixture_of_gaussian")
        out_dir = Path(output_dir) / "mixture_of_gaussian" / name
    elif extraction_type == ExtractionType.SALIENCY:
        output_dir = kwargs.get("output_dir", "./sailency")
        out_dir = Path(output_dir) / "sailency" / name
    else:
        output_dir = kwargs.get("output_dir", "./refined_masks")
        out_dir = Path(output_dir) / "refined_masks" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    image_metrics = Metrics()

    original_img = Image.open(image_path).convert("RGB")
    img_array = np.array(original_img)
    exp_mask = np.load(row['explanation_path']).astype(bool)
    if exp_mask.ndim == 3 and exp_mask.shape[2] == 3:
        exp_mask = exp_mask[:, :, 0]
    elif exp_mask.ndim == 3 and exp_mask.shape[0] == 3:
        exp_mask = exp_mask[0, :, :]
    else:
        exp_mask = exp_mask
    bbox_mask = bbox_to_mask(row['bbox'], img_array.shape[0], img_array.shape[1])
    outside_mask = exp_mask & (1 - bbox_mask)
    inside_mask = exp_mask & bbox_mask

    if not outside_mask.any():
        logging.info("No outside area in explanation mask for image %s,so using inside", name)
        outside_mask = exp_mask & bbox_mask

    # HYPERPARAMETER:
    total_budget = 1000
    no_improve = 0
    early_patience = 100  # patience for early stopping if no improvement is found
    topk_choices = [3, 5, 7, 9, 11, 13, 15]
    inferences = 0
    # standardised sigma choices
    sigmas = np.linspace(0.05, 0.25, 10) * 20
    checkpoints = {
        "outside": (False, "same_pred", outside_mask, None, None, None),
        "inside": (False, "same_pred", inside_mask, None, None, None),
        "exp": (False, "same_pred", exp_mask, None, None, None),
    }


    for mask_type, mask in checkpoints.items():
        # masked responsibility map (zero elsewhere)
        logging.info(f"mask type: {mask_type}, shape of mask: {mask[2].shape}")
        resp_masked = np.where(mask[2], resp_map, 0.0)
        if resp_masked.max() <= 0:
            continue  # nothing to try for this checkpoint

        area_responsibility =  np.count_nonzero(resp_masked)

        for topk in topk_choices:
            for dist in np.linspace(1, 100.0, 5) * area_responsibility:
                t = trials
                sigma = int(np.max(sigmas))
                logging.info(f"Applying mixture of Gaussian noise to {name} with topk={topk}, sigma={sigma}")
                mutant_img_array, perturb_map = apply_responsibility_mog_noise(
                    img_array, resp_masked, topk=topk, sigma=sigma, distance=dist,
                )
                # fig, axs = plt.subplots(1, 4)
                # fig.suptitle(f"topk: {topk}, sigma: {sigma}, alpha: {alpha}, seed: {t}")
                # axs[0].imshow(img_array)
                # axs[0].set_title("Original")
                # axs[1].imshow(perturb_map, cmap='coolwarm')
                # axs[1].set_title("Perturbation Map")
                # axs[2].imshow(mutant_img_array)
                # axs[2].set_title("Mutant Image")
                # axs[3].imshow(resp_masked)
                # axs[3].set_title("Responsibility Map")
                # plt.show()
                mutant_img = Image.fromarray(mutant_img_array)
                # save mutant
                fname = f"{name}_mog_{mask_type}_k{topk}_s{sigma}_d{int(dist)}"
                mutant_path = out_dir / fname


                preds = run_model(model, model_name, mutant_img)
                logging.info(f"Predictions for {fname}: {preds}")
                inferences += 1

                # compute distortion metrics
                lpips_val = compute_lpips(original_img, mutant_img)
                l2val = l2_norm(img_array, mutant_img_array)
                l1val = l1_norm(img_array, mutant_img_array)

                outcome, is_better, image_metrics = _check_model_outcome(
                    preds, row['target'], image_metrics, lpips_val, l2val, l1val, str(mutant_path), mask[2],
                    mutant_img
                )

                if is_better:
                    checkpoints[mask_type] = (True, outcome, mask[2], sigma, dist, topk)
                    logging.info(
                        f"MOG improved: {name} {mask_type} k{topk} s{sigma} t{t} dist {dist} -> {outcome}")
                    # save a copy named as best candidate
                    mutant_img.save(out_dir / f"{name}_mog_best_{mask_type}_{outcome}.png")

    # refine the sigma:
    for (worked, outcome, mask, best_sigma, best_dist, best_topk) in checkpoints.values():
        if not worked:
            best_sigma = sigmas[-1] + 20.0
            best_dist = 20 * np.count_nonzero(mask)
            best_topk = topk_choices[-1]

        rm = np.where(mask, resp_map, 0)
        if rm .max() <= 0:
            continue  # nothing to try for this checkpoint

        min_sigma = max(0.01, best_sigma * 0.05)
        n = 20
        sigmas_geom = np.geomspace(best_sigma, min_sigma, n)  # geometric spacing
        sigmas_lin = np.linspace(best_sigma, min_sigma, n)
        sigmas_to_test = np.unique(np.concatenate([sigmas_geom, sigmas_lin]))
        sigmas_to_test = np.sort(sigmas_to_test)
        for sigma in sigmas_to_test:
            t = trials
            logging.info(f"Applying mixture of Gaussian noise: [REFINED] to {name} with topk={best_topk}, sigma={sigma}, dist={best_dist}")
            mutant_img_array, perturb_map = apply_responsibility_mog_noise(
                img_array, rm, topk=best_topk, sigma=sigma, distance=best_dist,
            )

            mutant_img = Image.fromarray(mutant_img_array)
            fname = f"{name}_mog_k{topk}_s{sigma}_refined"
            mutant_path = out_dir / fname

            preds = run_model(model, model_name, mutant_img)
            logging.info(f"Predictions for {fname}: {preds}")
            inferences += 1

            # compute distortion metrics
            lpips_val = compute_lpips(original_img, mutant_img)
            l2val = l2_norm(img_array, mutant_img_array)
            l1val = l1_norm(img_array, mutant_img_array)

            outcome, is_better, image_metrics = _check_model_outcome(
                preds, row['target'], image_metrics, lpips_val, l2val, l1val, str(mutant_path), mask,
                mutant_img
            )

            if is_better:
                no_improve = 0
                logging.info(
                    f"MOG improved: {name} k{topk} s{sigma} dist{best_dist}  t{t} -> {outcome}")
                # save a copy named as best candidate
                mutant_img.save(out_dir / f"{name}_mog_best_refined_{outcome}.png")
            if inferences >= total_budget:
                logging.info("Reached budget for image %s", name)
                break

            if no_improve >= early_patience:
                logging.info("Reached patience for image %s", name)
                no_improve = 0

    end_time = time.time()
    image_metrics.time_taken = end_time - start_time
    image_metrics.number_of_inferences = inferences
    # delete model
    del model
    if image_metrics.no_pred or image_metrics.pred_changed or image_metrics.added_new_pred:
        logging.info("Refinement successful for image %s", name)
        # save best image(s)
        if image_metrics.no_pred and image_metrics.no_pred_best_img_path:
            best_path = Path(out_dir) / f"{name}_best_no_pred.png"
            Image.fromarray(np.array(Image.open(image_metrics.no_pred_best_img_path).convert("RGB"))).save(best_path)
        if image_metrics.pred_changed and image_metrics.pred_changed_best_img_path:
            best_path = Path(out_dir) / f"{name}_best_pred_changed.png"
            Image.fromarray(np.array(Image.open(image_metrics.pred_changed_best_img_path).convert("RGB"))).save(
                best_path)
        if image_metrics.added_new_pred and image_metrics.added_new_pred_best_img_path:
            best_path = Path(out_dir) / f"{name}_best_added_new_pred.png"
            Image.fromarray(np.array(Image.open(image_metrics.added_new_pred_best_img_path).convert("RGB"))).save(
                best_path)
        print(image_metrics.to_dict())
        return image_metrics.to_dict()
    else:
        logging.info("No refined image found that removes the bounding box or changes prediction for image %s", name)
        return image_metrics.to_dict()





def extraction(img_path: str, extraction_type: ExtractionType, results_analysis_pd: pd.DataFrame, **kwargs):
    """
    Depending on the Extraction Type, the algorithm with try to extract an image with minimal distance to the orginal image
    to cause the BOUNDING BOX to disappear.
    It will also return set of metrics that can be used to evaluate the method:
    Metrics to return:
        - Number of Calls to the model
        - Time Taken
        - Distances to the Original Image (l1 norm, l2 norm, LPIPS metric etc.)
    and Paths to the best image and best mask found.
    """
    logging.info(f"Starting extraction for image {img_path} with extraction type {extraction_type}")
    results = load_rex_result(img_path, results_analysis_pd)
    logging.info(f"Results for image {img_path} with extraction type {extraction_type}: {results}")
    # setup according to extraction type
    if extraction_type == ExtractionType.NOISE:
        # baseline use different levels of noise slowly
        logging.info(f"Noise extraction for image {img_path}")
        metrics = noise_extraction(img_path, results, output_dir=kwargs.get("output_dir", "./noise_attack"),
                                             noise_levels=kwargs.get("noise_levels", "linear"),
                                             n_trials=kwargs.get("n_trials", 20),
                                            model=kwargs.get("model_name", "yolo"))
        return {
            "img_path": img_path,
            "target": results['target'],
            "confidence": results['conf'],
        } | metrics
    elif extraction_type == ExtractionType.NOISE_TARGETED:
        # baseline uses different levels of noise but targeting outside the edges of the bounding box
        logging.info(f"Targeted Noise extraction for image {img_path}")
        metrics = noise_extraction(img_path, results,
                                             output_dir=kwargs.get("output_dir", "./noise_targeted_attack"),
                                             noise_levels=kwargs.get("noise_levels", "linear"),
                                             n_trials=kwargs.get("n_trials", 20), targeted=True, model=kwargs.get("model_name", "yolo"))
        return {
            "img_path": img_path,
            "target": results['target'],
            "confidence": results['conf'],
        } | metrics
    elif extraction_type == ExtractionType.GREEDY:
        # Generate Responsibility Map
        logging.info(f"Greedy extraction for image {img_path}")
        resp_maps = generate_resp_map(img_path, results, output_dir=kwargs.get("output_dir", "./NONE_ReX"),
                                      rex_script=kwargs.get("rex_script", "yolo"), model=kwargs.get("model_name", "yolo"))
        logging.info(f"resp_maps: {resp_maps}")
        metrics = refine_mask(img_path, resp_maps, results, **kwargs)
        return {
            "img_path": img_path,
            "target": results['target'],
            "confidence": results['conf'],
        } | metrics
    elif extraction_type == ExtractionType.SALIENCY:
        # Get saliency maps from RISE or Shap for image
        model_name = kwargs.get("model_name", "yolo")
        model = load_model(model_name)
        sufficiency_mask, sufficiency_confidence, saliency, results = load_drise_saliency(
            results,
            output_dir=kwargs.get("output_dir", "./drise_saliency"),
            rex_script=kwargs.get("rex_script", "yolo"),
            model=model,
            model_name=model_name,
        )
        metrics = refine_mask_mog(img_path, saliency, results, extraction_type=extraction_type, **kwargs)
        return {
            "img_path": img_path,
            "target": results['target'],
            "confidence": results['conf'],
        } | metrics
    elif extraction_type == ExtractionType.MIXTURE_GAUSSIAN:
        # Generate Responsibility Map
        logging.info(f"Mixture of Gaussian extraction for image {img_path}")
        resp_maps = np.load(results['responsibility_path'])
        metrics = refine_mask_mog(img_path, resp_maps, results, **kwargs)
        return {
            "img_path": img_path,
            "target": results['target'],
            "confidence": results['conf'],
        } | metrics

    else:
        raise Exception("Extraction Type not supported")
