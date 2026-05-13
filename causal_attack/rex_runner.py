"""
Run ReX on a given model and dataset and collect results.
"""
import importlib
import os
from pathlib import Path
import subprocess
import logging
import torch as tt
import pandas as pd
import torchvision
from PIL import Image
from rex_xai.explanation.explanation import Explanation
from rex_xai.input.config import CausalArgs
from rex_xai.responsibility.prediction import Prediction, Predictions
from rex_xai.responsibility.resp_maps import ResponsibilityMaps
from rex_xai.utils._utils import Strategy
from vision_explanation_methods import DRISE_runner
from vision_explanation_methods.explanations import common as od_common
import torch
import numpy as np


class Yolo():
    def __init__(self, model, model_name):
        self._model = model
        self._model_name = model_name
        if self._model_name == "yolo" or self._model_name == "rf-detr":
            self._number_of_classes = 80
        elif self._model_name == "fasterrcnn":
            self._number_of_classes = 95
        else:
            raise ValueError("Unknown model type")

    def predict(self, x: torch.tensor):
        if self._model_name == "yolo" or self._model_name == "rf-detr":
            return self.predict_yolo(x)
        elif self._model_name == "fasterrcnn":
            return self.predict_fasterrcnn(x)
        else:
            raise ValueError("Unknown model type")

    def predict_yolo(self, x: torch.tensor):
        """Creates a list of detection records from the image predictions."""
        raw_detections = []
        for x_el in x:
            input = (
                np.ascontiguousarray(np.transpose(x_el.cpu().numpy(), (1, 2, 0))) * 255
            ).astype("uint8")
            raw_detection = self._model.predict(input, verbose=False)
            raw_detections.append(raw_detection)

        detections = []
        for raw_detection in raw_detections:
            scores = raw_detection[0].boxes.conf
            boxes = raw_detection[0].boxes.xyxy
            class_ids = raw_detection[0].boxes.cls

            indices = scores > 0

            scores = scores[indices]
            boxes = boxes[indices]
            class_ids = class_ids[indices]

            detections.append(
                od_common.DetectionRecord(
                    bounding_boxes=boxes,
                    class_scores=od_common.expand_class_scores(
                        scores, class_ids, self._number_of_classes
                    ),
                    objectness_scores=torch.tensor([1.0] * len(scores)),
                )
            )
        return detections

    def predict_fasterrcnn(self, x: torch.tensor):
        """Creates a list of detection records from the image predictions."""
        with torch.no_grad():
            raw_detections = self._model(x)

        def apply_nms(orig_prediction: dict, iou_thresh: float = 0.5):
            keep = torchvision.ops.nms(
                orig_prediction["boxes"], orig_prediction["scores"], iou_thresh
            )

            nms_prediction = orig_prediction
            nms_prediction["boxes"] = nms_prediction["boxes"][keep]
            nms_prediction["scores"] = nms_prediction["scores"][keep]
            nms_prediction["labels"] = nms_prediction["labels"][keep]
            return nms_prediction

        def filter_score(orig_prediction: dict, score_thresh: float = 0.5):
            keep = orig_prediction["scores"] > score_thresh

            filter_prediction = orig_prediction
            filter_prediction["boxes"] = filter_prediction["boxes"][keep]
            filter_prediction["scores"] = filter_prediction["scores"][keep]
            filter_prediction["labels"] = filter_prediction["labels"][keep]
            return filter_prediction

        detections = []
        for raw_detection in raw_detections:
            raw_detection = apply_nms(raw_detection, 0.005)
            raw_detection = filter_score(raw_detection, 0.5)
            expanded_class_scores = od_common.expand_class_scores(
                raw_detection["scores"],
                raw_detection["labels"],
                self._number_of_classes,
            )
            detections.append(
                od_common.DetectionRecord(
                    bounding_boxes=raw_detection["boxes"],
                    class_scores=expanded_class_scores,
                    objectness_scores=torch.tensor(
                        [1.0] * raw_detection["boxes"].shape[0]
                    ),
                )
            )

        return detections

    @property
    def number_of_classes(self):
        return self._number_of_classes


def run_rex_on_image(image_path: str, output_dir: str, script: str = "yolo.py", dump_name: str = None, verbose: bool = False, config_path: str = None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    name = Path(image_path).stem
    dump_path = output_dir / "rex_coco_dump.csv"

    cmd = [
        "ReX",
        image_path,
        "--script", script,
        "--output", str(output_dir / f"{name}_exp.png"),
        "--dump", str(dump_path),
        "-v"
    ]

    if config_path:
        cmd.append("-c")
        cmd.append(config_path)

    if verbose:
        logging.info("Running ReX: %s", " ".join(cmd))
    try:
        # run and wait up to timeout; keep stdout/stderr streaming to Python process
        subprocess.run(cmd, check=True)
    except subprocess.TimeoutExpired:
        logging.exception(f"ReX timed out for image %s", image_path)
    except subprocess.CalledProcessError:
        logging.exception("ReX returned non-zero exit code for %s", image_path)
    except FileNotFoundError:
        logging.exception("ReX binary not found on PATH; cannot run ReX")
    return dump_path

def run_rex_with_attack(image_path: str, output_dir: str = "greedy_attack", script: str = "yolo.py", model: str = "yolo"):
    try:
        command = [
            "ReX",
            image_path,
            "--script", script,
            "--custom_target", "NONE",
            "--context", image_path,
            "--noise", "45",
            "--dump", f"{output_dir}/dumps/NONE_target_{model}_dump.csv",
            "--no_extract",
            "--iters", "10",
            "-vv"]
        logging.info("Generating resp map with command: %s", ' '.join(command))
        subprocess.run(command, check=True)
    except Exception as e:
        logging.exception(f"Failed to run ReX with attack: {e}")
        return None # need to make this more specific future
    df = pd.read_csv(f"{output_dir}/dumps/NONE_target_{model}_dump.csv")
    resp_map_path = df[df['path'] == image_path]['responsibility'].values[0]

    logging.info(f"Generated resp map at {resp_map_path}")
    return resp_map_path

def drise_runner(img_path: str, model: object, model_name: str, output_dir: str = "rise_attack", nummasks: int = 50):
    os.makedirs(f"{output_dir}", exist_ok=True)
    basename = Path(img_path).stem
    model_object = Yolo(model, model_name)
    res, path, labels, saliency = DRISE_runner.get_drise_saliency_map(
            imagelocation=img_path,
            model=model_object,
            numclasses=model_object.number_of_classes,
            savename=f"{output_dir}/{basename}_saliency_",
            nummasks=nummasks,
            max_figures=2,
            maskres=(4, 4),
    )
    np.save(f"{output_dir}/{basename}_saliency.npy", saliency)
    return saliency[:,:, 0]

def get_pred_function(rex_script: str):
    name, _ = os.path.splitext(rex_script)
    spec = importlib.util.spec_from_file_location(name, rex_script)
    script = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(script)  # type: ignore
    except Exception as e:
        logging.error(f"Error loading ReX script {rex_script}: {e}")
        return None, None
    if hasattr(script, "prediction_function"):
        pred_func = script.prediction_function
    else:
        logging.info(f"Loading ReX script from {rex_script}: functions in script: {dir(script)}")
        pred_func = None

    if hasattr(script, "preprocess"):
        preprocess = script.preprocess
    else:
        preprocess = None
        logging.info(f"No preprocess function found in {rex_script}")

    return pred_func, preprocess


def extract_explanation(image_path: str, output_dir: str, heatmap: np.ndarray, target: Predictions, rex_script: str, model: object = None, model_name: str = None):
    resp_map = ResponsibilityMaps(style="Multiplicative", height=heatmap.shape[0], width=heatmap.shape[1])
    print(target[0].classification)
    resp_map.new_map(target[0].classification)
    resp_map.maps[target[0].classification] = heatmap.astype("float32")
    img = Image.open(image_path).convert("RGB")
    pred_func, preprocess = get_pred_function(rex_script)
    data = preprocess(image_path, (1, 3, img.height, img.width), device="cuda")
    data.target = target[0]
    data.targets = target
    data.device = "cuda"
    causal_args = CausalArgs()
    causal_args.gpu = False
    causal_args.strategy == Strategy.Global
    exp = Explanation(
        resp_map,
        pred_func,
        data,
        causal_args,
        {},
    )
    exp.extract()
    mask = exp.sufficiency_mask
    if isinstance(mask, tt.Tensor):
        mask = mask.detach().cpu().numpy()
    elif isinstance(t, np.ndarray):
        mask = mask
    np.save(os.path.join(output_dir, f"{Path(image_path).stem}_rex_explanation.npy"), mask)
    exp.save(os.path.join(output_dir, f"{Path(image_path).stem}_rex_explanation.png"), exp.sufficiency_mask)
    return mask, exp.sufficiency_confidence
