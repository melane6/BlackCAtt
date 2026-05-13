"""
Run, load, and preprocessing for models for object detection tasks.
"""
from ultralytics import YOLO, RTDETR
from ultralytics.utils.metrics import bbox_iou
from art.estimators.object_detection import PyTorchFasterRCNN
from art.estimators.object_detection.pytorch_yolo import PyTorchYolo
from art.estimators.object_detection.pytorch_detection_transformer import PyTorchDetectionTransformer
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights
import torch as tt
from torchvision.transforms import functional as F
import numpy as np
from PIL import Image
from typing import Any
from rex_xai.responsibility.prediction import Prediction, Predictions

weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
device = tt.device("cuda" if tt.cuda.is_available() else "cpu")
class ModelType:
    YOLO = "yolo"
    SSD = "ssd"
    FASTERRCNN = "fasterrcnn"
    RFDETR = "rf-detr"
    # Add more model types as needed
# rf-detr
def load_rfdetr(weights: str = "rtdetr-l.pt"):
    model = RTDETR(weights).to(device)
    model.eval()
    return model

# fasterrcnn
def load_fasterrcnn(weights: str = "FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT"):
    if weights == "FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT":
        model = fasterrcnn_resnet50_fpn_v2(pretrained=True).to(device)
    else:
        model = fasterrcnn_resnet50_fpn_v2(weights=None)
        model.load_state_dict(tt.load(weights))
    model.eval()
    return model

# YOLO specific functions
def load_yolo(weights: str = "yolo11n.pt"):
    model = YOLO(weights).to(device)
    model.eval()
    return model

def yolo_result_to_pred(results, target, type="Predictions"):
    predictions = []

    for result in results:
        boxes = result.boxes  # Boxes object for bounding box outputs
        if len(boxes.cls) == 0:
            if type == "Predictions":
                predictions.append(Prediction("NONE", 0.0))
                continue
            elif type == "dict":
                predictions.append({})
        else:
            for i, box in enumerate(boxes):
                cls = box.cls.item()
                label = result.names.get(cls)
                confidence = box.conf.item()
                box = box.xyxy.cpu().numpy()[0]
                if type == "Predictions":
                    prediction = Prediction(label, confidence, box, target)
                    predictions.append(prediction)
                elif type == "dict":
                    predictions.append({"label": cls, "confidence": confidence, "box": box})
    if type == "Predictions":
        return Predictions(predictions)
    else:
        return predictions


# ssd
def load_ssd(weights: str = "nvidia_ssd"):
    ssd_model = tt.hub.load('NVIDIA/DeepLearningExamples:torchhub', 'nvidia_ssd')
    utils = tt.hub.load('NVIDIA/DeepLearningExamples:torchhub', 'nvidia_ssd_processing_utils')
    ssd_model.eval()
    return ssd_model, utils

def preprocess_for_yolo(image: str|np.ndarray|Image.Image):
    if isinstance(image, str):
        img = Image.open(image).convert("RGB")
    elif isinstance(image, Image.Image):
        img = image
    else:
        img = Image.fromarray(image).convert("RGB")
    arr = np.asarray(img).astype("float32")
    if device == "cuda":
        arr = tt.from_numpy(arr).to(device)
    return arr

def preprocess_for_ssd(image_path: str, utils):
    img = Image.open(image_path).convert("RGB")
    img = np.array(img)
    tensor = utils.prepare_input([img])
    return tensor

def preprocess_for_fasterrcnn(image_path: str|np.ndarray|Image.Image):
    if isinstance(image_path, str):
        img = Image.open(image_path).convert("RGB")
        img = F.to_tensor(img).to(device)
        return img
    elif isinstance(image_path, np.ndarray):
        img = Image.fromarray(image_path).convert("RGB")
        img = F.to_tensor(img).to(device)
        return img
    elif isinstance(image_path, Image.Image):
        img = image_path
        img = F.to_tensor(img).to(device)
        return img
    else:
        raise ValueError("image_path must be a string, numpy array, or PIL image")

# General functions
def load_model(model_name: str, weights: str = None):
    if model_name == ModelType.YOLO:
        return load_yolo(weights or "yolo11n.pt")
    elif model_name == ModelType.SSD:
        return load_ssd(weights or "nvidia_ssd")
    elif model_name == ModelType.FASTERRCNN:
        return load_fasterrcnn(weights or "FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT")
    elif model_name == ModelType.RFDETR:
        return load_rfdetr(weights or "rtdetr-l.pt")
    else:
        raise ValueError("Unknown model type")

def run_model(model: Any, model_name: str, image_path: str|np.ndarray|Image.Image):
    if model_name == ModelType.YOLO or model_name == ModelType.RFDETR:
        img_np = preprocess_for_yolo(image_path)
        with tt.no_grad():
            with tt.autocast("cuda"):
                results = model(img_np, verbose=False)
        preds = yolo_result_to_pred(results, None)
        return preds
    elif model_name == ModelType.FASTERRCNN:
        img_tensor = preprocess_for_fasterrcnn(image_path)
        with tt.no_grad():
            preds = model([img_tensor])[0]
            preds["boxes"] = preds["boxes"].cpu().numpy()
            preds["labels"] = preds["labels"].cpu().numpy()
            preds["scores"] = preds["scores"].cpu().numpy()
        predictions = []
        for i, box in enumerate(preds["boxes"]):
            label = weights.meta["categories"][preds["labels"][i]]
            confidence = preds["scores"][i]
            box = box.tolist()
            prediction = Prediction(label, confidence, box, None)
            predictions.append(prediction)
        return Predictions(predictions)

    else:
        raise NotImplementedError(f"Only YOLO, RFDETR and Fasterrcnn inference implemented: not {model_name}")

class ModelWrapper:
    def __init__(self, detector):
        self.detector = detector
        self.names = detector.names
        self.name_to_id = {v: k for k, v in self.names.items()}

    def predict(self, x, raw=False):
        # x: numpy (H, W, C) or tensor (B, C, H, W)
        if raw:
            return self.detector.model(x)
        else:
            return self.detector.predict(x, verbose=False)

    def get_top_labels(self, logits, k=5):
        # logits: [B, 80, N]
        probs = logits.sigmoid()
        class_max_scores, _ = tt.max(probs[0], dim=1)
        topk_scores, topk_indices = tt.topk(class_max_scores, k)
        topk_labels = [self.names[idx.item()] for idx in topk_indices]
        return list(zip(topk_labels, topk_scores.cpu().numpy()))


    def get_max_iou_conf(self, results, target_box, target_label_id=None):
        """Finds the detection that best matches the target location."""
        if len(results[0].boxes) == 0:
            return 0.0

        # Convert target_box to tensor for IoU calculation
        t_box = tt.tensor(target_box).reshape(1, 4)
        p_boxes = results[0].boxes.xyxy
        p_confs = results[0].boxes.conf
        p_clss = results[0].boxes.cls

        ious = bbox_iou(t_box, p_boxes)  # [1, N]

        # If target_label_id is provided, only look at boxes of that class
        if target_label_id is not None:
            mask = (p_clss == target_label_id)
            if not mask.any(): return 0.0
            ious = ious[:, mask]
            p_confs = p_confs[mask]

        if ious.numel() == 0: return 0.0

        # We define "presence" as IoU * Confidence
        weighted_conf = ious * p_confs
        return weighted_conf.max().item()

    def get_match_score(self, result, t_box, t_label_id):
        """Returns the highest (IoU * Confidence) for a specific label in a box."""
        if len(result.boxes) == 0:
            return 0.0

        # Convert boxes to tensors
        p_boxes = result.boxes.xyxy
        p_confs = result.boxes.conf
        p_clss = result.boxes.cls
        t_box_tensor = tt.tensor(t_box, device=p_boxes.device).view(1, 4)

        # Calculate overlap with all predicted boxes
        ious = bbox_iou(t_box_tensor, p_boxes).squeeze(0)  # [N]

        # Filter by class ID
        class_mask = (p_clss == t_label_id)
        if not any(class_mask):
            return 0.0

        # Score = overlap * confidence.
        # This rewards the attack for getting the box in the right place AND high confidence.
        scores = ious[class_mask] * p_confs[class_mask]
        return scores.max().item()

    def loss_raw(self,original_results, logits, loss_type='box_disappearing'):
        # logits: dict with keys 'boxes', 'scores', 'feats' for image
        # original_results: list of dicts, each dict has keys 'label', 'confidence', 'box' for image
        scores = self.get_top_labels(logits['scores'], k=20)
        loss = 0.0
        if loss_type == "box_disappearing":
            # Aim is to remove all the bbox
            print(scores)
            for label in [t['label'] for t in original_results]:
                if label in dict(scores):
                    loss += dict(scores)[label]

        elif loss_type == "box_creation":
            # Aim is to create new bbox (not in original results)
            for label, score in scores:
                if label not in [t['label'] for t in original_results]:
                    loss += (1 - score)

        elif loss_type == "label_changing":
            # Similar Bbox to original results, but with a different class
            for label, score in scores:
                for t in original_results:
                    if label == t['label']:
                        # check if there is overlap between the two boxes
                        if bbox_iou(t['box'], score[1]).item() > 0.5:
                            loss += (1 - score)

        elif loss_type == "margin_loss":
            # Score of correct class - Score of the next best class
            for t in original_results:
                label = t['label']
                if label is None or label == "NONE":
                    continue
                if label in dict(scores):
                    correct_score = dict(scores)[label]
                    other_scores = [s for l, s in scores if l != label]
                    max_other = max(other_scores) if other_scores else 0.0
                    loss += (correct_score - max_other)

        else:
            raise ValueError(f"Unknown loss type: {loss_type}")

        return [loss]


    def loss(self, target_list, results_list, loss_type='box_disappearing'):
        all_losses = []

        # Iterate over each image in the batch
        for i, result in enumerate(results_list):
            # target_list[i] is a dict or list of dicts for this specific image
            targets = target_list[i] if isinstance(target_list[i], list) else [target_list[i]]

            image_loss = 0.0
            for target in targets:
                t_box = target['box']
                t_label_id = target['label']

                # Current 'presence' score of the target object
                current_score = self.get_match_score(result, t_box, t_label_id)

                if loss_type == 'box_disappearing':
                    # Goal: Minimize the score
                    image_loss += current_score

                elif loss_type == 'box_creation':
                    # Goal: Maximize score (Minimize 1 - score)
                    image_loss += (1 - current_score)

                elif loss_type == 'label_changing':
                    # loop through all the predictions and find the one with the highest IoU
                    labels = [pred.cls.item() for pred in result.boxes]
                    if len(result.boxes) == 0:
                        image_loss = 0.5
                    for pred in result.boxes:
                        p_box = pred.xyxy
                        p_label_id = pred.cls.item()
                        t_box = tt.tensor(t_box, device=p_box.device).view(1, 4)
                        if bbox_iou(t_box, p_box).item() > 0.5:
                            # If the predicted label is the same as the target label, we want to minimize the score
                            if p_label_id == t_label_id:
                                image_loss += 0.5 + current_score
                            else:
                                # If the predicted label is different from the target label, we want to maximize the score
                                image_loss += (1 - current_score)
                        else:
                            if p_label_id != t_label_id:
                                image_loss += (1 - current_score)

                    if image_loss <= 0.2 and t_label_id in labels:
                        image_loss += 0.2

                elif loss_type == 'margin_loss':
                    # Score of correct class - Score of the next best class
                    other_scores = [self.get_match_score(result, t_box, tid)
                                    for name, tid in self.name_to_id.items() if tid != t_label_id]
                    max_other = max(other_scores) if other_scores else 0.0
                    image_loss += (current_score - max_other)

            all_losses.append(image_loss / len(targets))

        return np.array(all_losses)

def wrapper_pytorch_art(model, model_name):
    if model_name == ModelType.YOLO:
        return ModelWrapper(model)
    elif model_name == ModelType.RFDETR:
        #return PyTorchDetectionTransformer(model, channels_first=True)
        return ModelWrapper(model)
    elif model_name == ModelType.FASTERRCNN:
        return PyTorchFasterRCNN(model, channels_first=False)
    else:
        raise ValueError(f"Unknown model type: {model_name}")
