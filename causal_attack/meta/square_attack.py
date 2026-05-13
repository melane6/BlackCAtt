import logging as log
import time
from typing import List

import numpy as np
import matplotlib.pyplot as plt
import torch

from causal_attack.square_attack.utils import sq_loss, get_scores_and_labels, filter_scores_labels, dense_to_onehot, random_classes_except_current
from causal_attack.metrics import bbox_to_mask
from scripts.util import compute_norm
from causal_attack.model import yolo_result_to_pred

np.set_printoptions(precision=5, suppress=True)

# import pydevd
# pydevd.settrace("192.168.40.146",port=8877)


def p_selection(p_init, it, n_iters):
    """ Piece-wise constant schedule for p (the size of the square) """
    it = int(it / n_iters * 10000)
    if 10 < it <= 50:
        p = p_init / 2
    elif 50 < it <= 200:
        p = p_init / 4
    elif 200 < it <= 500:
        p = p_init / 8
    elif 500 < it <= 1000:
        p = p_init / 16
    elif 1000 < it <= 2000:
        p = p_init / 32
    elif 2000 < it <= 4000:
        p = p_init / 64
    elif 4000 < it <= 6000:
        p = p_init / 128
    elif 6000 < it <= 8000:
        p = p_init / 256
    elif 8000 < it:
        p = p_init / 512
    else:
        p = p_init
    return p


def pseudo_gaussian_pert_rectangles(x, y):
    delta = np.zeros([x, y])
    x_c, y_c = x // 2 + 1, y // 2 + 1

    counter2 = [x_c - 1, y_c - 1]
    for counter in range(0, max(x_c, y_c)):
        delta[max(counter2[0], 0):min(counter2[0] + (2 * counter + 1), x),
              max(0, counter2[1]):min(counter2[1] + (2 * counter + 1), y)] += 1.0 / (counter + 1) ** 2

        counter2[0] -= 1
        counter2[1] -= 1

    delta /= np.sqrt(np.sum(delta ** 2, keepdims=True))

    return delta


def meta_pseudo_gaussian_pert(s):
    delta = np.zeros([s, s])
    n_subsquares = 2
    if n_subsquares == 2:
        delta[:s // 2] = pseudo_gaussian_pert_rectangles(s // 2, s)
        delta[s // 2:] = pseudo_gaussian_pert_rectangles(s - s // 2, s) * (-1)
        delta /= np.sqrt(np.sum(delta ** 2, keepdims=True))
        if np.random.rand(1) > 0.5: delta = np.transpose(delta)

    elif n_subsquares == 4:
        delta[:s // 2, :s // 2] = pseudo_gaussian_pert_rectangles(s // 2, s // 2) * np.random.choice([-1, 1])
        delta[s // 2:, :s // 2] = pseudo_gaussian_pert_rectangles(s - s // 2, s // 2) * np.random.choice([-1, 1])
        delta[:s // 2, s // 2:] = pseudo_gaussian_pert_rectangles(s // 2, s - s // 2) * np.random.choice([-1, 1])
        delta[s // 2:, s // 2:] = pseudo_gaussian_pert_rectangles(s - s // 2, s - s // 2) * np.random.choice([-1, 1])
        delta /= np.sqrt(np.sum(delta ** 2, keepdims=True))

    return delta

def square_attack_l2(model, x, y, corr_classified, eps, n_iters, p_init, targeted, loss_type, resp_map: List[str] = None
                     , row: dict=None, exps = None, targets = None):
    """
    Refined L2 Square Attack for Object Detection
    x: (B, C, H, W) numpy array, usually float32 range [0, 255]
    """
    np.random.seed(0)
    found = False
    # 1. Setup & Initialization
    assert x.ndim == 4, f"Expected x to be (B, C, H, W), got {x.shape}"
    assert x.shape[1] == 3, f"Expected x to have 3 channels, got {x.shape[1]}"
    c, h, w = x.shape[1:]
    n_features = c * h * w

    if x.max() <= 1.0:
        min_val, max_val = 0.0, 1.0
        arg_eps = eps
        print(f"Detected [0, 1] range. Clipping to 0-1. Eps: {eps:.5f}")
    else:
        min_val, max_val = 0.0, 255.0
        if eps < 1.0:
            print(f"Detected [0, 255] range but eps is small ({eps:.5f}). Scaling eps by 255.")
            arg_eps =  eps
            eps = eps * 255.0 * np.sqrt(c * h * w)
        print(f"Detected [0, 255] range. Clipping to 0-255. Eps: {eps:.2f}")

    # x_best holds the best adversarial example found so far
    x_best = np.copy(x)

    # Initial perturbation (random noise) to break symmetry
    # We use a simple random normal distribution scaled to eps

    delta_init = np.random.normal(0, 1, x.shape).astype(np.float32)
    # Project delta_init onto L2 ball
    norm = np.sqrt(np.sum(delta_init ** 2, axis=(1, 2, 3), keepdims=True))
    delta_init = delta_init / (norm + 1e-10) * eps
    x_best = np.clip(x + delta_init, 0, 255)

    print(f"Initial perturbation norm: {compute_norm(x, x_best, norm_type='l2'):.5f}")

    # 2. Initial Prediction
    # Transpose for model if needed (ModelWrapper should handle this, but being safe)
    # Assuming ModelWrapper.predict expects (H, W, C) for single image or (B, C, H, W)
    # We will pass (B, C, H, W) and let the wrapper handle it.
    print("Initial prediction...")
    logits = model.predict(x_best[0].transpose(1, 2, 0))  # Send HWC

    loss_min = model.loss(y, logits, loss_type=loss_type)
    print(f"Initial Loss: {loss_min[0]}")

    n_queries = 1
    time_start = time.time()

    if resp_map is not None:
        if len(y) > 1:
            exp_mask = np.zeros((h, w), dtype=bool)
            inside_mask = np.zeros((h, w), dtype=bool)
            for key, exp in exps.items():
                if exp.ndim == 3 and exp.shape[2] == 3:
                    exp = exp[:, :, 0].astype(bool)
                elif exp.ndim == 3 and exp.shape[0] == 3:
                    exp = exp_mask[0, :, :].astype(bool)
                exp_mask = exp_mask | exp
                bbox = bbox_to_mask(targets[key], h, w)
                inside_mask = inside_mask | (exp & bbox)
        else:

            resp_map[0] = resp_map[0] / np.max(resp_map[0])
            exp_mask = np.load(row['explanation_path']).astype(bool)
            if exp_mask.ndim == 3 and exp_mask.shape[2] == 3:
                exp_mask = exp_mask[:, :, 0]
            elif exp_mask.ndim == 3 and exp_mask.shape[0] == 3:
                exp_mask = exp_mask[0, :, :]
            bbox_mask = bbox_to_mask(row['bbox'], x[0].shape[1], x[0].shape[2])
            outside_mask = exp_mask & (1 - bbox_mask)
            inside_mask = exp_mask & bbox_mask



    # 3. Attack Loop
    for i_iter in range(n_iters):
        # p determines the size of the square we flip
        # Decay p over time (standard Square Attack schedule)
        p = p_selection(p_init, i_iter, n_iters)
        s = max(int(round(np.sqrt(p * n_features / c))), 3)
        if s % 2 == 0: s += 1

        # Prepare candidate x_new
        x_curr = x_best.copy()

        # --- SQUARE UPDATE STEP ---
        # 1. Select a random center for the square
        center_h = np.random.randint(0, h - s)
        center_w = np.random.randint(0, w - s)


        window_noise = np.random.normal(0, 1, (c, s, s)).astype(np.float32)
        # Project window_noise to have L2 norm = eps (or a fraction of eps)
        norm = np.sqrt(np.sum(window_noise ** 2))
        window_noise = window_noise / (norm + 1e-10) * eps
        current_delta = x_curr - x

        current_delta[:, :, center_h:center_h + s, center_w:center_w + s] += window_noise
        current_delta = current_delta * inside_mask if resp_map is not None else current_delta

        # Project entire image back to L2 Ball of radius eps
        delta_norm = np.sqrt(np.sum(current_delta ** 2, axis=(1, 2, 3), keepdims=True))
        scaled_delta = current_delta / (delta_norm + 1e-10) * eps

        # 5. Create a new candidate image
        if resp_map is None:
            x_new = np.clip(x + scaled_delta, 0, 255)
        else:
            x_new = np.clip(x + (scaled_delta*inside_mask), min_val, max_val)

        # --- EVALUATION STEP ---
        # Verify the image actually changed
        diff = np.abs(x_new - x_best).sum()
        if diff < 1e-5:
            continue

        if resp_map is not None:
            if np.sum(inside_mask[center_h:center_h + s, center_w:center_w + s]) == 0:
                continue

        # Predict
        logits = model.predict(x_new[0].transpose(1, 2, 0))  # Send HWC
        loss = model.loss(y, logits, loss_type=loss_type)
        n_queries += 1

        # Minimize Loss logic
        # If loss improved (is smaller), keep x_new
        if loss[0] < loss_min[0]:
            loss_min[0] = loss[0]
            x_best = x_new
            print(f"Iter {i_iter}: Loss improved to {loss_min[0]:.5f}")

            if loss[0] < 0.05 and loss_type == 'box_disappearing':
                found = True
                print("Attack Successful (Vanished)!")
                break
            if loss_type == 'box_creation' and loss[0] < 0.2:  # confident > 0.8
                found = True
                print("Attack Successful (Created)!")
                break

            if loss_type == 'margin_loss' and loss[0] <= 0.0:
                print("Attack Successful (Margin Loss)!")
                found = True
                break

            if loss_type == 'label_changing' and loss[0] <= 0.2:
                print("Attack Successful (Label Changing)!")
                found = True
                break

        # Logging every 100 iterations
        if i_iter % 100 == 0:
            time_total = time.time() - time_start
            print(f"Iter {i_iter}: Loss={loss_min[0]:.5f}, Time={time_total:.2f}s")
            for r  in logits:
                print(f"Prediction: {r.boxes.xyxy} {r.boxes.conf} cls: {r.boxes.cls}")
            print(f"Ground Truth: {y}")
    x_best_pred = model.predict(x_best[0].transpose(1, 2, 0))
    x_best_pred = yolo_result_to_pred(x_best_pred, None, type="dict")
    metadata = {'n_queries': n_queries,
            'found': found, 'time_taken': time.time() - time_start,
            'eps': arg_eps, 'p_init': p_init, 'n_iters': n_iters, 'current_iter': i_iter, 'loss_type': loss_type,
            'loss_min': loss_min[0], 'final_prediction': x_best_pred}

    return x_best, metadata
