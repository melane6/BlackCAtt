"""
Parallel Rectangle Flip Attack (PRFA) implementation for adversarial attacks on Object Detection
"""
import time
from typing import List

import numpy as np
import matplotlib.pyplot as plt

from causal_attack.metrics import bbox_to_mask
from causal_attack.model import yolo_result_to_pred
from causal_attack.square_attack.square_attack import p_selection
from scripts.util import compute_norm


def prfa_attack(model, x, y, corr_classified, eps, n_iters, p_init, targeted, loss_type, resp_map: List[str] = None
                     , row: dict=None, exps = None, targets = None):
    """
    Perform the Parallel Rectangle Flip Attack (PRFA) on the given images.
    """
    np.random.seed(0)
    found = False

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
            arg_eps = eps
            eps = eps * 255.0
        print(f"Detected [0, 255] range. Clipping to 0-255. Eps: {eps:.2f}")


    n_queries = 0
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

    delta = np.random.choice([-eps, eps], size=[1, c, 1, w])
    if resp_map is not None:
        delta = delta * inside_mask
    # Project to valid image range
    x_best = np.clip(x + delta, min_val, max_val)
    logits = model.predict(x_best[0].transpose(1, 2, 0))  # Send HWC
    loss_min = model.loss(y, logits, loss_type=loss_type)
    print(f"Initial Loss: {loss_min[0]:.5f}")
    if loss_min[0] <= 0.0:
        print("Attack Successful at initialization!")
        found = True
        metadata = {'n_queries': n_queries, 'found': found, 'time_taken': time.time() - time_start, 'loss_min': loss_min[0],
                    'eps': arg_eps, 'p_init': p_init, 'n_iters': n_iters, 'current_iter': 0, 'loss_type': loss_type,
                     'final_prediction': yolo_result_to_pred(logits, None, type="dict")}
        return x_best, metadata
    curr_delta = x_best - x

    n_queries += 1
    flip_flag = False
    flip_delta = None
    flip_zone = None
    flip_centre_hs = None
    flip_centre_ws = None


    for i_iter in range(n_iters):
        p = p_selection(p_init, i_iter, n_iters)
        s = min(max(int(round(np.sqrt(p * n_features / c))), 1), h - 1)

        attack_points = []
        centre_hs = []
        centre_ws = []
        attack_parallel_num = 1

        for _ in range(0, int(attack_parallel_num)):
            centre_h = np.random.randint(0, h - s)
            centre_w = np.random.randint(0, w - s)

            centre_hs.append(centre_h)
            centre_ws.append(centre_w)

        if not flip_flag:
            flip_centre_hs = np.array(centre_hs)
            flip_centre_ws = np.array(centre_ws)
        else:
            centre_hs = flip_centre_hs
            centre_ws = flip_centre_ws

        # attack parallel

        for count, (centre_h, centre_w) in enumerate(zip(centre_hs, centre_ws)):
            if centre_h > h-s or centre_w > w-s:
                continue
            x_window = x[:, :, centre_h:centre_h+s, centre_w:centre_w+s]
            x_best_window = x_best[:, :, centre_h:centre_h+s, centre_w:centre_w+s]

            if not flip_flag:
                while np.sum(np.abs(np.clip(x_window + curr_delta[:,:,centre_h:centre_h+s, centre_w:centre_w+s]
                        , min_val, max_val) - x_best_window) < 10**-7) == c*s*s:
                    curr_delta[:,:,centre_h:centre_h+s, centre_w:centre_w+s] = np.random.choice([-eps, eps], size=[c, 1, 1])
                    flip_delta = curr_delta
                    if count+1 == attack_parallel_num:
                        flip_flag = True
                        flip_zone = 'h1'
            else:
                flip_size = int(s / 2)
                flip_delta_sign = np.ones((1, c, s, s), dtype=np.float32)
                if flip_zone == 'h1':
                    flip_delta_sign[:, :, flip_size:, :] = flip_delta_sign[:, :, flip_size:, :] * -1.0
                    curr_delta[:,:,centre_h:centre_h+s, centre_w:centre_w+s] += flip_delta[:,:,centre_h:centre_h+s, centre_w:centre_w+s]*flip_delta_sign
                    if count+1 == attack_parallel_num:
                        flip_zone = 'h2'
                elif flip_zone == 'h2':
                    flip_delta_sign[:, :, flip_size:, :] = flip_delta_sign[:, :, flip_size:, :] * -1.0
                    curr_delta[:, :, centre_h:centre_h + s, centre_w:centre_w + s] += flip_delta[:, :, centre_h:centre_h + s, centre_w:centre_w + s] * flip_delta_sign
                    if count + 1 == attack_parallel_num:
                        flip_flag = False
        curr_delta = curr_delta * inside_mask if resp_map is not None else curr_delta
        if resp_map is None:
            x_new = np.clip(x + curr_delta,  min_val, max_val)
        else:
            x_new = np.clip(x + (curr_delta*inside_mask), min_val, max_val)

        diff = np.abs(x_new - x_best).sum()
        if diff < 1e-5:
            continue

        # l2_norm = compute_norm(x, x_new, norm_type='l2')
        # print(f"Iter {i_iter}: L2 norm of perturbation: {l2_norm:.5f}")


        logits = model.predict(x_new[0].transpose(1, 2, 0))  # Send HWC
        loss = model.loss(y, logits, loss_type=loss_type)
        n_queries += 1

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


        if i_iter % 100 == 0:
            time_total = time.time() - time_start
            print(f"Iter {i_iter}: Loss={loss_min[0]:.5f}, Time={time_total:.2f}s")
            for r in logits:
                print(f"Prediction: {r.boxes.xyxy} {r.boxes.conf} cls: {r.boxes.cls}")
            print(f"Ground Truth: {y}")
    x_best_pred = model.predict(x_best[0].transpose(1, 2, 0))
    x_best_pred = yolo_result_to_pred(x_best_pred, None, type="dict")
    metadata = {'n_queries': n_queries, 'found': found, 'time_taken': time.time() - time_start, 'loss_min': loss_min[0],
                'eps': arg_eps, 'p_init': p_init, 'n_iters': n_iters, 'current_iter': i_iter, 'loss_type': loss_type,
                 'final_prediction': x_best_pred}

    return x_best, metadata









