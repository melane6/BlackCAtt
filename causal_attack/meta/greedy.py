"""
Blended attack for l2 norm that is loss based
"""
import time
from typing import List

import numpy as np
from matplotlib import pyplot as plt

from causal_attack.metrics import bbox_to_mask
from causal_attack.model import yolo_result_to_pred
from causal_attack.square_attack.square_attack import p_selection
from scripts.util import compute_norm


def greedy_attack(model,  x, y, corr_classified, eps, n_iters, p_init, targeted, loss_type, resp_map: List[str]
                     , row: dict, exps = None, targets = None):
    np.random.seed(0)
    found = False
    n_queries = 0
    time_start = time.time()
    # 1. Setup & Initialization
    assert x.ndim == 4, f"Expected x to be (B, C, H, W), got {x.shape}"
    assert x.shape[1] == 3, f"Expected x to have 3 channels, got {x.shape[1]}"
    c, h, w = x.shape[1:]

    if x.max() <= 1.0:
        min_val, max_val = 0.0, 1.0
        arg_eps = eps
        print(f"Detected [0, 1] range. Clipping to 0-1. Eps: {eps:.5f}")
    else:
        min_val, max_val = 0.0, 255.0
        if eps < 1.0:
            print(f"Detected [0, 255] range but eps is small ({eps:.5f}). Scaling eps by 255.")
            arg_eps = eps
            eps = eps * np.sqrt(c * h * w) * 255
        print(f"Detected [0, 255] range. Clipping to 0-255. Eps: {eps:.2f}")


    # checkpoints - out, in, whole exp
    if len(y) == 1:
        resp_map[0] = resp_map[0] / np.max(resp_map[0])
        exp_mask = np.load(row['explanation_path']).astype(bool)
        if exp_mask.ndim == 3 and exp_mask.shape[2] == 3:
            exp_mask = exp_mask[:, :, 0]
        elif exp_mask.ndim == 3 and exp_mask.shape[0] == 3:
            exp_mask = exp_mask[0, :, :]
        bbox_mask = bbox_to_mask(row['bbox'], h, w)
        checkpoints = {
            "exp": exp_mask,
            "out": exp_mask & (1 - bbox_mask),
            "in": exp_mask & bbox_mask
        }
    else:
        assert exps is not None, "Explanations must be provided for multiple objects"
        assert type(exps) is dict, "Explanations must be provided as a dictionary"
        assert type(resp_map) is dict, "Responsibility Maps must be provided as a dictionary"

        # combine resp maps
        map = np.zeros((h, w), dtype=np.float32)
        for key, resp in resp_map.items():
            map = np.maximum(map, resp)
        resp_map = map
        # more than one
        exp_mask = np.zeros((h, w), dtype=bool)
        in_mask = np.zeros((h, w), dtype=bool)
        out_mask = np.zeros((h, w), dtype=bool)
        for key, exp in exps.items():
            if exp.ndim == 3 and exp.shape[2] == 3:
                exp = exp[:, :, 0].astype(bool)
            elif exp.ndim == 3 and exp.shape[0] == 3:
                exp = exp_mask[0, :, :].astype(bool)
            print(targets[key])
            bbox_mask = bbox_to_mask(targets[key], h, w)
            exp_mask = exp_mask | exp
            in_mask = in_mask | (exp & bbox_mask)
            out_mask = out_mask | (exp & (1 - bbox_mask))
        checkpoints = {
            "exp": exp_mask,
            "out": out_mask,
            "in": in_mask
        }

    x_best = np.copy(x)

    print(f"Initial perturbation norm: {compute_norm(x, x_best, norm_type='l2'):.5f}")
    print(f"Initial Prediction...")
    logits = model.predict(x_best[0].transpose(1, 2, 0))
    loss_min = model.loss(y, logits, loss_type=loss_type)
    print(f"Initial Loss: {loss_min[0]}")

    # check which mask is best to explore
    for name, mask in checkpoints.items():
        if not mask.any(): continue
        rm_mask = mask * resp_map[0]
        flat_rm = rm_mask.flatten()
        valid_indices = np.where(flat_rm > 0)[0]
        if len(valid_indices) == 0: continue

        k = max(1, int(0.3 * len(valid_indices))) # test top 30%
        top_k_indices = valid_indices[np.argsort(flat_rm[valid_indices])[::-1][:k]]
        delta = np.zeros_like(x).astype(np.float64)
        noise = np.random.randn(1, c, k)
        noise_norm = np.linalg.norm(noise)
        if noise_norm > 0:
            noise = (noise / noise_norm) * eps
        delta[:, :, top_k_indices // w, top_k_indices % w] += noise

        l2_norm = np.linalg.norm(delta)
        if l2_norm > eps:
            print(f"L2 norm of perturbation: {l2_norm:.5f}, clipping to {arg_eps:.5f}")
            delta = delta * (eps / l2_norm)
        x_new = np.clip(x + delta, min_val, max_val)
        logits = model.predict(x_new[0].transpose(1, 2, 0))
        loss_new = model.loss(y, logits, loss_type=loss_type)
        l2_norm = compute_norm(x, x_new, norm_type='l2')
        n_queries += 1
        if loss_new[0] < loss_min[0]:
            print(f"Initial mask {name} has better loss: {loss_new[0]:.5f} vs {loss_min[0]:.5f}")
            loss_min[0] = loss_new[0]
            x_best = x_new
            best_mask_name = name
            best_mask = mask

            if loss_min[0] <= 0.0:
                print("Attack Successful at initialization!")
                found = True
                metadata = {'n_queries': n_queries, 'found': found, 'time_taken': time.time() - time_start,
                            'loss_min': loss_min[0],
                            'eps': arg_eps, 'p_init': p_init, 'n_iters': n_iters, 'current_iter': 0,
                            'loss_type': loss_type,
                            'final_prediction': yolo_result_to_pred(logits, None, type="dict")}
                return x_best, metadata

    print(f"Best mask: {best_mask_name}, loss: {loss_min[0]:.5f}, Refining this mask...")

    rm_mask = best_mask * resp_map[0]
    flat_rm = rm_mask.flatten()
    active_indices = np.where(flat_rm > 0)[0]

    # rather than randomly pick next pixel choose from resp map
    probs = flat_rm[active_indices] / np.sum(flat_rm[active_indices])
    delta_best = (x_best - x).astype(np.float64)
    # 2. Main loop
    for i_iter in range(n_iters):
        p = p_selection(i_iter, n_iters, p_init)
        k = max(1, int(p * len(active_indices)))

        if k > len(active_indices): k = len(active_indices)
        idx = np.random.choice(active_indices, size=k, replace=False, p=probs)
        noise = np.random.randn(1, c, k).astype(np.float64)
        noise_step = eps * p
        noise_norm = np.linalg.norm(noise)
        if noise_norm > 0:
            noise = (noise / noise_norm) * noise_step
        delta = np.copy(delta_best)
        delta[:, :, idx // w, idx % w] += noise

        l2_norm = np.linalg.norm(delta)
        if l2_norm > eps:
            # print(f"L2 norm of perturbation: {l2_norm:.5f}, clipping to {arg_eps:.5f}")
            delta = delta * (eps / l2_norm)
        x_new = np.clip(x + delta, min_val, max_val)
        l2_norm = compute_norm(x, x_new, norm_type='l2')
        
        diff = np.abs(x_new - x_best).sum()
        if diff < 1e-5:
            continue

        logits = model.predict(x_new[0].transpose(1, 2, 0))
        loss_new = model.loss(y, logits, loss_type=loss_type)


        # print(f"Iter {i_iter}: Loss={loss_new[0]:.5f}, Norm={l2_norm:.7f}")
        n_queries += 1
        if loss_new[0] < loss_min[0] or loss_min[0] == 0.0 or loss_new[0] == 0.0:
            loss_min [0]= loss_new[0]
            x_best = x_new
            print(f"Iter {i_iter}: Loss improved to {loss_min[0]:.5f}")

            if loss_new[0] < 0.05 and loss_type == 'box_disappearing':
                found = True
                print("Attack Successful (Vanished)!")
                break
            if loss_type == 'box_creation' and loss_new[0] < 0.2:  # confident > 0.8
                found = True
                print("Attack Successful (Created)!")
                break

            if loss_type == 'margin_loss' and loss_new[0] <= 0.0:
                print("Attack Successful (Margin Loss)!")
                found = True
                break

            if loss_type == 'label_changing' and loss_new[0] <= 0.2:
                print("Attack Successful (Label Changing)!")
                found = True
                break

            # Logging every 100 iterations
        if i_iter % 100 == 0:
            time_total = time.time() - time_start
            print(f"Iter {i_iter}: Loss={loss_min[0]:.5f}, Time={time_total:.2f}s")
            for r in logits:
                print(f"Prediction: {r.boxes.xyxy} {r.boxes.conf} cls: {r.boxes.cls}")
            print(f"Ground Truth: {y}")

    x_best_pred = model.predict(x_best[0].transpose(1, 2, 0))
    x_best_pred = yolo_result_to_pred(x_best_pred, None, type="dict")
    metadata = {'n_queries': n_queries,
                'found': found, 'time_taken': time.time() - time_start,
                'eps': arg_eps, 'p_init': p_init, 'n_iters': n_iters, 'current_iter': i_iter,
                'loss_type': loss_type,
                'loss_min': loss_min[0], 'final_prediction': x_best_pred}

    return x_best, metadata
