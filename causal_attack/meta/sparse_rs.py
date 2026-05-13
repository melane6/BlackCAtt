import time
from typing import List
import cv2
import numpy as np
import torch

from causal_attack.model import yolo_result_to_pred


def p_selection(p_init, it, n_iters):
    """Select the p value for the current iteration."""
    if 0 < it <= 50:
        p = p_init / 2
    elif 50 < it <= 200:
        p = p_init / 4
    elif 200 < it <= 500:
        p = p_init / 5
    elif 500 < it <= 1000:
        p = p_init / 6
    elif 1000 < it <= 2000:
        p = p_init / 8
    elif 2000 < it <= 4000:
        p = p_init / 10
    elif 4000 < it <= 6000:
        p = p_init / 12
    elif 6000 < it <= 8000:
        p = p_init / 15
    elif 8000 < it:
        p = p_init / 20
    else:
        p = p_init
    return p


def sparse_rs_attack(model, x, y, corr_classified, eps, n_iters, p_init, targeted, loss_type, resp_map: List[str] = None
                     , row: dict=None, exps = None, targets = None):
    np.random.seed(0)
    torch.manual_seed(0)
    n_queries = 0
    time_start = time.time()
    found = False
    arg_eps = eps
    with torch.no_grad():
        c, h, w = x.shape[1:]
        n_pixels = h * w

        if x.max() <= 1.0:
            min_val, max_val = 0.0, 1.0
            # this is l0 so you want this as percentage of the image
            eps = int(eps * n_pixels)
            print(f"Detected [0, 1] range. Clipping to 0-1. Eps: {eps:.5f}")
        else:
            min_val, max_val = 0.0, 255.0
            if eps < 1.0:
                print(f"Detected [0, 255] range but eps is small ({eps:.5f}). Scaling eps by 255.")
                eps = int(eps * n_pixels)
            print(f"Detected [0, 255] range. Clipping to 0-255. Eps: {eps:.2f}")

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

            else:
                resp_map[0] = resp_map[0] / np.max(resp_map[0])
                exp_mask = np.load(row['explanation_path']).astype(bool)
                if exp_mask.ndim == 3 and exp_mask.shape[2] == 3:
                    exp_mask = exp_mask[:, :, 0]
                elif exp_mask.ndim == 3 and exp_mask.shape[0] == 3:
                    exp_mask = exp_mask[0, :, :]

            # make all masks the same as x.shape exp_mask (h, w) -> (1, c, h, w)
            # exp_mask = np.repeat(exp_mask[np.newaxis, ...], c, axis=0)[np.newaxis, ...]
            print(f"exp_mask.shape: {exp_mask.shape}")

            valid_indices = torch.nonzero(torch.tensor(exp_mask.flatten())).squeeze(1)
            n_valid_pixels = len(valid_indices)
            print(f"Mask applied: {n_valid_pixels} valid pixels out of {n_pixels}")

            if n_valid_pixels < eps:
                print(f"Mask too small ({n_valid_pixels} < {eps}). Dilating mask...")
                mask_uint8 = exp_mask.astype(np.uint8)
                kernel = np.ones((3, 3), np.uint8)
                target_size = min(int(eps * 1.5), n_pixels)
                while np.sum(mask_uint8) < target_size:
                    mask_uint8 = cv2.dilate(mask_uint8, kernel, iterations=1)

                exp_mask = mask_uint8 > 0
                valid_indices = torch.nonzero(torch.tensor(exp_mask.flatten())).view(-1)
                n_valid_pixels = len(valid_indices)

            ind_all = valid_indices[torch.randperm(n_valid_pixels)]
            n_search_space = n_valid_pixels

        else:
            ind_all = torch.randperm(n_pixels)
            n_search_space = n_pixels
        x_best = np.copy(x)
        print(f"Shape: {x_best.shape}")
        b_all = torch.zeros([1, int(eps)]).long()
        be_all = torch.zeros([1, n_search_space - int(eps)]).long()
        ind_p = ind_all[:int(eps)]
        ind_np = ind_all[int(eps):]

        rand_clr = (torch.rand([int(eps), int(c)]) > 0.5).float() * max_val
        x_best[0, :, ind_p // w, ind_p % w] = rand_clr

        b_all[0] = ind_p
        be_all[0] = ind_np
        
        logits = model.predict(x_best[0].transpose(1, 2, 0))
        loss_min = model.loss(y, logits, loss_type=loss_type)
        print(f"Initial Loss: {loss_min[0]:.5f}")
        if loss_min[0] <= 0.0:
            print("Attack Successful at initialization!")
            found = True
            metadata = {'n_queries': n_queries, 'found': found, 'time_taken': time.time() - time_start,
                        'loss_min': loss_min[0],
                        'eps': arg_eps, 'p_init': p_init, 'n_iters': n_iters, 'current_iter': 0, 'loss_type': loss_type,
                        'final_prediction': yolo_result_to_pred(logits, None, type="dict")}
            return x_best, metadata

        for it in range(n_iters):
            x_new = np.copy(x_best)
            eps_it = max(int(p_selection(p_init, it, n_iters) * eps), 1)
            available_clean_pixels = n_search_space - int(eps)
            eps_it = min(eps_it, available_clean_pixels) 
            
            if eps_it <= 0:
                print("Warning: No room to swap pixels. Breaking loop.")
                break
            ind_p = torch.randperm(int(eps))[:eps_it]
            ind_np =  torch.randperm(n_search_space - int(eps))[:eps_it]
            p_set = b_all[0, ind_p]
            np_set = be_all[0, ind_np]
            x_new[0, :, p_set // w, p_set % w] = x[0, :, p_set // w, p_set % w]
            if eps_it > 1:
                rand = (torch.rand([int(eps_it),int(c)]) > 0.5).float() * max_val
                x_new[0, :, np_set // w, np_set % w] = rand
            else:
                old_clr = x_new[0, :, np_set // w, np_set % w]
                new_clr = np.copy(old_clr)
                while (new_clr == old_clr).all():
                    new_clr = (torch.rand([1, int(c)]) > 0.5).float() * max_val

                x_new[0, :, np_set // w, np_set % w] = new_clr

            diff = np.abs(x_new - x_best).sum()
            if diff < 1e-5:
                continue
            logits = model.predict(x_new[0].transpose(1, 2, 0))
            loss_new = model.loss(y, logits, loss_type=loss_type)
            n_queries += 1

            if loss_new[0] < loss_min[0]:
                temp = b_all[0, ind_p].clone()
                b_all[0, ind_p] = be_all[0, ind_np]
                be_all[0, ind_np] = temp
                loss_min = loss_new
                x_best = np.copy(x_new)
                print(f"Iter {it}: Loss improved to {loss_min[0]:.5f}")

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

            if it % 100 == 0:
                time_total = time.time() - time_start
                print(f"Iter {it}: Loss={loss_min[0]:.5f}, Time={time_total:.2f}s")
                for r in logits:
                    print(f"Prediction: {r.boxes.xyxy} {r.boxes.conf} cls: {r.boxes.cls}")
                print(f"Ground Truth: {y}")
    x_best_pred = model.predict(x_best[0].transpose(1, 2, 0))
    x_best_pred = yolo_result_to_pred(x_best_pred, None, type="dict")
    metadata = {'n_queries': n_queries, 'found': found, 'time_taken': time.time() - time_start,
                'loss_min': loss_min[0],
                'eps': arg_eps, 'p_init': p_init, 'n_iters': n_iters, 'current_iter': it,
                'loss_type': loss_type,'final_prediction': x_best_pred}

    return x_best, metadata
