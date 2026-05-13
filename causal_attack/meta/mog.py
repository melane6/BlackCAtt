"""
Mixture of Gaussians - Loss version - optimise for l0
"""
import time

import numpy as np
import torch

from causal_attack.extraction import topk_peaks, gaussian_blob
from causal_attack.metrics import bbox_to_mask
from causal_attack.model import yolo_result_to_pred
from scripts.util import compute_norm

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

def mog_attack(model,  x, y, corr_classified, eps, n_iters, p_init, targeted, loss_type, resp_map, row: dict, exps = None, targets = None):
    np.random.seed(0)
    torch.manual_seed(0)
    found = False
    n_queries = 0
    time_start = time.time()

    # 1. Setup & Initialization
    assert x.ndim == 4, f"Expected x to be (B, C, H, W), got {x.shape}"
    assert x.shape[1] == 3, f"Expected x to have 3 channels, got {x.shape[1]}"
    c, h, w = x.shape[1:]
    n_pixels = h * w
    arg_eps = eps
    eps = int(eps * n_pixels) if eps < 1.0 else eps
    max_val = 1.0 if x.max() <= 1.0 else 255.0
    print(f"Detected [0, {max_val}] range. Clipping to 0-{max_val}. Eps: {eps:.5f}")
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
    best_mask_name = ""
    logits = model.predict(x_best[0].transpose(1, 2, 0))
    loss_min = model.loss(y, logits, loss_type=loss_type)
    print(f"Initial Loss: {loss_min[0]:.5f}")

    topk = max(10, eps // 100)
    sigma = max(10, w // 100)
    min_dist = max(10, w // 100)

    tracks = {}

    for mask_name, mask in checkpoints.items():
        if not mask.any(): continue
        x_best = np.copy(x)
        masked_resp = resp_map[0] * mask
        peaks = topk_peaks(masked_resp, k=topk, min_dist=min_dist)
        if len(peaks) == 0: continue

        mixture = np.zeros((h, w), dtype=np.float32)
        for (py, px) in peaks:
            amp = float(masked_resp[py, px])
            s = max(1.0, sigma * (1.0 + 0.2 * (1 - amp)))
            mixture += amp * gaussian_blob(h, w, py, px, s)

        if mixture.max() > 0: mixture /= mixture.max()

        flat_mog = mixture.flatten()
        valid_indices = np.where(flat_mog > 0.0)[0]

        if len(valid_indices) > eps:
            probs = flat_mog[valid_indices]
            probs = probs / np.sum(probs)

            p_idx = np.random.choice(len(valid_indices), size=eps, replace=False, p=probs)
            mask_b = np.zeros(len(valid_indices), dtype=bool)
            mask_b[p_idx] = True

            rand_clr = np.random.uniform(0, max_val, size=(eps, c))
            x_best[0, :, valid_indices[mask_b] // w, valid_indices[mask_b] % w] = rand_clr
        else:
            print(f"Have to mutate only {len(valid_indices)} pixels, which is less than eps: {eps}")
            probs = flat_mog / np.sum(flat_mog)
            p_idx = np.random.choice(len(flat_mog), size=valid_indices, replace=False, p=probs)
            mask_b = np.zeros(len(flat_mog), dtype=bool)
            mask_b[p_idx] = True

            rand_clr = np.random.uniform(0, max_val, size=(len(valid_indices), c))
            x_best[0, :, valid_indices[mask_b] // w, valid_indices[mask_b] % w] = rand_clr
        print(f"Len of valid indices: {len(valid_indices)}, Mask: {mask_name} Len of p: {len(valid_indices[p_idx])}")

        tracks[mask_name] = {
            'b_all' : valid_indices[mask_b],
            'be_all' : valid_indices[~mask_b],
            'flat_mog' : flat_mog,
            'probs' : probs,
            'valid_indices' : valid_indices,
            "x_best" : x_best
        }
        logits = model.predict(x_best[0].transpose(1, 2, 0))
        loss_new = model.loss(y, logits, loss_type=loss_type)
        print(f"Loss: {loss_min[0]:.5f}, L0: {compute_norm(x, x_best, norm_type='l0')}, Mask: {mask_name}")
        n_queries += 1

        if loss_new[0] < loss_min[0]:
            loss_min[0] = loss_new[0]
            print(f"Loss: {loss_min[0]:.5f}, L0: {compute_norm(x, x_best, norm_type='l0')}, Mask: {mask_name}")
            tracks[mask_name]['x_best'] = np.copy(x_best)
            x_best = np.copy(x_best)
            best_mask_name = mask_name
            print(f"Mask {mask_name}: Loss improved to {loss_min[0]:.5f}")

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

    for it in range(n_iters):
        if found: break
        if n_queries >= n_iters: break
        for mask_name, track in tracks.items():
            eps_it = min(int(p_selection(p_init, it, n_iters) * eps), eps)
            print(f"Iter {it}: Selected {eps_it} pixels from MoG")
            x_curr = tracks[mask_name]['x_best']
            b_all = track['b_all']
            be_all = track['be_all']
            flat_mog = track['flat_mog']
            probs = track['probs']
            valid_indices = track['valid_indices']
            x_new = np.copy(x_curr)

            # from b_all randomly revert some pixels to original and from be_all randomly perturb some pixels
            ind_p = torch.randperm(int(eps))[:eps_it]
            ind_np = torch.randperm(len(be_all) - int(eps))[:eps_it]

            p_set = b_all[ind_p]
            np_set = be_all[ind_np]
            x_new[0, :, p_set // w, p_set % w] = x[0, :, p_set // w, p_set % w]
            if eps_it > eps:
                rand = (torch.rand([int(eps_it), int(c)]) > 0.5).float() * max_val
                x_new[0, :, np_set // w, np_set % w] = rand
            else:
                old_clr = x_new[0, :, np_set // w, np_set % w]
                new_clr = np.copy(old_clr)
                while (new_clr == old_clr).all():
                    new_clr = (torch.rand([1, int(c)]) > 0.5).float() * max_val

                x_new[0, :, np_set // w, np_set % w] = new_clr

            logits = model.predict(x_new[0].transpose(1, 2, 0))
            loss_new = model.loss(y, logits, loss_type=loss_type)
            n_queries += 1
            if loss_new[0] < loss_min[0]:
                loss_min[0] = loss_new[0]
                print(f"Loss: {loss_min[0]:.5f}, L0: {compute_norm(x, x_new, norm_type='l0')}, Mask: {mask_name}")
                tracks[mask_name]['x_best'] = np.copy(x_new)
                temp = b_all[ind_p]
                b_all[ind_p] = be_all[ind_np]
                be_all[ind_np] = temp

                tracks[mask_name]['b_all'] = b_all
                tracks[mask_name]['be_all'] = be_all
                x_best = np.copy(x_new)
                best_mask_name = mask_name
                print(f"Iter {it} Mask {mask_name}: Loss improved to {loss_min[0]:.5f}")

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


    x_best_pred = model.predict(x_best[0].transpose(1, 2, 0))
    x_best_pred = yolo_result_to_pred(x_best_pred, None, type="dict")
    metadata = {'n_queries': n_queries, 'found': found, 'time_taken': time.time() - time_start,
                'loss_min': loss_min[0],
                'eps': arg_eps, 'p_init': p_init, 'n_iters': n_iters, 'current_iter': it,
                'loss_type': loss_type, 'final_prediction': x_best_pred, 'best_mask': best_mask_name}

    return x_best, metadata

