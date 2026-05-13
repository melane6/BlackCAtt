import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from causal_attack.metrics import compute_lpips
from scripts.util import compute_norm

import torch as tt

from causal_attack.art import Baselines
from causal_attack.extraction import ExtractionType
from causal_attack.model import load_model, yolo_result_to_pred, ModelType
from causal_attack.square_attack.utils import get_resp_map


def visualize_attack(x_orig, x_adv, model, target_y):
    """
    x_orig: (H, W, C) numpy 0-255
    x_adv:  (H, W, C) numpy 0-255
    """
    noise = x_adv.astype(np.float32) - x_orig.astype(np.float32)
    noise_visible = np.abs(noise)
    if noise_visible.max() > 0:
        noise_visible = (noise_visible / noise_visible.max() * 255).astype(np.uint8)

    # x_orig_tensor = tt.tensor(np.transpose(x_orig, (2, 0, 1)), dtype=tt.float32).unsqueeze(0)
    # x_adv_tensor = tt.tensor(np.transpose(x_adv, (2, 0, 1)), dtype=tt.float32).unsqueeze(0)
    # print(f"shape: {x_orig_tensor.shape}, {x_adv_tensor.shape}")
    res_orig = model.predict(x_orig)
    res_adv = model.predict(x_adv)
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    #
    # _, raw_pred_ori = model.model(x_orig_tensor)
    # _, raw_pred_adv = model.model(x_adv_tensor)
    #
    # logits = raw_pred_ori['scores']
    # probs = logits.sigmoid()
    # class_max_scores, _ = tt.max(probs[0], dim=1)
    # top5_scores, top5_indices = tt.topk(class_max_scores, 5)
    #
    # for i in range(5):
    #     class_id = top5_indices[i].item()
    #     score = top5_scores[i].item()
    #     print(f"Top {i + 1}: Class ID {class_id} (Score: {score:.4f})")
    #
    # logits = raw_pred_adv['scores']
    # probs = logits.sigmoid()
    # class_max_scores, _ = tt.max(probs[0], dim=1)
    # top5_scores, top5_indices = tt.topk(class_max_scores, 5)
    #
    # for i in range(5):
    #     class_id = top5_indices[i].item()
    #     score = top5_scores[i].item()
    #     print(f"Top {i + 1}: Class ID {class_id} (Score: {score:.4f})")
    #
    #
    res_orig = yolo_result_to_pred(res_orig, None, type="dict")
    res_adv = yolo_result_to_pred(res_adv, None, type="dict")
    print(f"Original predictions: {res_orig}")
    print(f"Adversarial predictions: {res_adv}")

    axes[0].imshow(x_orig)
    axes[0].set_title(f"Original\nPreds: {res_orig} objects")
    axes[0].axis('off')

    axes[1].imshow(noise_visible)
    axes[1].set_title("Amplified Perturbation\n(Where the attack hit)")
    axes[1].axis('off')

    # scale x_adv
    x_adv = x_adv / x_adv.max()
    axes[2].imshow(x_adv.astype(np.uint8))
    axes[2].set_title(f"Adversarial\nPreds: {res_adv} objects")
    axes[2].axis('off')

    plt.tight_layout()
    # plt.show()

def process_image(id: int, processed_images: set[str], args, folder_to_save: str, results_analysis_pd,
                  with_exp: bool = True, no_exp: bool = True):
    print(f"Processing image {id}")
    image = results_analysis_pd.iloc[id]['image'].split("/")[-1]
    print(results_analysis_pd.iloc[id]['image'])
    row = results_analysis_pd.iloc[id].to_dict()
    image_path = args.dataset_path + image
    image_name = os.path.basename(image_path)

    # check if image exists in intermediate results
    if image_name in processed_images:
        print(f"Image {image_name} already processed, skipping...")
        return None, None

    img = Image.open(image_path).convert("RGB")
    img_np = np.asarray([img])

    targets = row['target'].strip('[]').split(",")
    print(targets)

    baseline = Baselines(args.baseline)
    model = load_model(args.model)
    if len(targets) > 1:
        resp_maps, exps, row = get_resp_map(f"test-out/", image_name)  # todo change this to the actual path
        baseline.exp = exps
        print(row.keys())
        bbox = row['bbox'].strip("[]").split("],[")
        print(len(bbox))
        targets = {}
        for i, key in enumerate(resp_maps.keys()):
            targets[key] = bbox[i]
        baseline.targets = targets
    else:
        resp_maps = np.load(row['responsibility_path'])

    baseline.setup(model=model, model_name=args.model, target_bbox=row["bbox"], resp_map=resp_maps, row=row)
    loss_type = args.attack_type

    print(f"Image shape: {img_np.shape}")
    with_exp_row = None
    no_exp_row = None
    if with_exp:
        print(f"Attacking with explanation...")
        adv_img_with_exp, metadata_with_exp = baseline.attack(img_np, None, target=None, use_responsibility=True, loss_type=loss_type, epsilon=args.eps)

        if adv_img_with_exp is None:
            print(f"Image {image_name} failed to be attacked.")
            return None, None

        adv_img_with_exp = np.transpose(adv_img_with_exp, (0, 2, 3, 1))
        img_with_exp = Image.fromarray(adv_img_with_exp[0].astype(np.uint8)).convert("RGB")
        img_with_exp.save(f"{folder_to_save}/square_attack_{image_name}_with_exp.png")

        with_exp_row = {
            "image": image_name,
            "adv_img": f"{folder_to_save}/square_attack_{image_name}_with_exp.png",
            "l0 norm": compute_norm(img_np[0], adv_img_with_exp[0], norm_type='l0'),
            "l1 norm": compute_norm(img_np[0], adv_img_with_exp[0], norm_type='l1'),
            "l2 norm": compute_norm(img_np[0], adv_img_with_exp[0], norm_type='l2'),
            # "ssim": ssim_compute(img_np[0], image_adv[0]),
            "lpips": compute_lpips(img_np[0], adv_img_with_exp[0]),
            "used_explanation": True,
            "loss_type": loss_type,
            "num_queries": metadata_with_exp['n_queries'],
            "successful": metadata_with_exp['found'],
            "time_taken": metadata_with_exp['time_taken'],
            "eps": metadata_with_exp['eps'],
            "p_init": metadata_with_exp['p_init'],
            "max_iters": metadata_with_exp['n_iters'],
            "current_iter": metadata_with_exp['current_iter'],
            "loss_min": metadata_with_exp['loss_min'],
            "final_pred": metadata_with_exp['final_prediction'],
        }

        print(
            f"This is the adversarial image with explanation, number of queries: {metadata_with_exp['n_queries']}, found: {metadata_with_exp['found']}")
        print(np.amax(np.abs(img_np[0] - adv_img_with_exp[0])))

        print(f"L2 Norm: {compute_norm(img_np[0], adv_img_with_exp[0], norm_type='l2')}")
        print(f"L0 NORM: {compute_norm(img_np[0], adv_img_with_exp[0], norm_type='l0')}")
        print(f"LPIPS {compute_lpips(img_np[0], adv_img_with_exp[0])}")

    if no_exp:
        adv_img_no_exp, metadata_no_exp = baseline.attack(img_np, None, target=None, use_responsibility=False, loss_type=loss_type, epsilon=args.eps)

        if adv_img_no_exp is None:
            print(f"Image {image_name} failed to be attacked.")
            return None, None
        adv_img_no_exp = np.transpose(adv_img_no_exp, (0, 2, 3, 1))
        img_no_exp = Image.fromarray(adv_img_no_exp[0].astype(np.uint8)).convert("RGB")
        img_no_exp.save(f"{folder_to_save}/square_attack_{image_name}_no_exp.png")
        
        no_exp_row = {
            "image": image_name,
            "adv_img": f"{folder_to_save}/square_attack_{image_name}_no_exp.png",
            "l0 norm": compute_norm(img_np[0], adv_img_no_exp[0], norm_type='l0'),
            "l1 norm": compute_norm(img_np[0], adv_img_no_exp[0], norm_type='l1'),
            "l2 norm": compute_norm(img_np[0], adv_img_no_exp[0], norm_type='l2'),
            # "ssim": ssim_compute(img_np[0], image_adv[0]),
            "lpips": compute_lpips(img_np[0], adv_img_no_exp[0]),
            "used_explanation": False,
            "loss_type": loss_type,
            "num_queries": metadata_no_exp['n_queries'],
            "successful": metadata_no_exp['found'],
            "time_taken": metadata_no_exp['time_taken'],
            "eps": metadata_no_exp['eps'],
            "p_init": metadata_no_exp['p_init'],
            "max_iters": metadata_no_exp['n_iters'],
            "current_iter": metadata_no_exp['current_iter'],
            "loss_min": metadata_no_exp['loss_min'],
            "final_pred": metadata_no_exp['final_prediction'],
        }
        print(f"This is the adversarial image without explanation, number of queries: {metadata_no_exp['n_queries']}, found: {metadata_no_exp['found']}")
        print(np.amax(np.abs(img_np[0] - adv_img_no_exp[0])))
        print(f"L2 Norm: {compute_norm(img_np[0], adv_img_no_exp[0], norm_type='l2')}")
        print(f"L0 NORM: {compute_norm(img_np[0], adv_img_no_exp[0], norm_type='l0')}")
        print(f"LPIPS {compute_lpips(img_np[0], adv_img_no_exp[0])}")



    del model
    del baseline
    tt.cuda.empty_cache()
    return with_exp_row, no_exp_row

if __name__ == "__main__":
    multiprocessing.set_start_method('spawn', force=True)
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="coco", help="name of the dataset")
    p.add_argument("--dataset_path", default="/mnt/data/Documents/coco/test2017/", help="path to the dataset")
    p.add_argument("--model", default="yolo", help=f"name of the model to attack, options: yolo, rf-detr etc.")
    p.add_argument("--num_images", default=200, type=int)
    p.add_argument("--baseline", default="square", help=f"name of the baseline, options: square, greedy, mixture_of_gaussian, saliency etc.")
    p.add_argument("--attack_type", default="box_disappearing", help=f"type of the attack, options: box_disappearing, box_creation, margin_loss, label_changing")
    p.add_argument("--use_exp", default=True, type=bool)
    p.add_argument("--output_folder", default=None)
    p.add_argument("--seed", default=0, type=int)
    p.add_argument("--eps", default=0.05, type=float)
    p.add_argument("--max_iters", default=3500, type=int)
    p.add_argument("--batch_size", default=16, type=int)
    p.add_argument("--results", default=None)
    p.add_argument("--num_workers", default=8, type=int)
    p.add_argument("--with_exp", default=True, type=bool)
    p.add_argument("--no_exp", default=True, type=bool)

    args = p.parse_args()
    if args.baseline in ["greedy", "mixture_of_gaussian", "saliency"]:
        # for these baselines we only do attack with explanation since they are not designed to work without explanation
        args.no_exp = False


    np.random.seed(args.seed)
    results_analysis_path = f"attack_{args.dataset}_{args.model}/results_analysis.csv" if args.results is None else args.results
    results_analysis_pd = pd.read_csv(results_analysis_path)
    ids = np.random.choice(len(results_analysis_pd), args.num_images, replace=False)

    results_no_exp: list[dict] = []
    results_with_exp: list[dict] = []

    folder_to_save = args.output_folder if args.output_folder is not None else f"{args.baseline}_{args.model}_{args.dataset}_results"
    # check folder exists
    if not os.path.exists(folder_to_save):
        os.makedirs(folder_to_save, exist_ok=True)

    # load intermediate csv if exists
    intermediate_csv = f"{folder_to_save}/intermediate_results.csv"
    if os.path.exists(intermediate_csv):
        intermediate_df = pd.read_csv(intermediate_csv)
        results_with_exp = intermediate_df[intermediate_df['used_explanation'] == True].to_dict('records')
        results_no_exp = intermediate_df[intermediate_df['used_explanation'] == False].to_dict('records')
        print(f"Loaded intermediate results: {len(results_with_exp)} with explanation, {len(results_no_exp)} without explanation")
    
    processed_images = set([row['image'] for row in results_with_exp])
    ids = [id for id in ids if results_analysis_pd.iloc[id]['image'].split("/")[-1] not in processed_images]
    print(f"Number of images to process: {len(ids)}")

    with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
        future_to_id = {
            executor.submit(process_image, id, processed_images, args, folder_to_save, results_analysis_pd, args.with_exp, args.no_exp): id for id in ids
        }

        for i, future in enumerate(tqdm(as_completed(future_to_id), total=len(ids)), 1):
            img_id = future_to_id[future]  

            try:
                result = future.result()
                if isinstance(result, Exception):
                    print(f"Error processing image with id {img_id}: {result}")
                    continue

                with_exp, no_exp = result
                if with_exp is None and no_exp is None:
                    print("RETURNED NOTHING")
                    continue

                results_with_exp.append(with_exp)
                print(f"Saved {i}")
                if no_exp is not None:
                    results_no_exp.append(no_exp)
                    print(f"Saved {i}")

                if i % 3 == 0:
                    print(f"Processed {i} images.")
                    if no_exp is not None:
                        temp = pd.DataFrame(results_with_exp + results_no_exp)
                    else:
                        temp = pd.DataFrame(results_with_exp)
                    temp.to_csv(f"{folder_to_save}/intermediate_results.csv", index=False)
            except Exception as e:
                print(f"Error processing image with id {ids[i - 1]}: {e}")  

    if args.no_exp:
        square_attack_results_no_exp = pd.DataFrame(results_no_exp)
        print(
            f"Average Successful Attack's L2 norm without explanation: {square_attack_results_no_exp[square_attack_results_no_exp['successful'] == True]['l2 norm'].mean()}")
        print(
            f"Average Successful Attack's L0 norm without explanation: {square_attack_results_no_exp[square_attack_results_no_exp['successful'] == True]['l0 norm'].mean()}")
        print(
            f"Average Successful Attack's LPIPS without explanation: {square_attack_results_no_exp[square_attack_results_no_exp['successful'] == True]['lpips'].mean()}")

        print(f"General Average L2 norm without explanation: {square_attack_results_no_exp['l2 norm'].mean()}")
        print(f"General Average L0 norm without explanation: {square_attack_results_no_exp['l0 norm'].mean()}")
        print(f"General Average LPIPS without explanation: {square_attack_results_no_exp['lpips'].mean()}")

    if args.with_exp:
        square_attack_results_with_exp = pd.DataFrame(results_with_exp)
        square_attack_results_with_exp.to_csv(f"{folder_to_save}/square_attack_results_with_exp.csv", index=False)

        print(f"Average Successful Attack's L2 norm with explanation: {square_attack_results_with_exp[square_attack_results_with_exp['successful'] == True]['l2 norm'].mean()}")
        print(f"Average Successful Attack's L0 norm with explanation: {square_attack_results_with_exp[square_attack_results_with_exp['successful'] == True]['l0 norm'].mean()}")
        print(f"Average Successful Attack's LPIPS with explanation: {square_attack_results_with_exp[square_attack_results_with_exp['successful'] == True]['lpips'].mean()}")

        print(f"General Average L2 norm with explanation: {square_attack_results_with_exp['l2 norm'].mean()}")
        print(f"General Average L0 norm with explanation: {square_attack_results_with_exp['l0 norm'].mean()}")
        print(f"General Average LPIPS with explanation: {square_attack_results_with_exp['lpips'].mean()}")


    square_attack_results_full = pd.DataFrame(results_no_exp + results_with_exp)
    square_attack_results_full.to_csv(f"{folder_to_save}/square_attack_results_full.csv", index=False)


