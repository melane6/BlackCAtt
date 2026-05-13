# scripts/run_pipeline.py
import argparse
import os
import pandas as pd
from pathlib import Path
import logging
import threading
from tqdm import tqdm
import torch

from concurrent.futures import ThreadPoolExecutor, as_completed
from causal_attack.data import write_metadata, save_predictions_info
from causal_attack.extraction import extraction
from causal_attack.model import load_model, run_model
from causal_attack.rex_runner import run_rex_on_image, drise_runner
from causal_attack.analysis import analyse_rex_dump
from causal_attack.visualise import attack_distribution, distribution_overlap, attack_overlap_analysis

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-path", default="tests/test_data/imgs")
    p.add_argument("--model", default="yolo")
    p.add_argument("--weights", default=None)

    # Options for running ReX and analysis
    p.add_argument("--run-rex", action="store_true")
    p.add_argument("--rex-output", default="results")
    p.add_argument("--rex-script", default="yolo.py")
    p.add_argument("--analyse", action="store_true")
    p.add_argument("--visualise", action="store_true")
    p.add_argument("--run-dataset-info", action="store_true") # if true, will run model on dataset to create predictions_info.csv
    p.add_argument("--dataset-info", default=None, help="Path to existing predictions_info.csv to use instead of running model")
    p.add_argument("--rex-config", default=None, help="Path to ReX config file (not used currently)")

    # Config options for attacks and extraction
    p.add_argument("--run-attacks", action="store_true", help="(Not implemented) Whether to run attacks on images with multiple predictions")
    p.add_argument("--attack-method", default="blur", help="(Not implemented) Attack method to use: blur, noise, shift, pixel_value, noise_blur_pixel_value")
    p.add_argument("--extract-method", default="threshold", help="(Not implemented) Method to extract mutant with No Bounding Box: noise, noise_targeted, greedy_rex, greedy_rise, greedy_shap, mog_rex")
    p.add_argument("--output-dir", default=".", help="Directory to save results")
    p.add_argument("--run-drise", action="store_true", help="(Not implemented) Whether to run DRISE on image")

    # Filter Dataset Options
    p.add_argument("--split", default="val", help="(Not used currently) Dataset split to use")
    p.add_argument("--split-index", type=int, default=0, help="(Not used currently) Index of split to use if dataset is split into multiple parts")
    p.add_argument("--num-images", type=int, default=None, help="(Not used currently) Number of images to process from dataset")
    p.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    p.add_argument("--max-workers", type=int, default=None, help="Maximum number of parallel workers for ReX and attacks")
    return p.parse_args()

def main():
    args = parse_args()
    MAX_WORKERS = os.cpu_count() if args.max_workers is None else args.max_workers
    try:
        torch.backends.cudnn.benchmark  = True
        if hasattr(torch.cuda, "set_per_process_memory_fraction"):
            frac = float(os.environ.get("CUDA_MEM_FRACTION", "0.85"))
            if torch.cuda.is_available():
                torch.cuda.set_per_process_memory_fraction(frac, 0)
    except Exception:
        pass

    if 'OMP_NUM_THREADS' in os.environ:
        try:
            os.environ['OMP_NUM_THREADS'] = str(MAX_WORKERS)
            os.environ['MKL_NUM_THREADS'] = str(MAX_WORKERS)
        except Exception:
            pass

    logging.basicConfig(level=logging.INFO)
    dataset = Path(args.dataset_path)
    write_metadata(dataset)

    model = load_model(args.model, args.weights)
    if args.dataset_info:
        rows = pd.read_csv(args.dataset_info).to_dict(orient='records')
        # if absolute paths make sure they are relative to dataset
        for row in rows:
            if row['image'].startswith('/'):
                row['image'] = os.path.relpath(row['image'], dataset)
        logging.info(f"Loaded {len(rows)} rows from {args.dataset_info}")
    elif not args.run_dataset_info:
        logging.info("Skipping model predictions on dataset as --run-dataset-info not set and --dataset-info not provided")
        exit(0)
    else:
        rows = []
        for img in tqdm(sorted(dataset.iterdir()), desc="Running model on dataset"):
            if img.suffix.lower() not in {".jpg", ".png", ".jpeg"}: continue
            preds = run_model(model, args.model, str(img))
            rows.append({
                "image": img.name,
                "num_predictions": len(preds),
                "prediction_classes": [p.classification for p in preds],
                "prediction_confidences": [p.confidence for p in preds],
                "bounding_boxes": [p.bounding_box if p.bounding_box is not None else None for p in preds]
            })
            if len(rows) % 1000 == 0:
                save_predictions_info(dataset, rows, args.model)
        save_predictions_info(dataset, rows, args.model)
        logging.info(f"Saved predictions info to {args.rex_output}")

    # filter rows based on split, split_index, num_images
    if args.num_images is not None and not args.run_attacks:
        logging.info(f"Limiting to first {args.num_images} images")
        rows = rows[:args.num_images]

    if args.split != "val" or args.split_index != 0:
        logging.warning(
            f"Currently --split {args.split}, --split-index {args.split_index}, and --num-images {args.num_images} are set.")
        total_images = len(rows)
        logging.info(f"Total images in dataset: {total_images}")
        # check if split is valid
        if int(args.split_index) < 0:
            logging.error(f"Invalid --split-index {args.split_index}, must be >= 0")
            exit(1)
        if int(args.split_index) > 0 and int(args.split) == 1:
            logging.error(f"Invalid --split-index {args.split_index} with --split {args.split}, must be 0")
            exit(1)

        # now do the split
        if int(args.split) == 1:
            rows = rows
        else:
            split_size = total_images // int(args.split)
            start = int(args.split_index) * split_size
            end = start + split_size if int(args.split_index) < int(args.split) - 1 else total_images
            rows = rows[start:end]
        logging.info(
            f"Using split {int(args.split)} index {int(args.split_index)}, processing images {start} to {end} out of {total_images}")
        if args.num_images is not None and args.num_images < total_images:
            rows = rows[:args.num_images]


    if args.run_rex:
        tasks = []
        out_dir = Path(args.rex_output) / "dumps"
        logging.info(f"Running rex on {args.rex_script}, saving to {out_dir}")
        for r in rows:
            # skip if already exists
            dump_path = out_dir / f"{Path(r['image']).stem}_exp.png"
            if dump_path.exists():
                logging.info(f"Skipping {r['image']} as output already exists at {dump_path}")
                continue
            if r["num_predictions"] == 0:
                logging.info(f"Skipping {r['image']} as model made no predictions")
                continue
            elif r["num_predictions"] == 1:
                img_path = str(dataset / r["image"])
                if 'NONE' in eval(r["prediction_classes"]):
                    logging.info(f"Skipping {r['image']} as model predicted NONE")
                else:
                    tasks.append(img_path)
            else:
                logging.warning(f"Skipping {r['image']} as model made multiple predictions ({r['num_predictions']})")

        if not tasks:
            logging.info("No images to run ReX on.")

        logging.info(f"Submitting {len(tasks)} ReX tasks with max_workers={MAX_WORKERS}")
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            future_to_img = {ex.submit(
                run_rex_on_image,
                img_path,
                str(out_dir),
                args.rex_script,
                None,
                True,
                args.rex_config
            ): img_path for img_path in tasks}

            for fut in as_completed(future_to_img):
                img = future_to_img[fut]
                try:
                    result = fut.result()  # run_rex_on_image may return the dump path or None
                    logging.info("ReX finished for %s -> %s", img, result)
                except Exception:
                    logging.exception("ReX failed for %s", img)

    if args.run_drise:
        tasks = []
        out_dir = Path(args.output_dir) / "DRISE"
        for r in rows:
            # skip if already exists
            dump_path = out_dir / f"{Path(r['image']).stem}_saliency_0.jpg"
            if dump_path.exists():
                logging.info(f"Skipping {r['image']} as output already exists at {dump_path}")
                continue
            if r["num_predictions"] == 0:
                logging.info(f"Skipping {r['image']} as model made no predictions")
                continue
            elif r["num_predictions"] == 1:
                img_path = str(dataset / r["image"])
                if 'NONE' in eval(r["prediction_classes"]):
                    logging.info(f"Skipping {r['image']} as model predicted NONE")
                else:
                    tasks.append(img_path)
            else:
                logging.warning(f"Skipping {r['image']} as model made multiple predictions ({r['num_predictions']})")
        if not tasks:
            logging.info("No images to run DRISE on.")

        logging.info(f"Submitting {len(tasks)} ReX tasks with max_workers={MAX_WORKERS}")
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            future_to_img = {ex.submit(
                drise_runner,
                img_path,
                model,
                args.model,
                str(out_dir),
            ): img_path for img_path in tasks}

            for fut in as_completed(future_to_img):
                img = future_to_img[fut]
                try:
                    result = fut.result()  # run_rex_on_image may return the dump path or None
                    logging.info("DRISE finished for %s -> %s", img, result)
                except Exception:
                    logging.exception("DRISE failed for %s", img)


    if args.analyse:
        dumps_csv = str(Path(args.rex_output) / "dumps" / "rex_coco_dump.csv")
        analyse_rex_dump(dumps_csv, str(Path(args.output_dir) / "results_analysis.csv"), model, args.model,
                         args.num_images, dataset_path=args.dataset_path,output_dir=args.output_dir)

        if args.visualise:
            vis_dir = Path(args.output_dir) / "visualizations"
            vis_dir.mkdir(parents=True, exist_ok=True)
            results_df = pd.read_csv(Path(args.output_dir) / "results_analysis.csv")
            attack_distribution(results_df, 'target', bins=10, save_path=vis_dir / "attack_distribution.png")
            distribution_overlap(results_df, 'target', bins=10, save_path=vis_dir / "distribution_overlap.png")
            attack_overlap_analysis(results_df, 'fraction_of_exp_outside', save_path=vis_dir / "attack_overlap_analysis.png")
    run_attack_tasks = []
    if args.run_attacks:
        # make sure both results_analysis.csv and predictions_info.csv exist
        results_csv = Path(args.output_dir) / "results_analysis.csv"
        preds_csv = dataset / "predictions_info.csv"

        # check if pd for attack results csv already exists, if so load it
        final_csv = Path(args.output_dir) / f"attack_results_{args.extract_method}.csv"
        try:
            existing_attack_results = pd.read_csv(final_csv)
            logging.info(f"Loaded existing attack results from {final_csv} with {len(existing_attack_results)} entries")
        except FileNotFoundError:
            existing_attack_results = pd.DataFrame()

        # Keep an authoritative in-memory set of done image paths (thread-safe via lock when updating)
        done_lock = threading.Lock()
        if not existing_attack_results.empty and 'img_path' in existing_attack_results.columns:
            done_set = set(existing_attack_results['img_path'].astype(str).values)
            saved_results_df = existing_attack_results.copy()
        else:
            done_set = set()
            saved_results_df = existing_attack_results.copy()

        attack_results = []
        if not results_csv.exists() or not preds_csv.exists():
            logging.error("Cannot run attacks as results_analysis.csv or predictions_info.csv do not exist")
            exit(1)
        # check image exists in results_analysis.csv
        results_df = pd.read_csv(results_csv)
        model_name = args.model
        model = load_model(model_name)
        # use rows from results_analysis.csv where num_predictions > 1
        for row in rows:
            if row["num_predictions"] > 1 or 'NONE' in eval(row["prediction_classes"]) or eval(row["prediction_classes"]) == []:
                logging.info(f"Skipping {row['image']} as it has {row['num_predictions']} predictions or predicted NONE")
                continue
            image_path = str(dataset / row["image"])
            img_name = os.path.basename(image_path)

            if image_path not in results_df['image'].values:
                logging.warning(f"Image {img_name} not found in {results_csv}, skipping attacks")
                continue

            with done_lock:
                if image_path in done_set:
                    logging.info(f"Skipping {image_path} as it's already processed (present in {final_csv})")
                    continue

            run_attack_tasks.append((image_path, model, model_name, results_df))
            if len(run_attack_tasks) > args.num_images:
                break
        logging.info(f"Submitting {len(run_attack_tasks)} attack extraction tasks with max_workers={MAX_WORKERS}")
        # use ThreadPoolExecutor to run extraction; results are handled in main thread to avoid concurrent file writes
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            future_to_attack = {ex.submit(
                extraction,
                image_path,
                args.extract_method,
                results_df,
                output_dir=args.output_dir,
                model=model,
                model_name=model_name,
                rex_script=args.rex_script,
            ): (image_path, model_name) for (image_path, model, model_name, results_df) in run_attack_tasks}

            for fut in as_completed(future_to_attack):
                img_path, model_name = future_to_attack[fut]
                try:
                    result = fut.result()  # extraction may return results or None
                    if result is None:
                        logging.info("Extraction returned None for %s", img_path)
                        continue

                    # Ensure no duplicates: check done_set and skip if another worker already added it
                    with done_lock:
                        if img_path in done_set:
                            logging.info("Result for %s already recorded by another task; skipping append", img_path)
                            continue
                        # Mark as done immediately to prevent races
                        done_set.add(img_path)

                    # Keep in-memory list for possible in-session use
                    attack_results.append(result)

                    # Append result to saved_results_df (main-thread only) and write atomically
                    row_df = pd.DataFrame([result])
                    saved_results_df = pd.concat([saved_results_df, row_df], ignore_index=True)

                    # atomic save: write to temp then replace
                    tmp_csv = final_csv.with_suffix(final_csv.suffix + ".tmp")
                    saved_results_df.to_csv(tmp_csv, index=False)
                    os.replace(tmp_csv, final_csv)
                    logging.info("Saved attack result for %s to %s", img_path, final_csv)

                except Exception as e:
                    logging.exception("Extraction failed for %s: %s", img_path, e)

        # at end of processing ensure final CSV saved (in case nothing was written in the loop)
        if not saved_results_df.empty:
            tmp_csv = final_csv.with_suffix(final_csv.suffix + ".tmp")
            saved_results_df.to_csv(tmp_csv, index=False)
            os.replace(tmp_csv, final_csv)

if __name__ == "__main__":
    main()
