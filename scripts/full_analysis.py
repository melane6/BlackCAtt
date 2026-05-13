"""
Full analysis:
DATASETS: COCO and KITTI
MODELS: YOLO, RT-DETR and FASTER-RCNN

EXPERIMENTS:
    1. Analysis of Explanations and Bounding Boxes and Apply [blur, noise, shift, pixel_value] attacks on the explanations
        -> Results of each model and dataset is at attack_{DATASET}/ that has the perturbed images and results_analysis.csv
    2. Baseline experiments -> Apply noise to image and Apply noise to some distance of the bounding box slowly increasing the noise level
        -> Results of each model and dataset is at attack_{DATASET}/ that has the perturbed images in attack_{DATASET}/noise
            and attack_{DATASET}/noise_targeted and the results are saved to a csv attack_results_noise.csv and attack_results_noise_targeted.csv
"""

import argparse
import os
from pathlib import Path

from PIL import Image
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from numpy.ma.extras import average
from scipy.stats import spearmanr, kendalltau
import seaborn as sns

DATASETS = ["coco", "kitti"]
MODELS = ["yolo", "rtdetr", "fasterrcnn"]

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-path", default="tests/test_data/imgs")
    p.add_argument("--model", default="yolo")
    p.add_argument("--weights", default=None)


def load_csvs():
    # Experiment 1 csvs:
    exp1_dfs = {}
    for dataset in DATASETS:
        exp1_dfs[dataset] = {}
        for model in MODELS:
            attack_folder = Path(f"attack_{dataset}_{model}")
            try:
                df = pd.read_csv(attack_folder / "results_analysis.csv")
                exp1_dfs[dataset][model] = df
            except Exception as e:
                print(f"Experiment 1: loaded, error:", e)
                continue

    exp2_dfs = {}
    for dataset in DATASETS:
        exp2_dfs[dataset] = {}
        for model in MODELS:
            exp2_dfs[dataset][model] = {}
            for exp in ["noise", "noise_targeted", "greedy"]:
                try:
                    attack_folder = Path(f"attack_{dataset}")
                    csv_name = f"attack_results_{exp}.csv"
                    df = pd.read_csv(attack_folder / csv_name)
                    exp2_dfs[dataset][model][exp] = df
                except Exception as e:
                    print(f"Experiment 2: loaded, error:", e)
                    continue

    # check if dataset specific dfs are loaded
    dfs = {}
    for dataset in DATASETS:
        for model in MODELS:
            dfs[dataset] = {}
            try:
                csv_files = [f for f in os.listdir(f"{dataset}_{model}") if f.endswith(".csv")]
                for csv_file in csv_files:
                    df = pd.read_csv(f"{dataset}/{csv_file}")
                    dfs[dataset][model][csv_file.strip(".csv")] = df
                    print(f"Dataset specific csvs loaded: {len(dfs)}")
            except Exception as e:
                print(f"Dataset specific Results: {len(dfs)} loaded, error:", e)
                continue
    return exp1_dfs, exp2_dfs, dfs





if __name__ == "__main__":
    parse_args()
    exp1_dfs, exp2_dfs, dfs = load_csvs()

    # Print the number of image of each dataset
    for dataset in DATASETS:
        for model in MODELS:
            try:
                print(f"Dataset: {dataset}, Model: {model}, Number of images: {len(exp1_dfs[dataset][model])} for experiment 1 ")
            except KeyError:
                print(f"Dataset: {dataset}, Model: {model}, No results for experiment 1")

    for exp in ["noise", "noise_targeted", "greedy"]:
        for dataset in DATASETS:
            for model in MODELS:
                try:
                    print(f"Dataset: {dataset}, Number of images: {len(exp2_dfs[dataset][model][exp])} for experiment 2 {exp}")
                except KeyError:
                    print(f"Dataset: {dataset}, Model: {model} No results for experiment 2 {exp}")

    for dataset in DATASETS:
        try:
            print(f"Dataset: {dataset}, Number of image specific csvs: {len(dfs[dataset])} for dataset specific analysis")
        except KeyError:
            print(f"Dataset: {dataset}, No dataset specific csvs for analysis")


    # so for the result_analysis.csv
    for i, dataset in exp1_dfs.items():
        for j, results_df in dataset.items():

            print(f"Plotting for dataset: {i} and model: {j} for analysis")
            df = results_df.copy()

            x = df['conf']
            y = df['frac_exp_inside']
            rho, p = spearmanr(df['conf'], y, nan_policy='omit')
            tau, p_k = kendalltau(df['conf'],y, nan_policy='omit')
            print("Spearman rho:", rho, "p:", p)
            print("Kendall tau:", tau, "p:", p_k)

            plt.figure(figsize=(4, 3))
            plt.scatter(x, y, alpha=0.12, s=8)
            # binned means
            bins = np.linspace(0, 1, 11)
            mid = 0.5 * (bins[:-1] + bins[1:])
            inds = np.digitize(x, bins) - 1
            means = [y[inds == i].mean() if (inds == i).sum() > 0 else np.nan for i in range(len(bins) - 1)]
            sems = [y[inds == i].std() / np.sqrt((inds == i).sum()) if (inds == i).sum() > 0 else np.nan for i in
                    range(len(bins) - 1)]
            plt.errorbar(mid, means, yerr=1.96 * np.array(sems), fmt='o-', color='tab:blue')
            plt.xlabel('Detection confidence')
            plt.ylabel('Fraction explanation covered by bbox')
            plt.title(f'Spearman rho={rho:.2f}, p={p:.1e}, N={len(df)}')
            plt.ylim(0, 1)
            plt.tight_layout()
            plt.savefig(f"analysis_conf_vs_frac_exp_inside_{i}_{j}.png", dpi=600)
            plt.show()
            plt.close()

            top = df['target'].value_counts().nlargest(8).index
            sns.boxplot(x='target', y='frac_exp_inside', data=df[df['target'].isin(top)],
                        order=sorted(top, key=lambda c: df[df.target == c].frac_exp_inside.median()))
            plt.xticks(rotation=45)
            plt.show()
            plt.savefig(f"analysis_target_vs_frac_exp_inside_{i}_{j}.png", dpi=600)
            plt.close()

            # comparing OUTSIDE vs INSIDE
            methods = ["inside", "outside"]
            attack_type = ["blur", "noise", "shift", "pixel_value"]
            outcomes_df = []
            for method in methods:
                for attack in attack_type:
                    orig_targets = df['target']
                    attacked_target = df[f"{method}_{attack}"]
                    attacked_target = eval(attacked_target) if isinstance(attacked_target, str) else attacked_target
                    none_flags = []
                    same_flags = []
                    added_new_flags = []
                    change_flags = []
                    area_flags = []
                    for orig, attacked in zip(orig_targets, attacked_target):
                        orig_s = str(orig)

                        # flags (disjoint priority)
                        attacked = eval(attacked) if isinstance(attacked, str) else attacked
                        none_pred = attacked == ['NONE', '0.000'] or attacked == []
                        if none_pred:
                            none_flags.append(True)
                            same_flags.append(False)
                            added_new_flags.append(False)
                            change_flags.append(False)
                            continue

                        # same_pred: exactly one predicted class and equals original
                        if len(attacked) == 2 and orig_s in attacked:
                            none_flags.append(False)
                            same_flags.append(True)
                            added_new_flags.append(False)
                            change_flags.append(False)
                            continue

                        # added_new_pred: original present AND there are other classes too
                        if (orig_s in attacked) and (len(attacked) > 2):
                            none_flags.append(False)
                            same_flags.append(False)
                            added_new_flags.append(True)
                            change_flags.append(False)
                            continue

                        # change_pred: predictions exist but original NOT present (and not NONE)
                        if len(attacked) > 0 and (orig_s not in attacked):
                            none_flags.append(False)
                            same_flags.append(False)
                            added_new_flags.append(False)
                            change_flags.append(True)
                            continue

                    df[f'none_pred_{method}_{attack}'] = pd.Series(none_flags, index=df.index)
                    df[f'same_pred_{method}_{attack}'] = pd.Series(same_flags, index=df.index)
                    df[f'change_pred_{method}_{attack}'] = pd.Series(change_flags, index=df.index)
                    df[f'added_new_pred_{method}_{attack}'] = pd.Series(added_new_flags, index=df.index)

                    outcome_counts = df[[f'none_pred_{method}_{attack}', f'same_pred_{method}_{attack}',
                                         f'change_pred_{method}_{attack}', f'added_new_pred_{method}_{attack}']].sum()
                    outcomes_df.append({
                        "method": method,
                        "attack": attack,
                        "none_pred": outcome_counts[f'none_pred_{method}_{attack}'],
                        "same_pred": outcome_counts[f'same_pred_{method}_{attack}'],
                        "change_pred": outcome_counts[f'change_pred_{method}_{attack}'],
                        "added_new_pred": outcome_counts[f'added_new_pred_{method}_{attack}'],
                    })
            outcomes_df = pd.DataFrame(outcomes_df)
            outcomes_df.to_csv(f"analysis_outcomes_{i}_{j}.csv", index=False)
            new_outcomes_df = outcomes_df.copy()
            new_outcomes_df = new_outcomes_df.round(2)
            new_outcomes_df = new_outcomes_df.applymap(lambda x: f"${x}$" if isinstance(x, float) else x)
            # tex version
            new_outcomes_df.to_latex(f"analysis_outcomes_{i}_{j}.tex", index=False)
            print(outcomes_df)

            #area analysis
            area_outcomes = []
            for method in methods:
                for attack in attack_type:
                    average_areas = []
                    for outcome in ["none_pred", "same_pred", "change_pred", "added_new_pred"]:
                        area = df[f"{method}_area"]
                        average_area = 0.0
                        for a, outc in zip(area, df[f"{outcome}_{method}_{attack}"]):
                            if outc:
                                average_area += a
                        avg_area = average_area / len(df[f"none_pred_{method}_{attack}"])
                        average_areas.append(avg_area)

                    area_outcomes.append({
                        "method": method,
                        "attack": attack,
                        "none_pred": average_areas[0],
                        "same_pred": average_areas[1] ,
                        "change_pred": average_areas[2],
                        "added_new_pred": average_areas[3],
                    })
            area_outcomes = pd.DataFrame(area_outcomes)
            area_outcomes.to_csv(f"analysis_area_outcomes_{i}_{j}.csv", index=False)
            new_area_outcomes = area_outcomes.copy()
            # tex version
            new_area_outcomes = new_area_outcomes.round(2)
            # add $$
            new_area_outcomes = new_area_outcomes.applymap(lambda x: f"${x}$" if isinstance(x, float) else x)
            new_area_outcomes.to_latex(f"analysis_area_outcomes_{i}_{j}.tex", index=False, )
            print(area_outcomes)

            merged_df = area_outcomes.merge(outcomes_df, on=["method", "attack"], suffixes=("_area", "_count"))
            total_count = 4748 * 8
            for col in ["none_pred", "same_pred", "change_pred", "added_new_pred"]:
                inisde_def = merged_df[merged_df["method"] == "inside"]
                outside_def = merged_df[merged_df["method"] == "outside"]
                success_rate = (inisde_def[f"{col}_count"].sum() / total_count) * 100
                success_rate_outside = (outside_def[f"{col}_count"].sum() / total_count) * 100

                area_change_i = inisde_def[f"{col}_area"].mean()
                area_change_o = outside_def[f"{col}_area"].mean()
                print(f"Overall Success Rate for {col} attack INSIDE: {success_rate:.2f}%, Avg Area Change: {area_change_i:.2f}")
                print(f"Overall Success Rate for {col} attack OUTSIDE: {success_rate_outside:.2f}%, Avg Area Change: {area_change_o:.2f}")

    for i, dataset in exp2_dfs.items():
        # take the max NUM_IMAGES from each dataset
        NUM_IMAGES = 2000
        table = {}
        for j, results_df in dataset.items():

            print(f"Plotting for dataset: {i}, experiment: {j}")
            df = results_df.copy()
            df_exp1 = exp1_dfs[i]
            df = df.head(NUM_IMAGES)

            #renname a column
            df.rename(columns={"img_path": "image"}, inplace=True)

            # combine dfs
            df = df.merge(df_exp1, on=["image"])
            print(df.columns)

            df["no_pred_l1"] = df["no_pred_l1"] / df["area"]
            df["pred_changed_l1"] = df["pred_changed_l1"] / df["area"]
            df["added_new_pred_l1"] = df["added_new_pred_l1"] / df["area"]

            df["no_pred_l2"] = df["no_pred_l2"] / df["area"]
            df["pred_changed_l2"] = df["pred_changed_l2"] / df["area"]
            df["added_new_pred_l2"] = df["added_new_pred_l2"] / df["area"]


            success_rate_no_pred = (df["no_pred"].sum() / NUM_IMAGES) * 100
            success_rate_change_pred = (df["pred_changed"].sum() / NUM_IMAGES) * 100
            success_rate_added_new_pred = (df["added_new_pred"].sum() / NUM_IMAGES) * 100

            print(f"Success Rate for No Predictions: {success_rate_no_pred:.2f}% for experiment {j}")
            print(f"Success Rate for Change Predictions: {success_rate_change_pred:.2f}% for experiment {j}")
            print(f"Success Rate for Added New Predictions: {success_rate_added_new_pred:.2f}% for experiment {j}")

            table[j] = {
                "success_rate_no_pred": success_rate_no_pred,
                "mean_l1_no_pred": df["no_pred_l1"].mean(),
                "std_l1_no_pred": df["no_pred_l1"].std(),
                "mean_l2_no_pred": df["no_pred_l2"].mean(),
                "std_l2_no_pred": df["no_pred_l2"].std(),
                "mean_lpips_no_pred": df["no_pred_lpips"].mean(),
                "std_lpips_no_pred": df["no_pred_lpips"].std(),
                "success_rate_added_new_pred": success_rate_added_new_pred,
                "mean_l1_added_new_pred": df["added_new_pred_l1"].mean(),
                "std_l1_added_new_pred": df["added_new_pred_l1"].std(),
                "mean_l2_added_new_pred": df["added_new_pred_l2"].mean(),
                "std_l2_added_new_pred": df["added_new_pred_l2"].std(),
                "mean_lpips_added_new_pred": df["added_new_pred_lpips"].mean(),
                "std_lpips_added_new_pred": df["added_new_pred_lpips"].std(),
                "success_rate_change_pred": success_rate_change_pred,
                "mean_l1_change_pred": df["pred_changed_l1"].mean(),
                "std_l1_change_pred": df["pred_changed_l1"].std(),
                "mean_l2_change_pred": df["pred_changed_l2"].mean(),
                "std_l2_change_pred": df["pred_changed_l2"].std(),
                "mean_lpips_change_pred": df["pred_changed_lpips"].mean(),
                "std_lpips_change_pred": df["pred_changed_lpips"].std(),
            }

        table_df = pd.DataFrame(table).T
        table_df.to_csv(f"analysis_big_experiment_{i}.csv", index=True)
        print(table_df)

        # convert table for overleaf/Latex
        table_df = table_df.round(2)
        table_df = table_df.applymap(lambda x: f"${x}$" if isinstance(x, float) else x)
        table_df.to_latex(f"analysis_big_experiment_{i}.tex", escape=False)







