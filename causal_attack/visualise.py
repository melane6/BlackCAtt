# src/viz.py
import logging
from pathlib import Path
from typing import Optional

import pandas as pd
from PIL import Image, ImageDraw
import numpy as np
from matplotlib import pyplot as plt
import seaborn as sns

def save_image_with_bbox_and_explanation(
    image_path, bbox=None, explanation_mask=None, out_path=None,
    mask_threshold=0.5, mask_color=(255,0,0), mask_alpha=0.4, bbox_color=(0,255,0), bbox_width=3
):
    image_path = Path(image_path)
    img = Image.open(image_path).convert("RGBA")
    W, H = img.size

    if explanation_mask is not None:
        mask = np.asarray(explanation_mask)
        if mask.ndim == 1:
            raise ValueError("Provide 2D mask")
        if mask.max() > 1.0:
            mask = mask / 255.0
        mask_img = Image.fromarray((mask*255).astype("uint8"), mode="L").resize((W,H))
        bin_mask = mask_img.point(lambda p: 255 if p/255.0 >= mask_threshold else 0).convert("L")
        color_layer = Image.new("RGBA", (W,H), color=mask_color + (0,))
        color_layer.putalpha(bin_mask)
        if mask_alpha < 1.0:
            alpha_layer = color_layer.split()[3].point(lambda a: int(a * mask_alpha))
            color_layer.putalpha(alpha_layer)
        img = Image.alpha_composite(img, color_layer)

    if bbox is not None:
        x1,y1,x2,y2 = bbox
        if max(x1,y1,x2,y2) <= 1.0:
            x1 = int(round(x1*W)); y1 = int(round(y1*H)); x2 = int(round(x2*W)); y2 = int(round(y2*H))
        else:
            x1,y1,x2,y2 = map(int, (x1,y1,x2,y2))
        draw = ImageDraw.Draw(img)
        draw.rectangle([x1,y1,x2,y2], outline=bbox_color + (255,), width=bbox_width)

    if out_path is None:
        out_path = image_path.with_name(image_path.stem + "_viz.png")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")
    return out_path


def distribution_overlap(df: pd.DataFrame, column: str, bins: int = 10, save_path: Optional[str|Path] = None):
    """
    Plot distribution of a numeric column in the dataframe (Confidence or Target type) as a histogram.
    and look at the overlap between different categories (e.g., no overlap, partial overlap, full overlap).
    """
    plt.figure(figsize=(10, 6))
    # column is either 'conf' or 'target'
    if column in df.columns:
        if column == 'conf':
            intersec_vals = pd.to_numeric(df['inside_area'], errors='coerce')
            out_vals = pd.to_numeric(df['outside_area'], errors='coerce')

            conf_bins = np.linspace(0, 1, bins + 1)

            # categorize based on intersec_vals
            no_overlap = df[intersec_vals == 0]
            partial_overlap = df[(intersec_vals > 0) & (out_vals > 0)]
            full_overlap = df[(intersec_vals > 0) & (out_vals == 0)]

            sns.histplot(no_overlap['conf'].dropna(), bins=conf_bins, color='red', label='No Overlap', kde=True, stat='density', alpha=0.5)
            sns.histplot(partial_overlap['conf'].dropna(), bins=conf_bins, color='orange', label='Partial Overlap', kde=True, stat='density', alpha=0.5)
            sns.histplot(full_overlap['conf'].dropna(), bins=conf_bins, color='green', label='Full Overlap', kde=True, stat='density', alpha=0.5)

            plt.xlabel('Confidence')
            plt.ylabel('Density')
            plt.title('Distribution of Confidence by Overlap Category')
            plt.legend()
            plt.grid(True)
            if save_path:
                save_path = Path(save_path)
                save_path.mkdir(parents=True, exist_ok=True)
                plt.savefig(save_path / f"conf_distribution_overlap.png", dpi=600)
            else:
                plt.show()

            # creat csv of counts for each conf bin
            no_counts, _ = np.histogram(no_overlap['conf'].dropna(), bins=conf_bins)
            partial_counts, _ = np.histogram(partial_overlap['conf'].dropna(), bins=conf_bins)
            full_counts, _ = np.histogram(full_overlap['conf'].dropna(), bins=conf_bins)
            counts_df = pd.DataFrame({
                'Confidence Bin': [f"{conf_bins[i]:.2f}-{conf_bins[i+1]:.2f}" for i in range(len(conf_bins)-1)],
                'No Overlap': no_counts,
                'Partial Overlap': partial_counts,
                'Full Overlap': full_counts
            })
            counts_df.to_csv("conf_distribution_overlap_counts.csv", index=False)
        elif column == 'target':
            # df needs target, intersection_area, outside_area
            intersec_vals = pd.to_numeric(df['inside_area'], errors='coerce')
            target_vals = df['target'].astype(str)
            outside_vals = pd.to_numeric(df['outside_area'], errors='coerce')
            categories = target_vals.unique()
            category_data_no_overlap = {cat: df[(target_vals == cat) & (intersec_vals == 0)] for cat in categories}
            category_data_partial_overlap = {cat: df[(target_vals == cat) & (intersec_vals > 0) & (outside_vals > 0)] for cat in categories}
            category_data_full_overlap = {cat: df[(target_vals == cat) & (intersec_vals > 0) & (outside_vals == 0)] for cat in categories}

            cats = list(categories)
            total_cat_counts = {cat: len(df[target_vals == cat]) for cat in cats}
            no_counts = [len(category_data_no_overlap[cat]) / total_cat_counts[cat] for cat in cats]
            partial_counts = [len(category_data_partial_overlap[cat]) /total_cat_counts[cat] for cat in cats]
            full_counts = [len(category_data_full_overlap[cat]) / total_cat_counts[cat] for cat in cats]
            counts = list(total_cat_counts.values())

            # table
            counts_df = pd.DataFrame({
                'Category': cats,
                'No Overlap': no_counts,
                'Partial Overlap': partial_counts,
                'Full Overlap': full_counts,
                'Total': counts
            })

            counts_df.set_index('Category', inplace=True)
            # remove Total column for plotting
            counts_df = counts_df.drop(columns=['Total'])
            # sort by full overlap
            counts_df = counts_df.sort_values(by='No Overlap', ascending=False)
            print(counts_df)
            # only first 20
            counts_df = counts_df.head(20)
            # heatmap plot
            plt.figure(figsize=(10, 12))
            sns.heatmap(counts_df, annot=True, fmt=".2f", cmap="YlGnBu")
            plt.xlabel('Target Category')
            plt.ylabel('Overlap Type')
            plt.title('Distribution of Target Categories by Overlap Type')

            if save_path:
                save_path = Path(save_path)
                save_path.mkdir(parents=True, exist_ok=True)
                plt.savefig(save_path / f"target_distribution_overlap.png", dpi=600)
            else:
                plt.show()
            counts_df.to_csv("target_distribution_overlap_counts.csv")

    else:
        logging.error("Column %s not in dataframe", column)


def attack_distribution(df: pd.DataFrame, column: str, bins: int = 10, vis_type: str = 'violin', save_path: Optional[str|Path] = None, top_categories: int = 0):
    """
    Plot distribution of a numeric column in the dataframe (Confidence or Target type) as a histogram.
    and look at the overlap between different categories (e.g., no overlap, partial overlap, full overlap).
    """
    plt.figure(figsize=(10, 6))
    # column is either 'conf' or 'target'
    if column in df.columns:
        if column == 'conf':
            attacks = ['blur', 'noise', 'shift', 'pixel_value', 'none', 'noise_blur_pixel_value']
            counts = []
            conf_bins = np.linspace(0, 1, bins + 1)
            for attack in attacks:
                # check how many rows in attack_df have the same target as the f""outside_{attack}""", how many change
                # and how many are None
                change_pred = 0
                change_pred_df = []
                added_new_pred = 0
                added_new_pred_df = []
                none_pred = 0
                none_pred_df = []
                same_pred = 0
                same_pred_df = []

                for idx, row in df.iterrows():
                    orig_target = str(row['target'])
                    attacked_target = str(row[f"outside_{attack}"])
                    # parse attacked_target as list
                    attacked_target = eval(attacked_target) if isinstance(attacked_target, str) else attacked_target
                    print(type(attacked_target))
                    if attacked_target == ['NONE', '0.000'] or attacked_target == []:
                        none_pred += 1
                        none_pred_df.append(row)
                    # # contains a origin pred only
                    elif orig_target in attacked_target and len(attacked_target) == 2:
                        same_pred += 1
                        same_pred_df.append(row)
                    elif orig_target not in attacked_target:
                        change_pred += 1
                        change_pred_df.append(row)
                    elif orig_target in attacked_target and len(attacked_target) > 2:
                        added_new_pred += 1
                        added_new_pred_df.append(row)
                # convert lists to dataframes

                counts.append({
                    'attack': attack,
                    'change_pred': change_pred,
                    'none_pred': none_pred,
                    'same_pred': same_pred,
                    'added_new_pred': added_new_pred,
                    'total': change_pred + none_pred + same_pred + added_new_pred
                })
                change_pred_df = pd.DataFrame(change_pred_df)
                none_pred_df = pd.DataFrame(none_pred_df)
                same_pred_df = pd.DataFrame(same_pred_df)
                added_new_pred_df = pd.DataFrame(added_new_pred_df)
                print(f"Attack: {attack}, Change: {change_pred}, None: {none_pred}, Same: {same_pred}")
                if vis_type == 'kde':
                    plt.figure(figsize=(10, 6))
                    if not change_pred_df.empty:
                        sns.histplot(change_pred_df['conf'].dropna(), bins=conf_bins, color='red', label='Change Prediction', kde=True, stat='density', alpha=0.5)
                    if not none_pred_df.empty:
                        sns.histplot(none_pred_df['conf'].dropna(), bins=conf_bins, color='blue', label='No Prediction', kde=True, stat='density', alpha=0.5)
                    if not same_pred_df.empty:
                        sns.histplot(same_pred_df['conf'].dropna(), bins=conf_bins, color='green', label='Same Prediction', kde=True, stat='density', alpha=0.5)
                    if not added_new_pred_df.empty:
                        sns.histplot(added_new_pred_df['conf'].dropna(), bins=conf_bins, color='orange', label='Added New Prediction', kde=True, stat='density', alpha=0.5)

                    plt.title(f'Confidence Distribution for Attack: {attack}')
                    plt.xlabel('Confidence')
                    plt.ylabel('Density')
                    plt.legend()
                    plt.grid(True)
                    if save_path:
                        save_path = Path(save_path)
                        save_path.mkdir(parents=True, exist_ok=True)
                        plt.savefig(save_path / f"attack_{attack}_conf_distribution_kde.png", dpi=600)
                    else:
                        plt.show()


                if vis_type == 'violin':
                    plt.figure(figsize=(10, 6))
                    data = []
                    if not change_pred_df.empty:
                        change_pred_df['outcome'] = 'Change Prediction'
                        data.append(change_pred_df[['conf', 'outcome']])
                    if not none_pred_df.empty:
                        none_pred_df['outcome'] = 'No Prediction'
                        data.append(none_pred_df[['conf', 'outcome']])
                    if not same_pred_df.empty:
                        same_pred_df['outcome'] = 'Same Prediction'
                        data.append(same_pred_df[['conf', 'outcome']])
                    if not added_new_pred_df.empty:
                        added_new_pred_df['outcome'] = 'Added New Prediction'
                        data.append(added_new_pred_df[['conf', 'outcome']])
                    if data:
                        plot_df = pd.concat(data)
                        sns.violinplot(x='outcome', y='conf', data=plot_df, inner='quartile', palette='Set2')
                    plt.title(f'Confidence Distribution for Attack: {attack}')
                    plt.xlabel('Attack Outcome')
                    plt.ylabel('Confidence')
                    plt.legend()
                    plt.grid(True)
                    if save_path:
                        save_path = Path(save_path)
                        save_path.mkdir(parents=True, exist_ok=True)
                        plt.savefig(save_path / f"attack_{attack}_conf_distribution_violin.png", dpi=600)
                    else:
                        plt.show()
            df_counts = pd.DataFrame(counts)
            df_counts.to_csv("attack_outcome_counts.csv") # add model name
            # plot stacked bar chart of counts
            # removes total column for plotting
            df_counts = df_counts.drop(columns=['total'])
            # sort by change_pred
            df_counts = df_counts.sort_values(by='change_pred', ascending=False)
            df_counts.plot(kind='bar', stacked=True, figsize=(12, 8))
            # x labels are attack types
            plt.xticks(ticks=range(len(attacks)), labels=attacks)
            plt.xlabel('Attack Type')
            plt.ylabel('Number of Instances')
            plt.title('Distribution of Attack Outcomes by Attack Type')
            plt.legend(title='Outcome Type')
            plt.grid(axis='y')
            if save_path:
                save_path = Path(save_path)
                save_path.mkdir(parents=True, exist_ok=True)
                plt.savefig(save_path / f"attack_conf_distribution_kde.png", dpi=600)
            else:
                plt.show()

        elif column == 'target':
            # which targets are most affected by attacks
            categories = df['target'].astype(str).unique()
            category_change_pred = {cat: 0 for cat in categories}
            category_none_pred = {cat: 0 for cat in categories}
            category_same_pred = {cat: 0 for cat in categories}
            category_added_new_pred = {cat: 0 for cat in categories}

            for idx, row in df.iterrows():
                orig_target = str(row['target'])
                for attack in ['blur', 'noise', 'shift', 'pixel_value', 'none', 'noise_blur_pixel_value']:
                    attacked_target = str(row[f"outside_{attack}"])
                    # parse attacked_target as list
                    attacked_target = eval(attacked_target) if isinstance(attacked_target, str) else attacked_target
                    if attacked_target == ['NONE', '0.000'] or attacked_target == []:
                        category_none_pred[orig_target] += 1
                    elif orig_target in attacked_target and len(attacked_target) == 2:
                        category_same_pred[orig_target] += 1
                    elif orig_target not in attacked_target:
                        category_change_pred[orig_target] += 1
                    elif orig_target in attacked_target and len(attacked_target) > 2:
                        category_added_new_pred[orig_target] += 1
            counts = []
            for cat in categories:
                total = category_change_pred[cat] + category_none_pred[cat] + category_same_pred[cat] + category_added_new_pred[cat]
                counts.append({
                    'category': cat,
                    'change_pred': category_change_pred[cat],
                    'none_pred': category_none_pred[cat],
                    'same_pred': category_same_pred[cat],
                    'added_new_pred': category_added_new_pred[cat],
                    'total': total
                })
            df_counts = pd.DataFrame(counts)
            df_counts.to_csv("attack_outcome_counts_by_target.csv")
            df_counts = df_counts.sort_values(by='none_pred', ascending=False)
            if top_categories > 0:
                df_counts = df_counts.head(top_categories)
                categories = df_counts['category'].tolist()
            # convert counts to proportions
            for i, row in df_counts.iterrows():
                total = row['total']
                if total > 0:
                    df_counts.at[i, 'change_pred'] = row['change_pred'] / total
                    df_counts.at[i, 'none_pred'] = row['none_pred'] / total
                    df_counts.at[i, 'same_pred'] = row['same_pred'] / total
                    df_counts.at[i, 'added_new_pred'] = row['added_new_pred'] / total
            df_counts = df_counts.drop(columns=['total'])
            df_counts = df_counts.sort_values(by=['none_pred'], ascending=False)
            # order of outcome types
            outcome_order = ['none_pred', 'change_pred', 'added_new_pred', 'same_pred']
            df_counts = df_counts.set_index('category')
            df_counts = df_counts[outcome_order]

            if vis_type == "heatmap":
                plt.figure(figsize=(10, 12))
                sns.heatmap(df_counts, annot=True, fmt=".2f", cmap="YlGnBu")
                plt.title('Heatmap of Attack Outcomes by Target Category by Proportion')
                plt.xlabel('Outcome Type')
                plt.ylabel('Target Category')
                plt.yticks(rotation=0)

                if save_path:

                    plt.savefig(f"{save_path}/attack_outcome_heatmap_by_target_heatmap_{top_categories}.png", dpi=600)
                else:
                    plt.show()
            else:
                df_counts.plot(kind='bar', stacked=True, figsize=(12, 8))
                # x labels are attack types
                plt.xticks(ticks=range(len(categories)), labels=categories)
                plt.xlabel('Target Category')
                plt.ylabel('Number of Instances')
                plt.title('Distribution of Attack Outcomes by Target Category')
                plt.legend(title='Outcome Type')
                plt.grid(axis='y')
                if save_path:
                    plt.savefig(f"{save_path}/attack_outcome_distribution_by_target_bars.png", dpi=600)
                else:
                    plt.show()

def attack_overlap_analysis(df: pd.DataFrame, column: str = 'fraction_of_exp_outside', save_path: Optional[str|Path] = None, target: str = None):
    """
    Analyze how many attacks lead to change in prediction, no prediction, same prediction, or added new prediction
    if the explanation area outside the bounding box is larger or smaller.
    """
    attacks = ['blur', 'noise', 'shift', 'pixel_value', 'none', 'noise_blur_pixel_value']
    dict_rec = []
    if target:
        df = df[df['target'] == target]

    for idx, row in df.iterrows():
        fraction_overlap = int(row['inside_area']) / int(row['bbox_area']) if int(row['bbox_area']) > 0 else 0
        fraction_of_exp_outside = int(row['outside_area']) / int(row['exp_area']) if int(row['exp_area']) > 0 else 0
        area_outside = int(row['outside_area'])
        print(f"Row {idx}: fraction_overlap={fraction_overlap}, fraction_of_exp_outside={fraction_of_exp_outside}, area_outside={area_outside}")
        for attack in attacks:
            orig_target = str(row['target'])
            attacked_target = str(row[f"outside_{attack}"])
            # parse attacked_target as list
            attacked_target = eval(attacked_target) if isinstance(attacked_target, str) else attacked_target
            if attacked_target == ['NONE', '0.000'] or attacked_target == []:
                dict_rec.append((attack, fraction_of_exp_outside, fraction_overlap, area_outside, 'none_pred'))
            elif orig_target in attacked_target and len(attacked_target) == 2:
                dict_rec.append((attack, fraction_of_exp_outside, fraction_overlap, area_outside, 'same_pred'))
            elif orig_target not in attacked_target:
                dict_rec.append((attack, fraction_of_exp_outside, fraction_overlap, area_outside, 'change_pred'))
            elif orig_target in attacked_target and len(attacked_target) > 2:
                dict_rec.append((attack, fraction_of_exp_outside, fraction_overlap, area_outside, 'added_new_pred'))
    rec_df = pd.DataFrame(dict_rec, columns=['attack', 'fraction_of_exp_outside', 'fraction_overlap', 'area_outside', 'outcome'])
    print(f"min fraction_of_exp_outside: {rec_df['area_outside'].min()} max: {rec_df['area_outside'].max()}")
    plt.figure(figsize=(10, 6))
    # limit y axis to 0 to 50000
    plt.ylim(0, 1)
    sns.violinplot(x='outcome', y=column, data=rec_df, palette='Set2')
    plt.title(f'Fraction of Overlap between Bounding Box and Explanation distribution by Attack Outcome: {target if target else "All"} Class')
    plt.xlabel('Attack Outcome')
    plt.ylabel('Fraction of Overlap between Bounding Box and Explanation')
    # plt.legend(title='Outcome Type')
    plt.grid(True)
    if save_path:
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path / f"attack_overlap_analysis_area_outside_{column}.png", dpi=600)
        rec_df.to_csv(save_path / "attack_overlap_analysis_area_outside.csv", index=False)
    else:
        plt.show()
    plt.figure(figsize=(10, 6))

if __name__ == "__main__":
    df = pd.read_csv("../attack_coco/results_analysis.csv")
    path = "../coco"
    distribution_overlap(df, 'target', bins=10, save_path=path)
    distribution_overlap(df, 'conf', bins=20, save_path=path)
    attack_distribution(df, 'conf', bins=10, vis_type='violin', save_path=path)
    attack_distribution(df, 'target', bins=10, vis_type='heatmap', save_path=path, top_categories=20)
    attack_overlap_analysis(df, 'fraction_overlap', save_path=path, target=None)
    attack_overlap_analysis(df, 'fraction_of_exp_outside', save_path=path, target=None)

    # find the best images - change to NONE in all cases
    images = []
    attacks = ['blur', 'noise', 'shift', 'pixel_value', 'none', 'noise_blur_pixel_value']
    attack_dict = {x : () for x in attacks}
    for attack in attacks:
        column = f"outside_{attack}"
        none_df = df[df[column] == "['NONE', '0.000']"]
        attack_dict[attack] = (len(none_df), none_df['image'].tolist(), none_df['target'].tolist(), none_df['conf'].tolist())
        # save to csv
        none_df.to_csv(f"attack_none_{attack}_images.csv", index=False)
        print(f"Attack: {attack}, NONE predictions: {len(none_df)}")

    # overlapping images in each attack style
    common_images = set(attack_dict[attacks[0]][1])
    for attack in attacks[1:]:
        common_images = common_images.intersection(set(attack_dict[attack][1]))
    print(f"Common images in all attacks that change to NONE: {len(common_images)}")
    average_conf = 0
    most_common_target = None
    highest_conf = 0.0
    confs = []
    targets = []
    highest_conf_img = None

    for img in common_images:
        print(img)
        df_img = df[df['image'] == img]
        confs.append(df_img['conf'].values[0])
        targets.append(df_img['target'].values[0])
        if df_img['conf'].values[0] > highest_conf:
            highest_conf = df_img['conf'].values[0]
            highest_conf_img = img
        print(f"Image: {img}, Confidence: {df_img['conf'].values[0]}, Target: {df_img['target'].values[0]}, overlap")
        for col in df_img.columns:
            print(f"{col}: {df_img[col].values[0]}")
    average_conf = sum(confs) / len(confs) if confs else 0
    most_common_target = pd.Series(targets).mode()[0] if targets else None
    print(f"Average confidence of common images: {average_conf}")
    print(f"Most common target of common images: {most_common_target}")
    print(f"Highest confidence of common images: {max(confs)} at image {highest_conf_img}")









