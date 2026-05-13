import numpy as np
import os

import pandas as pd


class Logger:
    def __init__(self, path):
        self.path = path
        if path != '':
            folder = '/'.join(path.split('/')[:-1])
            if not os.path.exists(folder):
                os.makedirs(folder)

    def print(self, message):
        print(message)
        if self.path != '':
            with open(self.path, 'a') as f:
                f.write(message + '\n')
                f.flush()


def dense_to_onehot(y_test, n_cls):
    y_test_onehot = np.zeros([len(y_test), n_cls], dtype=bool)
    y_test_onehot[np.arange(len(y_test)), y_test] = True
    return y_test_onehot


def random_classes_except_current(y_test, n_cls):
    y_test_new = np.zeros_like(y_test)
    for i_img in range(y_test.shape[0]):
        # lst_classes = list(range(n_cls))
        # lst_classes.remove(y_test[i_img])
        # y_test_new[i_img] = np.random.choice(lst_classes)
        if y_test[i_img] + 1 > n_cls:
            y_test_new[i_img] = 0
        else:
            y_test_new[i_img] = y_test[i_img] + 1
    return y_test_new

def label_smooth(scores, labels, n_cls):
    result = np.ones([len(labels), n_cls])
    for i in range(len(labels)):
        result[i] = (1.0 - scores[i]) / (n_cls - 1) * result[i]
        result[i, labels[i]] = scores[i]
    return result

def get_scores_and_labels(result, ncls):
    for i in result[0]:
        bbox_scores = i[:, -1]
    bbox_labels = result[1][0].int()

    scores_clean = bbox_scores.cpu().detach().numpy()
    labels_clean = bbox_labels.cpu().detach().numpy()
    scores_smooth_clean = label_smooth(scores_clean, labels_clean, ncls)
    return scores_smooth_clean, labels_clean

def get_bboxes_scores_and_labels(result, ncls, to_Tensor=False):
    for i in result[0]:
        bbox_scores = i[:, -1]
        bbox_coors = i[:, 0:-1]
    bbox_labels = result[1][0].int()

    if not to_Tensor:
        scores_clean = bbox_scores.cpu().detach().numpy()
        labels_clean = bbox_labels.cpu().detach().numpy()
        bbox_coors = bbox_coors.cpu().detach().numpy()
        scores_smooth_clean = label_smooth(scores_clean, labels_clean, ncls)
    else:
        scores_clean = bbox_scores
        labels_clean = bbox_labels.long()
        bbox_coors = bbox_coors
        return bbox_coors, scores_clean, labels_clean
    return bbox_coors, scores_smooth_clean, labels_clean

def get_gt_bboxes_scores_and_labels(Anns, cat2label, img_name, scale_factor, ncls):
    bboxes = []
    scores = []
    labels = []

    img_id = int(img_name.split('.')[0])
    img2bboxes = [Anns[img_id][i]['bbox'] for i in range(len(Anns[img_id]))]
    img2labels = [cat2label[Anns[img_id][i]['category_id']]  for i in range(len(Anns[img_id]))]
    # img2bboxes = np.array(img2bboxes*scale_factor)
    img2bboxes = np.array(img2bboxes)
    xs_left, ys_left, ws, hs = img2bboxes[:, 0], img2bboxes[:, 1], img2bboxes[:, 2], img2bboxes[:, 3]
    bboxes = np.column_stack((xs_left, ys_left, xs_left+ws, ys_left+hs))
    labels = np.array(img2labels)
    scores = np.zeros((len(labels), ncls))
    for i in range(len(labels)):
        scores[i, labels[i]] = 1.0
    return bboxes, scores, labels

def sq_loss(y, logits, targeted=False, loss_type='margin_loss'):
    if loss_type == 'margin_loss':
        preds_correct_class = (logits * y).sum(1, keepdims=True)
        diff = preds_correct_class - logits  # difference between the correct class and all other classes
        diff[y] = np.inf  # to exclude zeros coming from f_correct - f_correct
        margin = diff.min(1, keepdims=True)
        loss = margin * -1 if targeted else margin
    elif loss_type == 'cross_entropy':
        probs = softmax(logits)
        loss = -np.log(probs[y])
        loss = loss * -1 if not targeted else loss
    else:
        raise ValueError('Wrong loss.')
    return loss.flatten()

def filter_scores_labels(scores, labels, objects):
    scores_smooth_adv = list()
    labels_adv = list()
    if len(labels) != 0:
        for i in range(len(labels)):
            if labels[i] in objects:
                scores_smooth_adv.append(scores[i])
                labels_adv.append(labels[i])
    scores_smooth_adv = np.array(scores_smooth_adv)
    labels_adv = np.array(labels_adv)
    return scores_smooth_adv, labels_adv

def filter_bboxes_scores_labels(bboxes, scores, labels, objects):
    bboxes_adv = list()
    scores_smooth_adv = list()
    labels_adv = list()
    if len(labels) != 0:
        for i in range(len(labels)):
            if labels[i] in objects:
                bboxes_adv.append(bboxes[i])
                scores_smooth_adv.append(scores[i])
                labels_adv.append(labels[i])
    bboxes_adv = np.array(bboxes_adv)
    scores_smooth_adv = np.array(scores_smooth_adv)
    labels_adv = np.array(labels_adv)
    return bboxes_adv, scores_smooth_adv, labels_adv

def softmax(x):
    e_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e_x / e_x.sum(axis=1, keepdims=True)

def get_resp_map(folder_loc, base_image_name):
    """
    folder_loc: str, path to the folder containing the images + rex_coco_dump.csv
        CSV columns: path, target, confidence, bounding_box, total_passing, total_failing, max_depth_reached, avg_box_size,
                    time, iterations, chunk_size, mask_value, output_path, responsibility, explanations
    base_image_name: str, base name of the image, e.g. 000000000000.jpg

    returns: dict of responsibility maps, dict of explanations, pd.Series row
    """
    df = pd.read_csv(os.path.join(folder_loc, 'results_analysis.csv'))
    row = df[df['image'].str.contains(base_image_name)].iloc[0]
    # row['responsibility']  -> list of paths to responsibility maps
    # row['explanation']  -> list of paths to explanation maps
    resp_map_path = row['responsibility'].strip('[]').split(",")
    resp_map_path = [path.strip().strip("'") for path in resp_map_path]
    maps = {}
    exps = {}
    for path in resp_map_path:
        resp_map = np.load(path)
        # 000000580425_responsibility_wine glass_0.7230.npy
        details = path.split('/')[-1].replace('.npy', '').split('_')
        maps[f"{details[2]}_{details[3]}"] = resp_map
        exp = np.load(f"{folder_loc}{details[0]}_explanation_{details[2]}_{details[3]}.npy")
        exps[f"{details[2]}_{details[3]}"] = exp


    return maps, exps, row