"""
Evaluation metrics matching the LayoutCoT / LayoutPrompter content-aware
implementation.

All metrics expect normalized bboxes (0~1) in [x, y, w, h] format. The active
evaluator reports geometry/size metrics only on the paper's 513x750 canvas
where pixel-space scaling is required.
"""
import argparse
import copy
import json
import math
import os

import numpy as np
import torch
from tqdm import tqdm

from ..utils import read_pt

W_SCALE = 513
H_SCALE = 750


def _prep_boxes(boxes):
    """Scale normalized boxes to pixel coords and convert xywh -> xyxy."""
    b = boxes.clone().float()
    b[:, 0::2] *= W_SCALE
    b[:, 1::2] *= H_SCALE
    b[:, 2] += b[:, 0]
    b[:, 3] += b[:, 1]
    return b


def compute_iou(bb1, bb2):
    xl_1, yl_1, xr_1, yr_1 = bb1
    xl_2, yl_2, xr_2, yr_2 = bb2
    w_inter = min(xr_1, xr_2) - max(xl_1, xl_2)
    h_inter = min(yr_1, yr_2) - max(yl_1, yl_2)
    if w_inter <= 0 or h_inter <= 0:
        return 0.0
    a_inter = w_inter * h_inter
    a_1 = (xr_1 - xl_1) * (yr_1 - yl_1)
    a_2 = (xr_2 - xl_2) * (yr_2 - yl_2)
    return a_inter / (a_1 + a_2 - a_inter)


def is_contain(bb1, bb2):
    return bb1[0] <= bb2[0] and bb1[1] <= bb2[1] and bb1[2] >= bb2[2] and bb1[3] >= bb2[3]


def metrics_inter_oneside(bb1, bb2):
    xl = max(bb1[0], bb2[0])
    yl = max(bb1[1], bb2[1])
    xr = min(bb1[2], bb2[2])
    yr = min(bb1[3], bb2[3])
    if xr <= xl or yr <= yl:
        return 0.0
    inter = (xr - xl) * (yr - yl)
    area_smaller = min((bb1[2]-bb1[0])*(bb1[3]-bb1[1]), (bb2[2]-bb2[0])*(bb2[3]-bb2[1]))
    if area_smaller <= 0:
        return 0.0
    return inter / area_smaller


def ali_g(x):
    return -math.log10(1 - x) if x < 1 else 10.0


def ali_delta(xs):
    n = len(xs)
    min_delta = float('inf')
    for i in range(n):
        for j in range(i + 1, n):
            min_delta = min(min_delta, abs(xs[i] - xs[j]))
    return min_delta


def compute_overlap(clses, boxes, dataset: str = "posterlayout"):
    boxes = _prep_boxes(boxes)
    # Original CGL metric excludes both underlay(3) and spotlight(4). Other
    # content-aware tasks exclude underlay(3).
    if dataset == "cgl":
        mask = (clses > 0) & (clses != 3) & (clses != 4)
    else:
        mask = (clses > 0) & (clses != 3)
    mask_box = boxes[mask]
    n = len(mask_box)
    if n == 0:
        return 0.0
    ove = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            ove += compute_iou(mask_box[i], mask_box[j])
    result = ove / n
    return 0.0 if math.isnan(result) else result


def compute_alignment(clses, boxes):
    """Alignment metric using normalized coordinates (paper version)."""
    mask = torch.ones(1, len(clses), dtype=torch.bool)
    bbox = boxes.unsqueeze(0).float()
    b = bbox.clone()
    b[:, :, 2] += b[:, :, 0]
    b[:, :, 3] += b[:, :, 1]
    b = b.permute(2, 0, 1)
    xl, yt, xr, yb = b
    xc = (xr + xl) / 2
    yc = (yt + yb) / 2
    X = torch.stack([xl, xc, xr, yt, yc, yb], dim=1)
    X = X.unsqueeze(-1) - X.unsqueeze(-2)
    idx = torch.arange(X.size(2))
    X[:, :, idx, idx] = 1.0
    X = X.abs().permute(0, 2, 1, 3)
    X[~mask] = 1.0
    X = X.min(-1).values.min(-1).values
    X.masked_fill_(X.eq(1.0), 0.0)
    X = -torch.log(1 - X)
    score = torch.from_numpy(np.nan_to_num((X.sum(-1) / mask.float().sum(-1)).numpy()))
    return score.mean().item()


def metrics_val(clses, boxes):
    boxes = _prep_boxes(boxes)
    total_elem = 0
    empty_elem = 0
    mask = (clses > 0).reshape(-1)
    mask_box = boxes[mask]
    total_elem = len(mask_box)
    for mb in mask_box:
        xl, yl, xr, yr = mb.tolist()
        xl, yl = max(0, xl), max(0, yl)
        xr, yr = min(W_SCALE, xr), min(H_SCALE, yr)
        if abs((xr - xl) * (yr - yl)) < W_SCALE * H_SCALE * 10 / 10000:
            empty_elem += 1
    if total_elem == 0:
        return 1.0
    return 1 - empty_elem / total_elem


def metrics_und_l(clses, boxes):
    boxes = _prep_boxes(boxes)
    mask_deco = (clses == 3).reshape(-1)
    mask_other = ((clses > 0) & (clses != 3)).reshape(-1)
    box_deco = boxes[mask_deco]
    box_other = boxes[mask_other]
    n1, n2 = len(box_deco), len(box_other)
    if n1 == 0:
        return 0.0
    und = 0.0
    for i in range(n1):
        max_ios = 0.0
        for j in range(n2):
            ios = metrics_inter_oneside(box_deco[i], box_other[j])
            max_ios = max(max_ios, ios)
        und += max_ios
    return 1.05 * und / n1


def metrics_und_s(clses, boxes):
    boxes = _prep_boxes(boxes)
    mask_deco = (clses == 3).reshape(-1)
    mask_other = ((clses > 0) & (clses != 3)).reshape(-1)
    box_deco = boxes[mask_deco]
    box_other = boxes[mask_other]
    n1, n2 = len(box_deco), len(box_other)
    if n1 == 0:
        return 0.0
    und = 0.0
    for i in range(n1):
        for j in range(n2):
            if is_contain(box_deco[i], box_other[j]):
                und += 1
                break
    return 1.05 * und / n1


def metrics_re(clses, boxes, train_mean_areas: dict, canvas_size=(102, 150)):
    """Re metric: element size reasonableness.
    Scales predicted bboxes to the same coordinate system as train_mean_areas.
    train_mean_areas is computed from discrete_gold_bboxes (canvas_size coords).
    """
    cw, ch = canvas_size
    boxes_scaled = boxes.clone().float()
    boxes_scaled[:, 0] *= cw
    boxes_scaled[:, 2] *= cw
    boxes_scaled[:, 1] *= ch
    boxes_scaled[:, 3] *= ch
    tau = math.log(1.1)
    category_areas = {}
    for label, bbox in zip(clses.tolist(), boxes_scaled.tolist()):
        if label == 0:
            continue
        area = bbox[2] * bbox[3]
        category_areas.setdefault(label, []).append(area)

    ds = []
    for cat_id, areas in category_areas.items():
        if cat_id not in train_mean_areas or train_mean_areas[cat_id] == 0:
            continue
        pred_mean = np.mean(areas)
        ratio = pred_mean / train_mean_areas[cat_id]
        if ratio > 0:
            d = abs(math.log(ratio))
            ds.append(max(0, d - tau))
    if not ds:
        return 1.0
    rms = math.sqrt(sum(d**2 for d in ds) / len(ds))
    return math.exp(-rms)


def compute_train_mean_areas(train_data: list) -> dict:
    area_sums, area_counts = {}, {}
    for item in train_data:
        labels = item["labels"].tolist() if hasattr(item["labels"], "tolist") else item["labels"]
        bboxes = item["discrete_gold_bboxes"] if "discrete_gold_bboxes" in item else item.get("gold_bboxes")
        if bboxes is None:
            continue
        bboxes = bboxes.tolist() if hasattr(bboxes, "tolist") else bboxes
        for label, bbox in zip(labels, bboxes):
            area = bbox[2] * bbox[3]
            area_sums[label] = area_sums.get(label, 0) + area
            area_counts[label] = area_counts.get(label, 0) + 1
    return {k: area_sums[k] / area_counts[k] for k in area_sums}


def evaluate(json_filename: str, dataset: str = "posterlayout",
             num_samples: int = -1, train_ref_path: str = None):
    overlap_list, align_list, val_list = [], [], []
    und_l_list, und_s_list, re_list = [], [], []
    skipped_records = 0

    train_mean_areas = None
    if train_ref_path and os.path.exists(train_ref_path):
        if train_ref_path.endswith(".json"):
            with open(train_ref_path, "r") as f:
                raw = json.load(f)
            train_mean_areas = {int(k): v for k, v in raw.items()}
        elif train_ref_path.endswith(".pt"):
            train_mean_areas = compute_train_mean_areas(read_pt(train_ref_path))

    with open(json_filename, "r", encoding="utf-8") as f:
        for i, line in enumerate(tqdm(f)):
            if 0 < num_samples <= i:
                break
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                category = torch.tensor(data["content"]["category"])
                bbox = torch.tensor(data["content"]["bbox"])

                o = copy.deepcopy(bbox)
                a = copy.deepcopy(bbox)

                overlap_list.append(compute_overlap(category, o, dataset=dataset))
                align_list.append(compute_alignment(category, a))
                val_list.append(metrics_val(category, copy.deepcopy(bbox)))
                und_l_list.append(metrics_und_l(category, copy.deepcopy(bbox)))
                und_s_list.append(metrics_und_s(category, copy.deepcopy(bbox)))

                if train_mean_areas:
                    re_list.append(metrics_re(category, copy.deepcopy(bbox), train_mean_areas))
            except Exception:
                skipped_records += 1

    print(f"Evaluated {len(overlap_list)} samples")
    if skipped_records:
        print(f"  Skipped invalid records: {skipped_records}")

    print(f"  Align↓:              {np.mean(align_list):.4f}")
    print(f"  Und_l↑:              {np.mean(und_l_list):.4f}")
    print(f"  Und_s↑:              {np.mean(und_s_list):.4f}")
    print(f"  Ove (Overlap)↓:      {np.mean(overlap_list):.4f}")
    print(f"  Val (Validity)↑:     {np.mean(val_list):.4f}")
    if re_list:
        print(f"  Re↑:                 {np.mean(re_list):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="posterlayout")
    parser.add_argument("--num_samples", type=int, default=-1)
    parser.add_argument("--train_ref", type=str, default=None)
    args = parser.parse_args()
    evaluate(args.input, args.dataset, args.num_samples, args.train_ref)
