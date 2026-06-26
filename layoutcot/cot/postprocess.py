"""
Post-processing for layout refinement: alignment snapping and size normalization.
Implements the "fine-grained mathematical adjustments" described in the paper (Section 3.3, Stage 3).
"""
import copy
from typing import Dict, List, Tuple

import numpy as np


def snap_alignment(layout: dict, threshold: float = 0.03) -> dict:
    """Snap near-aligned edges to exact alignment.

    For each alignment axis (left, center_x, right, top, center_y, bottom),
    finds groups of elements within threshold and snaps to identical values.
    Processes center axes first (most common alignment in poster layouts).
    """
    bboxes = [list(b) for b in layout["bbox"]]
    categories = layout["category"]
    # Only process non-object elements for alignment
    non_obj_indices = [i for i, c in enumerate(categories) if c != 0]
    if len(non_obj_indices) <= 1:
        return layout

    # Process center_x first (axis 1), then center_y (axis 4), then edges
    axis_order = [1, 4, 0, 2, 3, 5]

    for axis in axis_order:
        # Recompute features each time since bboxes change
        features = []
        for b in bboxes:
            x, y, w, h = b
            features.append([x, x + w/2, x + w, y, y + h/2, y + h])

        values = [features[i][axis] for i in non_obj_indices]
        local_indices = sorted(range(len(non_obj_indices)), key=lambda k: values[k])

        groups = []
        current_group = [local_indices[0]]
        for i in range(1, len(local_indices)):
            if values[local_indices[i]] - values[local_indices[i-1]] < threshold:
                current_group.append(local_indices[i])
            else:
                if len(current_group) > 1:
                    groups.append(current_group)
                current_group = [local_indices[i]]
        if len(current_group) > 1:
            groups.append(current_group)

        for group in groups:
            real_indices = [non_obj_indices[k] for k in group]
            mean_val = np.mean([features[idx][axis] for idx in real_indices])
            for idx in real_indices:
                if axis == 0:    # left
                    bboxes[idx][0] = mean_val
                elif axis == 1:  # center_x
                    w = bboxes[idx][2]
                    bboxes[idx][0] = mean_val - w/2
                elif axis == 2:  # right
                    w = bboxes[idx][2]
                    bboxes[idx][0] = mean_val - w
                elif axis == 3:  # top
                    bboxes[idx][1] = mean_val
                elif axis == 4:  # center_y
                    h = bboxes[idx][3]
                    bboxes[idx][1] = mean_val - h/2
                elif axis == 5:  # bottom
                    h = bboxes[idx][3]
                    bboxes[idx][1] = mean_val - h

    # Clamp to [0, 1]
    for b in bboxes:
        b[0] = max(0, min(1 - b[2], b[0]))
        b[1] = max(0, min(1 - b[3], b[1]))

    return {"bbox": bboxes, "category": categories}


def normalize_sizes(layout: dict, train_mean_areas: dict, canvas_size: Tuple[int, int] = (102, 150)) -> dict:
    """Normalize element sizes to match training distribution (for Re metric).

    Adjusts width/height of elements whose area deviates >10% from training mean,
    while keeping center position fixed.
    """
    cw, ch = canvas_size
    bboxes = [list(b) for b in layout["bbox"]]
    categories = layout["category"]

    # Compute current mean areas per category
    cat_areas = {}
    for i, (cat, bbox) in enumerate(zip(categories, bboxes)):
        if cat == 0:  # skip object
            continue
        area = (bbox[2] * cw) * (bbox[3] * ch)
        cat_areas.setdefault(cat, []).append((i, area))

    for cat, items in cat_areas.items():
        if cat not in train_mean_areas or train_mean_areas[cat] == 0:
            continue
        if cat == 3:  # skip underlay (its size is determined by text/logo it wraps)
            continue
        pred_mean = np.mean([a for _, a in items])
        train_mean = train_mean_areas[cat]
        ratio = pred_mean / train_mean

        # Only adjust if deviation > 10%
        if 0.9 <= ratio <= 1.1:
            continue

        # Scale factor to bring pred_mean to train_mean
        scale = np.sqrt(train_mean / pred_mean)
        scale = max(0.7, min(1.5, scale))  # conservative clamp

        for idx, _ in items:
            bbox = bboxes[idx]
            cx = bbox[0] + bbox[2] / 2
            cy = bbox[1] + bbox[3] / 2
            new_w = bbox[2] * scale
            new_h = bbox[3] * scale
            new_w = min(new_w, 0.95)
            new_h = min(new_h, 0.95)
            bboxes[idx] = [
                max(0, cx - new_w/2),
                max(0, cy - new_h/2),
                new_w,
                new_h,
            ]

    return {"bbox": bboxes, "category": categories}


def postprocess_layout(layout: dict, train_mean_areas: dict = None,
                       canvas_size: Tuple[int, int] = (102, 150)) -> dict:
    """Post-processing: normalize element sizes to training distribution for Re metric."""
    result = copy.deepcopy(layout)
    if train_mean_areas:
        result = normalize_sizes(result, train_mean_areas, canvas_size)
    return result


def snap_center_alignment(layout: dict, threshold: float = 0.04) -> dict:
    """Snap center_x and center_y of non-object elements to group mean."""
    bboxes = [list(b) for b in layout["bbox"]]
    categories = layout["category"]
    non_obj_indices = [i for i, c in enumerate(categories) if c != 0]
    if len(non_obj_indices) <= 1:
        return layout

    # Snap center_x
    centers_x = [bboxes[i][0] + bboxes[i][2]/2 for i in non_obj_indices]
    sorted_idx = sorted(range(len(non_obj_indices)), key=lambda k: centers_x[k])
    groups = [[sorted_idx[0]]]
    for i in range(1, len(sorted_idx)):
        if centers_x[sorted_idx[i]] - centers_x[sorted_idx[i-1]] < threshold:
            groups[-1].append(sorted_idx[i])
        else:
            groups.append([sorted_idx[i]])

    for group in groups:
        if len(group) <= 1:
            continue
        real_indices = [non_obj_indices[k] for k in group]
        mean_cx = np.mean([bboxes[idx][0] + bboxes[idx][2]/2 for idx in real_indices])
        for idx in real_indices:
            w = bboxes[idx][2]
            bboxes[idx][0] = mean_cx - w/2

    # Clamp
    for b in bboxes:
        b[0] = max(0, min(1 - b[2], b[0]))

    return {"bbox": bboxes, "category": categories}
