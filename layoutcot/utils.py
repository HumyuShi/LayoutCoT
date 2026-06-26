import json
import os
import re
from collections import Counter
from typing import List

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


ID2LABEL = {
    "publaynet": {1: "text", 2: "title", 3: "list", 4: "table", 5: "figure"},
    "rico": {
        1: "text", 2: "image", 3: "icon", 4: "list item", 5: "text button",
        6: "toolbar", 7: "web view", 8: "input", 9: "card", 10: "advertisement",
        11: "background image", 12: "drawer", 13: "radio button", 14: "checkbox",
        15: "multi-tab", 16: "pager indicator", 17: "modal", 18: "on/off switch",
        19: "slider", 20: "map view", 21: "button bar", 22: "video",
        23: "bottom navigation", 24: "number stepper", 25: "date picker",
    },
    "posterlayout": {1: "text", 2: "logo", 3: "underlay"},
    "cgl": {0: "object", 1: "text", 2: "symbol", 3: "underlay", 4: "spotlight", 5: "logo"},
    "webui": {
        0: "text", 1: "link", 2: "button", 3: "title", 4: "description",
        5: "image", 6: "background", 7: "logo", 8: "icon", 9: "input",
    },
}

CANVAS_SIZE = {
    "rico": (90, 160),
    "publaynet": (120, 160),
    "posterlayout": (102, 150),
    "cgl": (72, 128),
    "webui": (120, 120),
}

LAYOUT_DOMAIN = {
    "rico": "android",
    "publaynet": "document",
    "posterlayout": "poster",
    "cgl": "poster",
    "webui": "web",
}

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.path.join(PROJECT_ROOT, "dataset")


def raw_data_path(dataset: str) -> str:
    return os.path.join(DATA_ROOT, dataset, "raw")


def processed_data_path(dataset: str, task: str) -> str:
    return os.path.join(DATA_ROOT, dataset, "processed", task)


def label2id(dataset: str) -> dict:
    return {v: k for k, v in ID2LABEL[dataset].items()}


def read_json(filename: str):
    with open(filename, "r") as f:
        return json.load(f)


def read_pt(filename: str):
    with open(filename, "rb") as f:
        return torch.load(f)


def write_pt(filename: str, obj):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, "wb") as f:
        torch.save(obj, f)


def clean_text(text: str, remove_summary: bool = False) -> str:
    if remove_summary:
        text = re.sub(r"#.*?#", "", text)
    text = text.replace("[#]", " ").replace("#", " ").replace("\n", " ")
    text = text.replace(",", ", ").replace(".", ". ").strip()
    return re.sub(r"[ ]+", " ", text)


def convert_ltwh_to_ltrb(bbox):
    if len(bbox.size()) == 1:
        l, t, w, h = bbox
        return l, t, l + w, t + h
    l, t, w, h = bbox.T if len(bbox.size()) == 2 else bbox.permute(2, 0, 1)
    return torch.stack([l, t, l + w, t + h], axis=-1)


def detect_size_relation(b1, b2):
    alpha = 0.1
    a1, a2 = b1[2] * b1[3], b2[2] * b2[3]
    if a2 <= (1 - alpha) * a1:
        return "smaller"
    if a2 >= (1 + alpha) * a1:
        return "larger"
    return "equal"


def detect_loc_relation(b1, b2, canvas=False):
    if canvas:
        yc = b2[1] + b2[3] / 2
        if yc <= 1.0 / 3:
            return "top"
        if yc >= 2.0 / 3:
            return "bottom"
        return "center"
    l1, t1, r1, b1_ = convert_ltwh_to_ltrb(b1)
    l2, t2, r2, b2_ = convert_ltwh_to_ltrb(b2)
    if b2_ <= t1:
        return "top"
    if b1_ <= t2:
        return "bottom"
    if t1 < b2_ and t2 < b1_:
        if r2 <= l1:
            return "left"
        if r1 <= l2:
            return "right"
        return "center"
    raise RuntimeError(b1, b2, canvas)


def labels_similarity(labels_1, labels_2) -> float:
    if isinstance(labels_1, torch.Tensor):
        labels_1 = labels_1.tolist()
    if isinstance(labels_2, torch.Tensor):
        labels_2 = labels_2.tolist()
    x, y = Counter(labels_1), Counter(labels_2)
    cnt = sum(2 * min(x[k], y.get(k, 0)) for k in x)
    return cnt / (len(labels_1) + len(labels_2))


def bboxes_similarity(labels_1, bboxes_1, labels_2, bboxes_2, times=2) -> float:
    distance = torch.cdist(bboxes_1, bboxes_2) * times
    distance = torch.pow(0.5, distance)
    mask = labels_1.unsqueeze(-1) == labels_2.unsqueeze(0)
    distance = distance * mask
    row_ind, col_ind = linear_sum_assignment(-distance.numpy())
    return distance[row_ind, col_ind].sum().item() / len(row_ind)


def labels_bboxes_similarity(labels_1, bboxes_1, labels_2, bboxes_2, labels_weight, bboxes_weight) -> float:
    labels_sim = labels_similarity(labels_1, labels_2)
    bboxes_sim = bboxes_similarity(labels_1, bboxes_1, labels_2, bboxes_2)
    return labels_weight * labels_sim + bboxes_weight * bboxes_sim


def extract_html(text: str) -> str:
    start = text.find("<html>")
    end = text.find("</html>")
    if start != -1 and end != -1:
        return text[start:end + len("</html>")]
    return ""


def convert_layout_to_html(data_dict: dict, canvas_width: int, canvas_height: int, reverse_mapping: dict) -> str:
    lines = [
        f'<html>\n<body>\n<div class="canvas" style="left: 0px; top: 0px;width: {canvas_width}px; height: {canvas_height}px;">'
    ]
    for bbox, cat_id in zip(data_dict["bbox"], data_dict["category"]):
        label = reverse_mapping.get(cat_id, "object")
        left = round(bbox[0] * canvas_width)
        top = round(bbox[1] * canvas_height)
        width = round(bbox[2] * canvas_width)
        height = round(bbox[3] * canvas_height)
        lines.append(
            f'<div class="{label}" '
            f'style="left: {left}px; top: {top}px; '
            f'width: {width}px; height: {height}px;"></div>'
        )
    lines.append("</body>\n</html>")
    return "\n".join(lines)


def parse_html_to_layout(html_str: str, class_mapping: dict) -> dict:
    canvas_match = re.search(r'<div class="canvas".*?width: (\d+)px; height: (\d+)px', html_str)
    if not canvas_match:
        raise ValueError("Canvas dimensions not found in HTML")
    parent_w, parent_h = map(int, canvas_match.groups())

    elements = []
    categories = []
    div_pattern = r'<div class="(.*?)".*?left: (\d+)px; top: (\d+)px; width: (\d+)px; height: (\d+)px'
    for match in re.finditer(div_pattern, html_str):
        cls, left, top, w, h = match.groups()
        if cls == "canvas" or cls not in class_mapping:
            continue
        elements.append([
            round(float(left) / parent_w, 4),
            round(float(top) / parent_h, 4),
            round(float(w) / parent_w, 4),
            round(float(h) / parent_h, 4),
        ])
        categories.append(class_mapping[cls])
    return {"bbox": elements, "category": categories}


def data_to_layout(data: dict) -> dict:
    if "content_bboxes" in data and data["content_bboxes"].numel() > 0:
        bboxes = data["content_bboxes"].cpu().numpy().tolist() if hasattr(data["content_bboxes"], "cpu") else data["content_bboxes"]
        categories = [0] * len(bboxes)
    else:
        bbox_key = "bboxes" if "bboxes" in data else "discrete_gold_bboxes"
        raw = data[bbox_key]
        bboxes = raw.cpu().numpy().tolist() if hasattr(raw, "cpu") else raw
        raw_labels = data["labels"]
        categories = raw_labels.cpu().numpy().tolist() if hasattr(raw_labels, "cpu") else raw_labels
    return {"bbox": bboxes, "category": categories}
