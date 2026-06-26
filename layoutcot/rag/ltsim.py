import numpy as np
import ot


def compute_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    N, M = boxes1.shape[0], boxes2.shape[0]
    iou_mat = np.zeros((N, M))
    for i in range(N):
        x1A, y1A, wA, hA = boxes1[i]
        x2A, y2A = x1A + wA, y1A + hA
        for j in range(M):
            x1B, y1B, wB, hB = boxes2[j]
            x2B, y2B = x1B + wB, y1B + hB
            xI1, yI1 = max(x1A, x1B), max(y1A, y1B)
            xI2, yI2 = min(x2A, x2B), min(y2A, y2B)
            inter = max(0, xI2 - xI1) * max(0, yI2 - yI1)
            union = wA * hA + wB * hB - inter + 1e-6
            iou_mat[i, j] = inter / union
    return iou_mat


def compute_cost_matrix(layout_1: dict, layout_2: dict) -> tuple:
    N = len(layout_1["category"])
    M = len(layout_2["category"])
    iou_mat = compute_iou_matrix(np.array(layout_1["bbox"]), np.array(layout_2["bbox"]))
    iou_cost = 1 - (iou_mat + 1) * 0.5

    label_diff = np.zeros((N, M))
    for i, c1 in enumerate(layout_1["category"]):
        for j, c2 in enumerate(layout_2["category"]):
            label_diff[i, j] = 0 if c1 == c2 else 1

    cost_mat = iou_cost * 0.5 + label_diff * 0.5
    a = np.ones(N) / N
    b = np.ones(M) / M
    return a, b, cost_mat


def compute_emd(layout_1: dict, layout_2: dict) -> float:
    if layout_1 == layout_2:
        return 0.0
    n, m = len(layout_1["category"]), len(layout_2["category"])
    if n == 0 or m == 0:
        return 1.0
    a, b, cost_mat = compute_cost_matrix(layout_1, layout_2)
    ot_mat = ot.emd(a, b, cost_mat)
    return np.sum(ot_mat * cost_mat)


def compute_ltsim(layout_1: dict, layout_2: dict) -> float:
    return float(np.exp(-compute_emd(layout_1, layout_2)))
