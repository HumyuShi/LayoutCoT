import numpy as np
import torch

from ..utils import convert_ltwh_to_ltrb


def _compute_alignment(bboxes, mask):
    """Scale-free alignment metric (lower = better aligned)."""
    bbox = bboxes.permute(2, 0, 1)
    xl, yt, xr, yb = bbox
    xc = (xr + xl) / 2
    yc = (yt + yb) / 2
    X = torch.stack([xl, xc, xr, yt, yc, yb], dim=1)
    X = X.unsqueeze(-1) - X.unsqueeze(-2)
    idx = torch.arange(X.size(2), device=X.device)
    X[:, :, idx, idx] = 1.0
    X = X.abs().permute(0, 2, 1, 3)
    X[~mask] = 1.0
    X = X.min(-1).values.min(-1).values
    X.masked_fill_(X.eq(1.0), 0.0)
    X = -torch.log(1 - X)
    score = torch.from_numpy(np.nan_to_num((X.sum(-1) / mask.float().sum(-1)).numpy()))
    return score.mean().item()


def _compute_overlap(bboxes, mask):
    """Scale-free overlap metric (lower = less overlap)."""
    bbox = bboxes.masked_fill(~mask.unsqueeze(-1), 0)
    bbox = bbox.permute(2, 0, 1)
    l1, t1, r1, b1 = bbox.unsqueeze(-1)
    l2, t2, r2, b2 = bbox.unsqueeze(-2)
    a1 = (r1 - l1) * (b1 - t1)
    l_max = torch.maximum(l1, l2)
    r_min = torch.minimum(r1, r2)
    t_max = torch.maximum(t1, t2)
    b_min = torch.minimum(b1, b2)
    cond = (l_max < r_min) & (t_max < b_min)
    ai = torch.where(cond, (r_min - l_max) * (b_min - t_max), torch.zeros_like(a1[0]))
    diag_mask = torch.eye(a1.size(1), dtype=torch.bool, device=a1.device)
    ai = ai.masked_fill(diag_mask, 0)
    ar = ai / a1
    ar = torch.from_numpy(np.nan_to_num(ar.numpy()))
    score = torch.from_numpy(np.nan_to_num((ar.sum(dim=(1, 2)) / mask.float().sum(-1)).numpy()))
    return score.mean().item()


class Ranker:
    """Ranks layout candidates by alignment + overlap (lower is better)."""
    lambda_1 = 0.5  # alignment weight
    lambda_2 = 0.5  # overlap weight

    def __init__(self, val_path=None):
        self.val_path = val_path

    def __call__(self, predictions: list):
        if not predictions:
            return predictions
        if len(predictions) == 1:
            return predictions

        metrics = []
        for pred_labels, pred_bboxes in predictions:
            _pred_labels = pred_labels.unsqueeze(0)
            _pred_bboxes = convert_ltwh_to_ltrb(pred_bboxes).unsqueeze(0)
            _pred_padding_mask = torch.ones_like(_pred_labels).bool()
            align = _compute_alignment(_pred_bboxes, _pred_padding_mask)
            overlap = _compute_overlap(_pred_bboxes, _pred_padding_mask)
            metrics.append([align, overlap])

        metrics = torch.tensor(metrics)
        min_vals, _ = torch.min(metrics, 0, keepdim=True)
        max_vals, _ = torch.max(metrics, 0, keepdim=True)
        denom = max_vals - min_vals
        denom[denom == 0] = 1.0
        scaled = (metrics - min_vals) / denom
        quality = scaled[:, 0] * self.lambda_1 + scaled[:, 1] * self.lambda_2

        _predictions = sorted(zip(predictions, quality), key=lambda x: x[1])
        return [item[0] for item in _predictions]


class CoTRanker:
    """Ranks CoT-refined layout candidates. Operates on normalized bbox dicts."""

    def rank(self, candidates: list) -> dict:
        """Select best layout from list of {'bbox': [...], 'category': [...]} dicts."""
        if not candidates:
            return None
        if len(candidates) == 1:
            return candidates[0]

        scores = []
        for layout in candidates:
            cats = torch.tensor(layout["category"])
            bboxes = torch.tensor(layout["bbox"])
            _labels = cats.unsqueeze(0)
            _bboxes = convert_ltwh_to_ltrb(bboxes).unsqueeze(0)
            _mask = torch.ones_like(_labels).bool()
            align = _compute_alignment(_bboxes, _mask)
            overlap = _compute_overlap(_bboxes, _mask)
            scores.append(align + overlap)  # lower is better

        best_idx = int(np.argmin(scores))
        return candidates[best_idx]
