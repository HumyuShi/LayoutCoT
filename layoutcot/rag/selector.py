import json
import os
import random

import cv2
import numpy as np
import torch
from tqdm import tqdm

from ..utils import (
    CANVAS_SIZE, ID2LABEL,
    labels_similarity, labels_bboxes_similarity,
    data_to_layout, convert_layout_to_html,
)
from .ltsim import compute_ltsim


class ExemplarSelector:
    def __init__(self, train_data: list, candidate_size: int = -1,
                 num_prompt: int = 10, shuffle: bool = True):
        self.train_data = train_data
        self.num_prompt = num_prompt
        self.shuffle = shuffle
        if candidate_size > 0:
            random.shuffle(self.train_data)
            self.train_data = self.train_data[:candidate_size]

    def __call__(self, test_data: dict):
        raise NotImplementedError

    def _is_filter(self, data):
        return (data["discrete_gold_bboxes"][:, 2:] == 0).sum().bool().item()

    def _retrieve_exemplars(self, scores: list, topk: int = 0):
        scores = sorted(scores, key=lambda x: x[1], reverse=True)
        exemplars = []
        limit = topk if topk else self.num_prompt
        for idx, _ in scores:
            if not self._is_filter(self.train_data[idx]):
                exemplars.append(self.train_data[idx])
                if len(exemplars) >= limit:
                    break
        if self.shuffle:
            random.shuffle(exemplars)
        return exemplars


class GenTypeSelector(ExemplarSelector):
    def __call__(self, test_data: dict):
        test_layout = data_to_layout(test_data)
        scores = []
        for i in range(len(self.train_data)):
            train_layout = data_to_layout(self.train_data[i])
            scores.append([i, compute_ltsim(test_layout, train_layout)])
        return self._retrieve_exemplars(scores)


class GenTypeSizeSelector(ExemplarSelector):
    def __call__(self, test_data: dict):
        scores = []
        test_labels = test_data["labels"]
        test_bboxes = test_data["bboxes"][:, 2:]
        for i in range(len(self.train_data)):
            train_labels = self.train_data[i]["labels"]
            train_bboxes = self.train_data[i]["bboxes"][:, 2:]
            score = labels_bboxes_similarity(train_labels, train_bboxes, test_labels, test_bboxes, 0.5, 0.5)
            scores.append([i, score])
        return self._retrieve_exemplars(scores)


class GenRelationSelector(ExemplarSelector):
    def __call__(self, test_data: dict):
        scores = []
        test_labels = test_data["labels"]
        for i in range(len(self.train_data)):
            train_labels = self.train_data[i]["labels"]
            scores.append([i, labels_similarity(train_labels, test_labels)])
        return self._retrieve_exemplars(scores)


class CompletionSelector(ExemplarSelector):
    def __call__(self, test_data: dict):
        scores = []
        test_labels = test_data["labels"][:1]
        test_bboxes = test_data["bboxes"][:1, :]
        for i in range(len(self.train_data)):
            train_labels = self.train_data[i]["labels"][:1]
            train_bboxes = self.train_data[i]["bboxes"][:1, :]
            score = labels_bboxes_similarity(train_labels, train_bboxes, test_labels, test_bboxes, 0.0, 1.0)
            scores.append([i, score])
        return self._retrieve_exemplars(scores)


class RefinementSelector(ExemplarSelector):
    def __call__(self, test_data: dict):
        scores = []
        test_labels = test_data["labels"]
        test_bboxes = test_data["bboxes"]
        for i in range(len(self.train_data)):
            train_labels = self.train_data[i]["labels"]
            train_bboxes = self.train_data[i]["bboxes"]
            score = labels_bboxes_similarity(train_labels, train_bboxes, test_labels, test_bboxes, 0.5, 0.5)
            scores.append([i, score])
        return self._retrieve_exemplars(scores)


class ContentAwareSelector(ExemplarSelector):
    def __call__(self, test_data: dict):
        test_layout = data_to_layout(test_data)
        scores = []
        for i in range(len(self.train_data)):
            train_layout = data_to_layout(self.train_data[i])
            scores.append([i, compute_ltsim(test_layout, train_layout)])
        return self._retrieve_exemplars(scores)


class TextToLayoutSelector(ExemplarSelector):
    def __call__(self, test_data: dict):
        test_embedding = test_data["embedding"]
        scores = []
        for i in range(len(self.train_data)):
            train_embedding = self.train_data[i]["embedding"]
            score = (train_embedding @ test_embedding.T).item()
            scores.append([i, score])
        return self._retrieve_exemplars(scores)


SELECTOR_MAP = {
    "gent": GenTypeSelector,
    "gents": GenTypeSizeSelector,
    "genr": GenRelationSelector,
    "completion": CompletionSelector,
    "refinement": RefinementSelector,
    "content": ContentAwareSelector,
    "text": TextToLayoutSelector,
}


def create_selector(task: str, train_data: list, candidate_size: int = -1,
                    num_prompt: int = 10, **kwargs) -> ExemplarSelector:
    selector_cls = SELECTOR_MAP[task]
    return selector_cls(train_data=train_data, candidate_size=candidate_size,
                        num_prompt=num_prompt, **kwargs)


class CoTSelector:
    """Retrieves top-k exemplars for CoT refinement stage using LTSim."""

    def __init__(self, train_data: list, dataset: str, num_prompt: int = 10,
                 pregen_path: str = None):
        self.train_data = train_data
        self.dataset = dataset
        self.num_prompt = num_prompt
        self.canvas_w, self.canvas_h = CANVAS_SIZE[dataset]
        self.reverse_mapping = ID2LABEL[dataset]
        self.pregen_index = {}
        if pregen_path and os.path.exists(pregen_path):
            with open(pregen_path, "r") as f:
                self.pregen_index = json.load(f)

    def _is_filter(self, data):
        return (data["discrete_gold_bboxes"][:, 2:] == 0).sum().bool().item()

    def retrieve(self, test_layout: dict, test_idx: int, topk: int = 4) -> list:
        id_key = str(test_idx)
        if id_key in self.pregen_index and len(self.pregen_index[id_key]) > 0:
            scores = [[s[0], s[1]] for s in self.pregen_index[id_key][:10]]
        else:
            scores = []
            for i in range(len(self.train_data)):
                train_layout = data_to_layout(self.train_data[i])
                scores.append([i, compute_ltsim(test_layout, train_layout)])

        scores = sorted(scores, key=lambda x: x[1], reverse=True)
        exemplars = []
        for idx, _ in scores:
            if not self._is_filter(self.train_data[idx]):
                exemplars.append(self.train_data[idx])
                if len(exemplars) >= topk:
                    break
        return exemplars

    def retrieve_as_html(self, test_layout: dict, test_idx: int, topk: int = 4) -> list:
        exemplars = self.retrieve(test_layout, test_idx, topk)
        html_list = []
        for ex in exemplars:
            layout = data_to_layout(ex)
            html = convert_layout_to_html(layout, self.canvas_w, self.canvas_h, self.reverse_mapping)
            html_list.append(html)
        return html_list
