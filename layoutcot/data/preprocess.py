import copy
import os
import random

import cv2
import torch
import torchvision.transforms as T
from pandas import DataFrame

from .transforms import (
    AddCanvasElement,
    AddGaussianNoise,
    AddRelation,
    CLIPTextEncoder,
    DiscretizeBoundingBox,
    LabelDictSort,
    LexicographicSort,
    SaliencyMapToBBoxes,
    ShuffleElements,
)
from ..utils import CANVAS_SIZE, ID2LABEL, clean_text


class Processor:
    def __init__(self, index2label, canvas_width, canvas_height, *args, **kwargs):
        self.index2label = index2label
        self.canvas_width = canvas_width
        self.canvas_height = canvas_height
        self.sort_by_pos = kwargs.get("sort_by_pos", None)
        self.shuffle_before_sort_by_label = kwargs.get("shuffle_before_sort_by_label", None)
        self.sort_by_pos_before_sort_by_label = kwargs.get("sort_by_pos_before_sort_by_label", None)

        if not any([self.sort_by_pos, self.shuffle_before_sort_by_label, self.sort_by_pos_before_sort_by_label]):
            raise ValueError("At least one sorting strategy must be True.")
        self.transform_functions = self._config_base_transform()

    def _config_base_transform(self):
        fns = []
        if self.sort_by_pos:
            fns.append(LexicographicSort())
        else:
            if self.shuffle_before_sort_by_label:
                fns.append(ShuffleElements())
            elif self.sort_by_pos_before_sort_by_label:
                fns.append(LexicographicSort())
            fns.append(LabelDictSort(self.index2label))
        fns.append(DiscretizeBoundingBox(num_x_grid=self.canvas_width, num_y_grid=self.canvas_height))
        return fns

    def __call__(self, data):
        _data = self.transform(copy.deepcopy(data))
        return {k: _data[k] for k in self.return_keys}


class GenTypeProcessor(Processor):
    return_keys = ["labels", "bboxes", "gold_bboxes", "discrete_bboxes", "discrete_gold_bboxes"]

    def __init__(self, index2label, canvas_width, canvas_height, **kwargs):
        kwargs.setdefault("sort_by_pos", False)
        kwargs.setdefault("shuffle_before_sort_by_label", False)
        kwargs.setdefault("sort_by_pos_before_sort_by_label", True)
        super().__init__(index2label, canvas_width, canvas_height, **kwargs)
        self.transform = T.Compose(self.transform_functions)


class GenTypeSizeProcessor(Processor):
    return_keys = ["labels", "bboxes", "gold_bboxes", "discrete_bboxes", "discrete_gold_bboxes"]

    def __init__(self, index2label, canvas_width, canvas_height, **kwargs):
        kwargs.setdefault("sort_by_pos", False)
        kwargs.setdefault("shuffle_before_sort_by_label", True)
        kwargs.setdefault("sort_by_pos_before_sort_by_label", False)
        super().__init__(index2label, canvas_width, canvas_height, **kwargs)
        self.transform = T.Compose(self.transform_functions)


class GenRelationProcessor(Processor):
    return_keys = ["labels", "bboxes", "gold_bboxes", "discrete_bboxes", "discrete_gold_bboxes", "relations"]

    def __init__(self, index2label, canvas_width, canvas_height, **kwargs):
        kwargs.setdefault("sort_by_pos", False)
        kwargs.setdefault("shuffle_before_sort_by_label", False)
        kwargs.setdefault("sort_by_pos_before_sort_by_label", True)
        super().__init__(index2label, canvas_width, canvas_height, **kwargs)
        self.transform_functions = self.transform_functions[:-1]
        self.transform_functions.append(AddCanvasElement())
        self.transform_functions.append(AddRelation())
        self.transform_functions.append(DiscretizeBoundingBox(num_x_grid=self.canvas_width, num_y_grid=self.canvas_height))
        self.transform = T.Compose(self.transform_functions)


class CompletionProcessor(Processor):
    return_keys = ["labels", "bboxes", "gold_bboxes", "discrete_bboxes", "discrete_gold_bboxes"]

    def __init__(self, index2label, canvas_width, canvas_height, **kwargs):
        kwargs.setdefault("sort_by_pos", True)
        kwargs.setdefault("shuffle_before_sort_by_label", False)
        kwargs.setdefault("sort_by_pos_before_sort_by_label", False)
        super().__init__(index2label, canvas_width, canvas_height, **kwargs)
        self.transform = T.Compose(self.transform_functions)


class RefinementProcessor(Processor):
    return_keys = ["labels", "bboxes", "gold_bboxes", "discrete_bboxes", "discrete_gold_bboxes"]

    def __init__(self, index2label, canvas_width, canvas_height,
                 gaussian_noise_mean=0.0, gaussian_noise_std=0.01,
                 train_bernoulli_beta=1.0, **kwargs):
        kwargs.setdefault("sort_by_pos", False)
        kwargs.setdefault("shuffle_before_sort_by_label", False)
        kwargs.setdefault("sort_by_pos_before_sort_by_label", True)
        super().__init__(index2label, canvas_width, canvas_height, **kwargs)
        self.transform_functions = [
            AddGaussianNoise(mean=gaussian_noise_mean, std=gaussian_noise_std, bernoulli_beta=train_bernoulli_beta)
        ] + self.transform_functions
        self.transform = T.Compose(self.transform_functions)


class ContentAwareProcessor(Processor):
    return_keys = ["idx", "labels", "bboxes", "gold_bboxes", "content_bboxes",
                   "discrete_bboxes", "discrete_gold_bboxes", "discrete_content_bboxes"]

    def __init__(self, index2label, canvas_width, canvas_height, metadata: DataFrame,
                 filter_threshold=100, max_element_numbers=10,
                 original_width=513.0, original_height=750.0, **kwargs):
        kwargs.setdefault("sort_by_pos", False)
        kwargs.setdefault("shuffle_before_sort_by_label", False)
        kwargs.setdefault("sort_by_pos_before_sort_by_label", True)
        super().__init__(index2label, canvas_width, canvas_height, **kwargs)
        self.transform = T.Compose(self.transform_functions)
        self.metadata = metadata
        self.max_element_numbers = max_element_numbers
        self.original_width = original_width
        self.original_height = original_height
        self.saliency_map_to_bboxes = SaliencyMapToBBoxes(filter_threshold)
        self.possible_labels = []

    def _normalize_bboxes(self, bboxes):
        bboxes = bboxes.float()
        bboxes[:, 0::2] /= self.original_width
        bboxes[:, 1::2] /= self.original_height
        return bboxes

    def __call__(self, filename, idx, split):
        saliency_map = cv2.imread(filename)
        content_bboxes = self.saliency_map_to_bboxes(saliency_map)
        if len(content_bboxes) == 0:
            return None
        content_bboxes = self._normalize_bboxes(content_bboxes)

        if split == "train":
            _metadata = self.metadata[
                self.metadata["poster_path"] == f"train/{idx}.png"
            ][self.metadata["cls_elem"] > 0]
            labels = torch.tensor(list(map(int, _metadata["cls_elem"])))
            bboxes = torch.tensor(list(map(eval, _metadata["box_elem"])))
            if len(labels) == 0:
                return None
            bboxes[:, 2] -= bboxes[:, 0]
            bboxes[:, 3] -= bboxes[:, 1]
            bboxes = self._normalize_bboxes(bboxes)
            if len(labels) <= self.max_element_numbers:
                self.possible_labels.append(labels)
            data = {"idx": idx, "labels": labels, "bboxes": bboxes, "content_bboxes": content_bboxes}
        else:
            if not self.possible_labels:
                raise RuntimeError("Process training data first")
            labels = random.choice(self.possible_labels)
            data = {"idx": idx, "labels": labels, "bboxes": torch.zeros((len(labels), 4)), "content_bboxes": content_bboxes}

        return super().__call__(data)


class TextToLayoutProcessor:
    return_keys = ["labels", "bboxes", "text", "embedding"]

    def __init__(self, index2label, canvas_width, canvas_height, **kwargs):
        self.index2label = index2label
        self.label2index = {v: k for k, v in index2label.items()}
        self.canvas_width = canvas_width
        self.canvas_height = canvas_height
        self.text_encoder = CLIPTextEncoder()

    def _scale(self, original_width, elements_):
        elements = copy.deepcopy(elements_)
        ratio = self.canvas_width / original_width
        for e in elements:
            e["position"] = [int(ratio * p) for p in e["position"]]
        return elements

    def __call__(self, data):
        text = clean_text(data["text"])
        embedding = self.text_encoder(clean_text(data["text"], remove_summary=True))
        elements = self._scale(data["canvas_width"], data["elements"])
        elements = sorted(elements, key=lambda x: (x["position"][1], x["position"][0]))
        labels = torch.tensor([self.label2index[e["type"]] for e in elements])
        bboxes = torch.tensor([e["position"] for e in elements])
        return {"text": text, "embedding": embedding, "labels": labels,
                "discrete_gold_bboxes": bboxes, "discrete_bboxes": bboxes}


PROCESSOR_MAP = {
    "gent": GenTypeProcessor,
    "gents": GenTypeSizeProcessor,
    "genr": GenRelationProcessor,
    "completion": CompletionProcessor,
    "refinement": RefinementProcessor,
    "content": ContentAwareProcessor,
    "text": TextToLayoutProcessor,
}


def create_processor(dataset: str, task: str, **kwargs):
    processor_cls = PROCESSOR_MAP[task]
    return processor_cls(
        index2label=ID2LABEL[dataset],
        canvas_width=CANVAS_SIZE[dataset][0],
        canvas_height=CANVAS_SIZE[dataset][1],
        **kwargs,
    )
