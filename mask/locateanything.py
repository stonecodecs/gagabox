"""LocateAnything worker used to turn bounding boxes into Gaga mask maps."""

from __future__ import annotations

import re
from typing import Optional

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor, AutoTokenizer


class LocateAnythingWorker:
    """Stateful worker that loads the model once and serves perception queries."""

    def __init__(self, model_path: str, device: str = "cuda", dtype=torch.bfloat16):
        self.device = device
        self.dtype = dtype

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(
            model_path,
            dtype=dtype,
            trust_remote_code=True,
        ).to(device).eval()

    @torch.no_grad()
    def predict(
        self,
        image: Image.Image,
        question: str,
        generation_mode: str = "hybrid",
        max_new_tokens: int = 2048,
        temperature: float = 0.7,
        verbose: bool = False,
    ) -> dict:
        messages = [
            {"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": question},
            ]}
        ]

        text = self.processor.py_apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        images, videos = self.processor.process_vision_info(messages)
        inputs = self.processor(
            text=[text], images=images, videos=videos, return_tensors="pt"
        ).to(self.device)

        pixel_values = inputs["pixel_values"].to(self.dtype)
        input_ids = inputs["input_ids"]
        image_grid_hws = inputs.get("image_grid_hws", None)

        response = self.model.generate(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=inputs["attention_mask"],
            image_grid_hws=image_grid_hws,
            tokenizer=self.tokenizer,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            generation_mode=generation_mode,
            temperature=temperature,
            do_sample=True,
            top_p=0.9,
            repetition_penalty=1.1,
            verbose=verbose,
        )

        result = {"answer": response[0] if isinstance(response, tuple) else response}
        if isinstance(response, tuple) and len(response) >= 3:
            result["history"] = response[1]
            result["stats"] = response[2]
        return result

    def detect(self, image: Image.Image, categories: list[str], **kwargs) -> dict:
        cats = "</c>".join(categories)
        prompt = f"Locate all the instances that matches the following description: {cats}."
        return self.predict(image, prompt, **kwargs)

    @staticmethod
    def parse_ref_boxes(answer: str, image_width: int, image_height: int) -> list[dict]:
        boxes = []
        pattern = r"<ref>(.*?)</ref><box>(.*?)</box>"
        for label, box_str in re.findall(pattern, answer):
            if box_str == "None":
                continue
            m = re.match(r"<(\d+)><(\d+)><(\d+)><(\d+)>", box_str)
            if not m:
                continue
            dims = (image_width, image_height, image_width, image_height)
            x1, y1, x2, y2 = [int(v) / 1000 * dim for v, dim in zip(m.groups(), dims)]
            boxes.append({
                "label": label.strip(),
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
            })
        return boxes

    @staticmethod
    def _class_id_for_label(label: str, class_names: list[str]) -> Optional[int]:
        if label in class_names:
            return class_names.index(label)
        lowered = {name.lower(): idx for idx, name in enumerate(class_names)}
        if label.lower() in lowered:
            return lowered[label.lower()]

        normalized = re.sub(r"\s+", " ", label.replace("_", " ").strip().lower())
        for idx, name in enumerate(class_names):
            if re.sub(r"\s+", " ", name.replace("_", " ").strip().lower()) == normalized:
                return idx
        return None

    @classmethod
    def ref_boxes_to_mask_id(
        cls,
        ref_boxes: list[dict],
        class_names: list[str],
        image_width: int,
        image_height: int,
    ) -> np.ndarray:
        """Paint bounding boxes into a Gaga-compatible uint8 mask-id image."""
        mask_id = np.zeros((image_height, image_width), dtype=np.uint8)
        for i, box in enumerate(ref_boxes):
            class_idx = cls._class_id_for_label(box["label"], class_names)
            if class_idx is None:
                continue

            x1 = int(max(0, min(image_width, round(box["x1"]))))
            y1 = int(max(0, min(image_height, round(box["y1"]))))
            x2 = int(max(0, min(image_width, round(box["x2"]))))
            y2 = int(max(0, min(image_height, round(box["y2"]))))
            if x2 <= x1 or y2 <= y1:
                continue

            mask_id[y1:y2, x1:x2] = class_idx + 1
        return mask_id

    def detect_boxes_and_mask(
        self,
        image: Image.Image,
        class_names: list[str],
        generation_mode: str = "hybrid",
        verbose: bool = False,
    ) -> tuple[list[dict], np.ndarray]:
        """Run detection once and return parsed 2D boxes plus the mask-id image."""
        width, height = image.size
        result = self.detect(
            image,
            class_names,
            generation_mode=generation_mode,
            verbose=verbose,
        )
        ref_boxes = self.parse_ref_boxes(result["answer"], width, height)
        mask = self.ref_boxes_to_mask_id(ref_boxes, class_names, width, height)
        return ref_boxes, mask

    def detect_mask(
        self,
        image: Image.Image,
        class_names: list[str],
        generation_mode: str = "hybrid",
        verbose: bool = False,
    ) -> np.ndarray:
        _, mask = self.detect_boxes_and_mask(
            image, class_names, generation_mode=generation_mode, verbose=verbose,
        )
        return mask
