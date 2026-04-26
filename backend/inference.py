from __future__ import annotations

import time
from typing import Any

import torch
from torch import nn

from backend.model import build_model
from backend.utils import HandLandmarkExtractor, HandRegionExtractor, SessionRegistry, load_labels, preprocess_frame, preprocess_landmarks, resolve_path


class GesturePredictor:
    def __init__(self, config: dict[str, Any], logger) -> None:
        self.config = config
        self.logger = logger
        self.labels = load_labels(config["labels_path"])
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.extractor = HandRegionExtractor(config["hand_detection"])
        self.landmark_extractor = HandLandmarkExtractor(config["hand_detection"])
        self.registry = SessionRegistry(config)
        self.model, self.model_meta = self._load_model()
        self.model.eval()

    def _load_model(self) -> tuple[nn.Module, dict[str, Any]]:
        checkpoint_path = resolve_path(self.config["model_path"])
        architecture = self.config.get("architecture", "resnet18")
        image_size = self.config["frame_size"]
        model = build_model(architecture=architecture, num_classes=len(self.labels), image_size=image_size, pretrained=False)
        checkpoint_exists = False
        if checkpoint_path.exists():
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            architecture = checkpoint.get("architecture", architecture)
            image_size = checkpoint.get("image_size", image_size)
            model = build_model(architecture=architecture, num_classes=len(self.labels), image_size=image_size, pretrained=False)
            model.load_state_dict(checkpoint.get("model_state_dict", checkpoint), strict=False)
            checkpoint_exists = True
            self.logger.info("Loaded checkpoint from %s", checkpoint_path)
        else:
            self.logger.warning("Checkpoint not found at %s", checkpoint_path)
        model.to(self.device)
        return model, {
            "checkpoint_exists": checkpoint_exists,
            "architecture": architecture,
            "image_size": image_size,
            "checkpoint_path": str(checkpoint_path),
        }

    @torch.inference_mode()
    def predict(self, frame, session_id: str) -> dict[str, Any]:
        start = time.perf_counter()
        if self.model_meta["architecture"] == "landmark_mlp":
            tensor, hand_detected = preprocess_landmarks(frame, self.landmark_extractor)
        else:
            tensor, hand_detected = preprocess_frame(frame, self.config["frame_size"], self.extractor)
        state = self.registry.get(session_id)
        if not hand_detected:
            smoothing = state.update(label="NO_HAND", max_phrase_length=self.config["max_phrase_length"])
            inference_ms = round((time.perf_counter() - start) * 1000, 2)
            return {
                "label": "NO_HAND",
                "confidence": 1.0,
                "top_predictions": [],
                "smoothed_label": smoothing["smoothed_label"],
                "smoothed_confidence": smoothing["confidence"],
                "committed_label": smoothing["committed_label"],
                "current_phrase": smoothing["current_phrase"],
                "inference_ms": inference_ms,
                "fps": round(1000 / max(inference_ms, 1), 2),
                "device": self.device,
                "checkpoint_loaded": self.model_meta["checkpoint_exists"],
                "hand_detected": False,
            }
        probabilities = torch.softmax(self.model(tensor.to(self.device)), dim=1)[0]
        confidence, index = torch.max(probabilities, dim=0)
        top_values, top_indices = torch.topk(probabilities, k=min(3, len(self.labels)))
        top_predictions = [
            {"label": self.labels[int(idx)], "score": round(float(score), 4)}
            for score, idx in zip(top_values.cpu().tolist(), top_indices.cpu().tolist())
        ]
        if float(confidence) < self.config.get("prediction_min_confidence", 0.45):
            smoothing = state.update(label="UNCERTAIN", max_phrase_length=self.config["max_phrase_length"])
            inference_ms = round((time.perf_counter() - start) * 1000, 2)
            return {
                "label": "UNCERTAIN",
                "confidence": round(float(confidence), 4),
                "top_predictions": top_predictions,
                "smoothed_label": smoothing["smoothed_label"],
                "smoothed_confidence": smoothing["confidence"],
                "committed_label": smoothing["committed_label"],
                "current_phrase": smoothing["current_phrase"],
                "inference_ms": inference_ms,
                "fps": round(1000 / max(inference_ms, 1), 2),
                "device": self.device,
                "checkpoint_loaded": self.model_meta["checkpoint_exists"],
                "hand_detected": True,
            }
        label = self.labels[int(index)]
        smoothing = state.update(label=label, max_phrase_length=self.config["max_phrase_length"])
        inference_ms = round((time.perf_counter() - start) * 1000, 2)
        return {
            "label": label,
            "confidence": round(float(confidence), 4),
            "top_predictions": top_predictions,
            "smoothed_label": smoothing["smoothed_label"],
            "smoothed_confidence": smoothing["confidence"],
            "committed_label": smoothing["committed_label"],
            "current_phrase": smoothing["current_phrase"],
            "inference_ms": inference_ms,
            "fps": round(1000 / max(inference_ms, 1), 2),
            "device": self.device,
            "checkpoint_loaded": self.model_meta["checkpoint_exists"],
            "hand_detected": True,
        }

    def reset_session(self, session_id: str) -> None:
        self.registry.get(session_id).reset()
