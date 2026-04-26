from __future__ import annotations

import base64
import io
import json
import logging
import logging.handlers
import os
import sqlite3
import threading
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision import transforms

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "2")

try:
    import mediapipe as mp
except ImportError:
    mp = None

try:
    import pyttsx3
except ImportError:
    pyttsx3 = None


ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT_DIR / "backend" / "config.json"
_STATIC_HANDS = None
_STATIC_HANDS_LOCK = threading.Lock()


def load_config() -> dict[str, Any]:
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def ensure_dir(path: str | Path) -> Path:
    path_obj = Path(path)
    path_obj.mkdir(parents=True, exist_ok=True)
    return path_obj


def resolve_path(path_value: str) -> Path:
    return ROOT_DIR / path_value


def load_labels(path_value: str) -> list[str]:
    with resolve_path(path_value).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def setup_logging(config: dict[str, Any]) -> logging.Logger:
    log_dir = ensure_dir(resolve_path(config["log_dir"]))
    logger = logging.getLogger("sign-translator")
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    file_handler = logging.handlers.RotatingFileHandler(log_dir / "app.log", maxBytes=1_048_576, backupCount=3, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    logger.addHandler(file_handler)
    return logger


def init_database(path_value: str) -> None:
    db_path = resolve_path(path_value)
    ensure_dir(db_path.parent)
    connection = sqlite3.connect(db_path)
    cursor = connection.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS recognition_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            phrase TEXT NOT NULL,
            language TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS phrase_stats (
            phrase TEXT PRIMARY KEY,
            usage_count INTEGER NOT NULL DEFAULT 0,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    connection.commit()
    connection.close()


def save_phrase(path_value: str, session_id: str, phrase: str, language: str) -> None:
    clean_phrase = phrase.strip()
    if not clean_phrase:
        return
    connection = sqlite3.connect(resolve_path(path_value))
    cursor = connection.cursor()
    cursor.execute("INSERT INTO recognition_history (session_id, phrase, language) VALUES (?, ?, ?)", (session_id, clean_phrase, language))
    cursor.execute(
        """
        INSERT INTO phrase_stats (phrase, usage_count, updated_at)
        VALUES (?, 1, CURRENT_TIMESTAMP)
        ON CONFLICT(phrase) DO UPDATE SET usage_count = usage_count + 1, updated_at = CURRENT_TIMESTAMP
        """,
        (clean_phrase,),
    )
    connection.commit()
    connection.close()


def fetch_history(path_value: str, limit: int = 20) -> dict[str, Any]:
    connection = sqlite3.connect(resolve_path(path_value))
    cursor = connection.cursor()
    cursor.execute(
        """
        SELECT session_id, phrase, language, created_at
        FROM recognition_history
        ORDER BY created_at DESC
        LIMIT ?
        """,
        (limit,),
    )
    rows = cursor.fetchall()
    cursor.execute(
        """
        SELECT phrase, usage_count
        FROM phrase_stats
        ORDER BY usage_count DESC, updated_at DESC
        LIMIT 10
        """
    )
    frequent_rows = cursor.fetchall()
    connection.close()
    return {
        "history": [{"session_id": row[0], "phrase": row[1], "language": row[2], "created_at": row[3]} for row in rows],
        "frequent_phrases": [{"phrase": row[0], "usage_count": row[1]} for row in frequent_rows],
    }


def decode_base64_image(data_url: str) -> np.ndarray:
    _, encoded = data_url.split(",", 1)
    image_bytes = base64.b64decode(encoded)
    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Invalid image data")
    return image


def frame_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def _get_static_hands(min_detection_confidence: float = 0.5):
    global _STATIC_HANDS
    if mp is None:
        return None
    with _STATIC_HANDS_LOCK:
        if _STATIC_HANDS is None:
            _STATIC_HANDS = mp.solutions.hands.Hands(
                static_image_mode=True,
                max_num_hands=1,
                min_detection_confidence=min_detection_confidence,
            )
        return _STATIC_HANDS


def _extract_hand_with_static_mediapipe(
    image: np.ndarray,
    min_detection_confidence: float = 0.5,
    padding: int = 32,
) -> tuple[np.ndarray, bool]:
    if mp is None:
        return center_crop(image), False
    height, width = image.shape[:2]
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    hands = _get_static_hands(min_detection_confidence=min_detection_confidence)
    if hands is None:
        return center_crop(image), False
    results = hands.process(rgb)
    if not results.multi_hand_landmarks:
        return center_crop(image), False
    landmarks = results.multi_hand_landmarks[0]
    x_values = [landmark.x for landmark in landmarks.landmark]
    y_values = [landmark.y for landmark in landmarks.landmark]
    x_min = max(int(min(x_values) * width) - padding, 0)
    y_min = max(int(min(y_values) * height) - padding, 0)
    x_max = min(int(max(x_values) * width) + padding, width)
    y_max = min(int(max(y_values) * height) + padding, height)
    hand_region = image[y_min:y_max, x_min:x_max]
    if hand_region.size == 0:
        return center_crop(image), False
    return hand_region, True


def _crop_from_landmarks(frame: np.ndarray, landmarks, padding: int = 32) -> tuple[np.ndarray, bool]:
    height, width = frame.shape[:2]
    x_values = [landmark.x for landmark in landmarks.landmark]
    y_values = [landmark.y for landmark in landmarks.landmark]
    x_min = max(int(min(x_values) * width) - padding, 0)
    y_min = max(int(min(y_values) * height) - padding, 0)
    x_max = min(int(max(x_values) * width) + padding, width)
    y_max = min(int(max(y_values) * height) + padding, height)
    hand_region = frame[y_min:y_max, x_min:x_max]
    if hand_region.size == 0:
        return center_crop(frame), False
    return hand_region, True


def normalize_landmarks(landmarks) -> np.ndarray:
    points = np.array([[landmark.x, landmark.y, landmark.z] for landmark in landmarks.landmark], dtype=np.float32)
    points -= points[0]
    scale = np.max(np.linalg.norm(points[:, :2], axis=1))
    if scale > 0:
        points /= scale
    return points.flatten()


def image_has_hand(image_path: Path) -> bool:
    image = cv2.imread(str(image_path))
    if image is None:
        return False
    _, hand_detected = _extract_hand_with_static_mediapipe(image)
    return hand_detected


def extract_landmark_vector_from_image(
    image: np.ndarray,
    min_detection_confidence: float = 0.5,
) -> tuple[np.ndarray | None, bool]:
    if mp is None:
        return None, False
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    hands = _get_static_hands(min_detection_confidence=min_detection_confidence)
    if hands is None:
        return None, False
    results = hands.process(rgb)
    if not results.multi_hand_landmarks:
        return None, False
    return normalize_landmarks(results.multi_hand_landmarks[0]), True


def save_mediapipe_crop(
    source_path: Path,
    destination_path: Path,
    image_size: int,
    min_detection_confidence: float = 0.5,
    preserve_original_on_miss: bool = True,
) -> bool:
    image = cv2.imread(str(source_path))
    if image is None:
        return False
    region, hand_detected = _extract_hand_with_static_mediapipe(image, min_detection_confidence=min_detection_confidence)
    if not hand_detected and not preserve_original_on_miss:
        return False
    if not hand_detected:
        region = center_crop(image)
    resized = cv2.resize(region, (image_size, image_size))
    ensure_dir(destination_path.parent)
    return bool(cv2.imwrite(str(destination_path), resized))


def build_dataset_asset_map(path_value: str, labels: list[str]) -> dict[str, str]:
    dataset_dir = resolve_path(path_value)
    cache_path = dataset_dir.parent / f"{dataset_dir.name}_library_assets.json"
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict):
                return {str(key): str(value) for key, value in cached.items()}
        except json.JSONDecodeError:
            pass
    asset_map: dict[str, str] = {}
    if not dataset_dir.exists():
        return asset_map
    for label in labels:
        label_dir = dataset_dir / label
        if not label_dir.exists():
            continue
        candidates = [path for path in sorted(label_dir.iterdir()) if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
        chosen = None
        for candidate in candidates[:40]:
            if image_has_hand(candidate):
                chosen = candidate
                break
        if chosen is None and candidates:
            chosen = candidates[min(len(candidates) // 2, len(candidates) - 1)]
        if chosen is not None:
            asset_map[label] = f"/dataset-samples/{label}/{chosen.name}"
    if asset_map:
        cache_path.write_text(json.dumps(asset_map, indent=2), encoding="utf-8")
    return asset_map


class HandRegionExtractor:
    def __init__(self, config: dict[str, Any]) -> None:
        self.enabled = bool(config.get("enabled", False) and mp is not None)
        self.hands = None
        if self.enabled:
            self.hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=config.get("max_num_hands", 1),
                min_detection_confidence=config.get("min_detection_confidence", 0.55),
                min_tracking_confidence=config.get("min_tracking_confidence", 0.55),
            )

    def extract(self, frame: np.ndarray) -> tuple[np.ndarray, bool]:
        processed = cv2.GaussianBlur(frame, (5, 5), 0)
        if not self.hands:
            return center_crop(processed), False
        rgb = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)
        if not results.multi_hand_landmarks:
            return center_crop(processed), False
        return _crop_from_landmarks(processed, results.multi_hand_landmarks[0])


class HandLandmarkExtractor:
    def __init__(self, config: dict[str, Any]) -> None:
        self.enabled = bool(config.get("enabled", False) and mp is not None)
        self.hands = None
        if self.enabled:
            self.hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=config.get("max_num_hands", 1),
                min_detection_confidence=config.get("min_detection_confidence", 0.55),
                min_tracking_confidence=config.get("min_tracking_confidence", 0.55),
            )

    def extract(self, frame: np.ndarray) -> tuple[np.ndarray | None, bool]:
        if not self.hands:
            return None, False
        processed = cv2.GaussianBlur(frame, (5, 5), 0)
        rgb = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)
        if not results.multi_hand_landmarks:
            return None, False
        return normalize_landmarks(results.multi_hand_landmarks[0]), True


def center_crop(frame: np.ndarray) -> np.ndarray:
    height, width = frame.shape[:2]
    side = min(height, width)
    top = (height - side) // 2
    left = (width - side) // 2
    return frame[top : top + side, left : left + side]


def preprocess_frame(frame: np.ndarray, image_size: int, extractor: HandRegionExtractor) -> tuple[torch.Tensor, bool]:
    hand_region, hand_detected = extractor.extract(frame)
    resized = cv2.resize(hand_region, (image_size, image_size))
    tensor = frame_transform(image_size)(resized)
    return tensor.unsqueeze(0), hand_detected


def preprocess_landmarks(frame: np.ndarray, extractor: HandLandmarkExtractor) -> tuple[torch.Tensor | None, bool]:
    landmark_vector, hand_detected = extractor.extract(frame)
    if not hand_detected or landmark_vector is None:
        return None, False
    tensor = torch.from_numpy(landmark_vector).float().unsqueeze(0)
    return tensor, True


class SessionState:
    def __init__(self, window_size: int, commit_threshold: int, stable_threshold: float, gesture_gap_ms: int) -> None:
        self.buffer: deque[str] = deque(maxlen=window_size)
        self.commit_threshold = commit_threshold
        self.stable_threshold = stable_threshold
        self.gesture_gap_ms = gesture_gap_ms
        self.current_phrase = ""
        self.last_commit_ts = 0.0

    def update(self, label: str, max_phrase_length: int) -> dict[str, Any]:
        if label in {"NO_HAND", "UNCERTAIN"}:
            self.buffer.clear()
            return {"smoothed_label": label, "confidence": 1.0, "committed_label": None, "current_phrase": self.current_phrase.strip()}
        now_ms = time.time() * 1000
        self.buffer.append(label)
        counts = Counter(self.buffer)
        smoothed_label, smoothed_votes = counts.most_common(1)[0]
        confidence = smoothed_votes / max(len(self.buffer), 1)
        committed = None
        if confidence >= self.stable_threshold and smoothed_votes >= self.commit_threshold:
            if now_ms - self.last_commit_ts >= self.gesture_gap_ms:
                committed = smoothed_label
                self.last_commit_ts = now_ms
                self.current_phrase = (self.current_phrase + smoothed_label)[:max_phrase_length]
        return {
            "smoothed_label": smoothed_label,
            "confidence": round(confidence, 4),
            "committed_label": committed,
            "current_phrase": self.current_phrase.strip(),
        }

    def reset(self) -> None:
        self.buffer.clear()
        self.current_phrase = ""
        self.last_commit_ts = 0.0


class SessionRegistry:
    def __init__(self, config: dict[str, Any]) -> None:
        self._config = config
        self._lock = threading.Lock()
        self._sessions: dict[str, SessionState] = {}

    def get(self, session_id: str) -> SessionState:
        with self._lock:
            if session_id not in self._sessions:
                self._sessions[session_id] = SessionState(
                    window_size=self._config["smoothing_window"],
                    commit_threshold=self._config["commit_threshold"],
                    stable_threshold=self._config["stable_threshold"],
                    gesture_gap_ms=self._config["gesture_gap_ms"],
                )
            return self._sessions[session_id]


def translate_text(text: str, language: str) -> str:
    translations = {
        "en": text,
        "hi": {"HELLO": "नमस्ते", "THANK YOU": "धन्यवाद", "YES": "हाँ", "NO": "नहीं"},
        "bn": {"HELLO": "হ্যালো", "THANK YOU": "ধন্যবাদ", "YES": "হ্যাঁ", "NO": "না"},
    }
    if language == "en":
        return text
    return translations.get(language, {}).get(text.strip().upper(), text)


def text_to_sign_units(text: str) -> list[str]:
    return [char for char in text.upper() if char.isalpha() or char.isdigit()]


def sign_svg_data_uri(token: str) -> str:
    canvas = Image.new("RGB", (256, 256), color=(242, 247, 255))
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle((18, 18, 238, 238), radius=32, fill=(20, 33, 61), outline=(255, 196, 0), width=4)
    draw.ellipse((78, 36, 178, 136), fill=(255, 224, 189))
    draw.rounded_rectangle((96, 104, 160, 204), radius=28, fill=(255, 224, 189))
    draw.text((98, 206), token, fill=(255, 255, 255))
    buffer = io.BytesIO()
    canvas.save(buffer, format="PNG")
    return f"data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode('utf-8')}"


class SpeechEngine:
    def __init__(self, config: dict[str, Any], logger: logging.Logger) -> None:
        self.logger = logger
        self.enabled = bool(config.get("enabled", False) and pyttsx3 is not None)
        self._lock = threading.Lock()
        self._engine = None
        if self.enabled:
            try:
                self._engine = pyttsx3.init()
                self._engine.setProperty("rate", config.get("rate", 165))
                self._engine.setProperty("volume", config.get("volume", 0.95))
            except Exception as exc:
                self.logger.warning("TTS disabled: %s", exc)
                self.enabled = False

    def speak(self, text: str) -> bool:
        if not self.enabled or not text.strip():
            return False
        threading.Thread(target=self._speak_sync, args=(text,), daemon=True).start()
        return True

    def _speak_sync(self, text: str) -> None:
        with self._lock:
            try:
                self._engine.say(text)
                self._engine.runAndWait()
            except Exception as exc:
                self.logger.warning("TTS error: %s", exc)
