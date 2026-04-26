from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms

from backend.model import build_model
from backend.utils import ensure_dir, extract_landmark_vector_from_image, load_config, resolve_path, save_mediapipe_crop


class GestureDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, int]], image_size: int, augment: bool) -> None:
        steps: list[object] = [transforms.Resize((image_size, image_size))]
        if augment:
            steps.extend(
                [
                    transforms.RandomRotation(12),
                    transforms.RandomAffine(degrees=0, translate=(0.08, 0.08), scale=(0.92, 1.08)),
                    transforms.RandomHorizontalFlip(p=0.2),
                    transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
                ]
            )
        steps.extend(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        self.samples = samples
        self.transform = transforms.Compose(steps)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image_path, label = self.samples[index]
        image = Image.open(image_path).convert("RGB")
        return self.transform(image), label


class LandmarkDataset(Dataset):
    def __init__(self, samples: list[tuple[torch.Tensor, int]], augment: bool) -> None:
        self.samples = samples
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        vector, label = self.samples[index]
        sample = vector.clone()
        if self.augment:
            sample = sample + torch.randn_like(sample) * 0.01
        return sample, label


def collect_directory_samples(root_dir: Path, labels: list[str]) -> list[tuple[Path, int]]:
    samples: list[tuple[Path, int]] = []
    class_to_index = {label: index for index, label in enumerate(labels)}
    for class_dir in root_dir.iterdir():
        if not class_dir.is_dir() or class_dir.name.startswith("."):
            continue
        if class_dir.name not in class_to_index:
            continue
        for image_path in class_dir.iterdir():
            if image_path.is_file() and image_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                samples.append((image_path, class_to_index[class_dir.name]))
    return samples


def build_mediapipe_cache(
    samples: list[tuple[Path, int]],
    labels: list[str],
    cache_dir: Path,
    image_size: int,
    min_detection_confidence: float,
) -> list[tuple[Path, int]]:
    ensure_dir(cache_dir)
    cached_samples: list[tuple[Path, int]] = []
    total = len(samples)
    for index, (image_path, label_index) in enumerate(samples, start=1):
        class_dir = cache_dir / labels[label_index]
        cached_path = class_dir / f"{image_path.stem}.png"
        if not cached_path.exists():
            save_mediapipe_crop(
                source_path=image_path,
                destination_path=cached_path,
                image_size=image_size,
                min_detection_confidence=min_detection_confidence,
                preserve_original_on_miss=True,
            )
        if cached_path.exists():
            cached_samples.append((cached_path, label_index))
        else:
            cached_samples.append((image_path, label_index))
        if index == 1 or index % 500 == 0 or index == total:
            print(f"cache_progress={index}/{total} saved={len(cached_samples)}", flush=True)
    return cached_samples


def build_landmark_samples(
    samples: list[tuple[Path, int]],
    min_detection_confidence: float,
) -> list[tuple[torch.Tensor, int]]:
    landmark_samples: list[tuple[torch.Tensor, int]] = []
    total = len(samples)
    for index, (image_path, label_index) in enumerate(samples, start=1):
        image = np.array(Image.open(image_path).convert("RGB"))[:, :, ::-1].copy()
        landmark_vector, hand_detected = extract_landmark_vector_from_image(image, min_detection_confidence=min_detection_confidence)
        if hand_detected and landmark_vector is not None:
            landmark_samples.append((torch.from_numpy(landmark_vector).float(), label_index))
        if index == 1 or index % 500 == 0 or index == total:
            print(f"landmark_progress={index}/{total} usable={len(landmark_samples)}", flush=True)
    return landmark_samples


def build_datasets(
    data_dir: Path,
    labels: list[str],
    image_size: int,
    architecture: str,
    use_mediapipe_crops: bool,
    crop_cache_dir: Path,
    crop_min_detection_confidence: float,
) -> tuple[Dataset, Dataset]:
    samples = collect_directory_samples(data_dir, labels)
    if not samples:
        raise RuntimeError(f"No training images found in {data_dir}")
    if architecture == "landmark_mlp":
        samples = build_landmark_samples(samples, min_detection_confidence=crop_min_detection_confidence)
        if not samples:
            raise RuntimeError("No usable hand landmarks found in training images")
        val_size = max(1, int(0.2 * len(samples)))
        train_size = len(samples) - val_size
        generator = torch.Generator().manual_seed(42)
        train_subset, val_subset = random_split(samples, [train_size, val_size], generator=generator)
        train_samples = [samples[index] for index in train_subset.indices]
        val_samples = [samples[index] for index in val_subset.indices]
        return LandmarkDataset(train_samples, augment=True), LandmarkDataset(val_samples, augment=False)
    if use_mediapipe_crops:
        print(f"building_crop_cache=1 cache_dir={crop_cache_dir}", flush=True)
        samples = build_mediapipe_cache(
            samples=samples,
            labels=labels,
            cache_dir=crop_cache_dir,
            image_size=image_size,
            min_detection_confidence=crop_min_detection_confidence,
        )
    val_size = max(1, int(0.2 * len(samples)))
    train_size = len(samples) - val_size
    generator = torch.Generator().manual_seed(42)
    train_subset, val_subset = random_split(samples, [train_size, val_size], generator=generator)
    train_samples = [samples[index] for index in train_subset.indices]
    val_samples = [samples[index] for index in val_subset.indices]
    return GestureDataset(train_samples, image_size=image_size, augment=True), GestureDataset(val_samples, image_size=image_size, augment=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/kaggle/isl-data/isl_dataset")
    parser.add_argument("--labels", default="data/isl_labels.json")
    parser.add_argument("--architecture", choices=["vit", "cnn", "resnet18", "landmark_mlp"], default="resnet18")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--output", default="models/isl_resnet18_finetuned.pt")
    parser.add_argument("--resume-from", default="")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--early-stopping-patience", type=int, default=2)
    parser.add_argument("--freeze-backbone-epochs", type=int, default=1)
    parser.add_argument("--use-mediapipe-crops", action="store_true")
    parser.add_argument("--crop-cache-dir", default="data/cache/mediapipe_isl_dataset")
    parser.add_argument("--crop-min-detection-confidence", type=float, default=0.45)
    return parser.parse_args()


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: str, num_classes: int) -> tuple[float, float, list[list[int]], list[float]]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    confusion_matrix = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)
            logits = model(images)
            loss = criterion(logits, targets)
            predictions = logits.argmax(dim=1)
            total_loss += loss.item() * images.size(0)
            total_correct += (predictions == targets).sum().item()
            total_samples += images.size(0)
            for target, prediction in zip(targets.cpu().tolist(), predictions.cpu().tolist()):
                confusion_matrix[target][prediction] += 1
    per_class_accuracy = []
    for class_index in range(num_classes):
        row_total = sum(confusion_matrix[class_index])
        per_class_accuracy.append(confusion_matrix[class_index][class_index] / row_total if row_total else 0.0)
    return total_loss / max(total_samples, 1), total_correct / max(total_samples, 1), confusion_matrix, per_class_accuracy


def save_confusion_matrix(confusion_matrix: list[list[int]], labels: list[str], output_path: Path) -> None:
    matrix = np.array(confusion_matrix, dtype=np.int64)
    plt.figure(figsize=(14, 14))
    plt.imshow(matrix, interpolation="nearest", cmap="Blues")
    plt.colorbar()
    ticks = np.arange(len(labels))
    plt.xticks(ticks, labels, rotation=90)
    plt.yticks(ticks, labels)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()


def format_seconds(seconds: float) -> str:
    total_seconds = max(0, int(seconds))
    minutes, secs = divmod(total_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


def main() -> None:
    load_config()
    args = parse_args()
    data_dir = resolve_path(args.data_dir)
    labels = json.loads(resolve_path(args.labels).read_text(encoding="utf-8"))
    train_set, val_set = build_datasets(
        data_dir=data_dir,
        labels=labels,
        image_size=args.image_size,
        architecture=args.architecture,
        use_mediapipe_crops=args.use_mediapipe_crops,
        crop_cache_dir=resolve_path(args.crop_cache_dir),
        crop_min_detection_confidence=args.crop_min_detection_confidence,
    )
    pin_memory = torch.cuda.is_available()
    persistent_workers = args.num_workers > 0
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=pin_memory, persistent_workers=persistent_workers)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin_memory, persistent_workers=persistent_workers)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(args.architecture, num_classes=len(labels), image_size=args.image_size, pretrained=args.architecture == "resnet18").to(device)
    if args.architecture == "resnet18" and not args.resume_from and hasattr(model, "freeze_backbone"):
        model.freeze_backbone()
        print("training_mode=frozen_backbone", flush=True)
    optimizer = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad], lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=1)
    criterion = nn.CrossEntropyLoss()
    start_epoch = 0
    best_accuracy = 0.0
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    if args.resume_from:
        checkpoint = torch.load(resolve_path(args.resume_from), map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"], strict=False)
        start_epoch = int(checkpoint.get("epoch", 0))
        best_accuracy = float(checkpoint.get("val_acc", 0.0))
        best_val_loss = float(checkpoint.get("val_loss", float("inf")))
        print(f"resumed_from={resolve_path(args.resume_from)} start_epoch={start_epoch}", flush=True)
    output_path = resolve_path(args.output)
    last_output_path = output_path.with_name(f"{output_path.stem}_last{output_path.suffix}")
    confusion_matrix_path = output_path.with_name(f"{output_path.stem}_confusion_matrix.png")
    total_batches = max(1, len(train_loader))
    log_interval = max(1, total_batches // 20)
    for epoch in range(start_epoch, args.epochs):
        if args.architecture == "resnet18" and hasattr(model, "unfreeze_all") and epoch == args.freeze_backbone_epochs:
            model.unfreeze_all()
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate * 0.5, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=1)
            print("training_mode=full_finetune", flush=True)
        model.train()
        epoch_start = time.perf_counter()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        for batch_index, (images, targets) in enumerate(train_loader, start=1):
            batch_start = time.perf_counter()
            images = images.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * images.size(0)
            predictions = logits.argmax(dim=1)
            total_correct += (predictions == targets).sum().item()
            total_samples += images.size(0)
            if batch_index == 1 or batch_index % log_interval == 0 or batch_index == total_batches:
                elapsed = time.perf_counter() - epoch_start
                remaining = (elapsed / batch_index) * max(total_batches - batch_index, 0)
                print(
                    f"epoch={epoch + 1}/{args.epochs} batch={batch_index}/{total_batches} progress={(batch_index / total_batches) * 100:5.1f}% "
                    f"loss={total_loss / max(total_samples, 1):.4f} acc={total_correct / max(total_samples, 1):.4f} "
                    f"batch_time={time.perf_counter() - batch_start:.2f}s eta={format_seconds(remaining)}",
                    flush=True,
                )
        train_loss = total_loss / max(total_samples, 1)
        train_accuracy = total_correct / max(total_samples, 1)
        val_loss, val_accuracy, confusion_matrix, per_class_accuracy = evaluate(model, val_loader, criterion, device, len(labels))
        scheduler.step(val_loss)
        worst_class_index = min(range(len(per_class_accuracy)), key=lambda index: per_class_accuracy[index])
        print(
            f"epoch={epoch + 1} train_loss={train_loss:.4f} train_acc={train_accuracy:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_accuracy:.4f} lr={optimizer.param_groups[0]['lr']:.6f} "
            f"worst_class={labels[worst_class_index]}:{per_class_accuracy[worst_class_index]:.4f} duration={format_seconds(time.perf_counter() - epoch_start)}"
        )
        checkpoint = {
            "architecture": args.architecture,
            "image_size": args.image_size,
            "labels": labels,
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_acc": train_accuracy,
            "val_loss": val_loss,
            "val_acc": val_accuracy,
            "per_class_accuracy": per_class_accuracy,
            "confusion_matrix": confusion_matrix,
            "model_state_dict": model.state_dict(),
        }
        torch.save(checkpoint, last_output_path)
        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            best_accuracy = val_accuracy
            epochs_without_improvement = 0
            torch.save(checkpoint, output_path)
            save_confusion_matrix(confusion_matrix, labels, confusion_matrix_path)
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= args.early_stopping_patience:
            print(f"early_stopping_triggered=1 patience={args.early_stopping_patience}", flush=True)
            break
    print(f"best_val_acc={best_accuracy:.4f}")
    print(f"saved_model={output_path}")
    print(f"last_model={last_output_path}")


if __name__ == "__main__":
    main()
