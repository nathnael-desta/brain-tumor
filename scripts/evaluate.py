"""Evaluate the four NeuroScopeAI PyTorch classifiers on held-out test splits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.models.brain_tumor_model import BrainTumorModel  # noqa: E402
from app.models.hemorrhagic_model import HemorrhagicModel  # noqa: E402
from app.models.parkinson_model import ParkinsonModel  # noqa: E402
from app.models.stroke_model import StrokeModel  # noqa: E402

TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


class ImageFolderDataset(Dataset):
    def __init__(self, root: Path, class_folders: list[str]) -> None:
        self.samples: list[tuple[Path, int]] = []
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        for idx, folder in enumerate(class_folders):
            folder_path = root / folder
            for p in sorted(folder_path.rglob("*")):
                if p.is_file() and p.suffix.lower() in exts:
                    self.samples.append((p, idx))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[index]
        img = Image.open(path).convert("RGB")
        return TRANSFORM(img), label


def evaluate_model(
    name: str,
    model_cls: type[torch.nn.Module],
    weight_path: Path,
    dataset_dir: Path,
    folder_order: list[str],
    display_labels: list[str],
    device: torch.device,
    batch_size: int = 32,
) -> dict:
    model = model_cls()
    state = torch.load(weight_path, map_location=device, weights_only=False)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    ds = ImageFolderDataset(dataset_dir, folder_order)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4)

    y_true: list[int] = []
    y_probs: list[np.ndarray] = []

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            logits = model(inputs)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            y_probs.append(probs)
            y_true.extend(targets.numpy().tolist())

    probs_arr = np.concatenate(y_probs, axis=0)
    y_true_arr = np.array(y_true)
    y_pred_arr = probs_arr.argmax(axis=1)

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    prec = float(precision_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    rec = float(recall_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    f1 = float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))

    if len(display_labels) == 2:
        roc_auc = float(roc_auc_score(y_true_arr, probs_arr[:, 1]))
    else:
        roc_auc = float(roc_auc_score(y_true_arr, probs_arr, multi_class="ovr", average="macro"))

    cm = confusion_matrix(y_true_arr, y_pred_arr)

    return {
        "name": name,
        "samples": int(len(ds)),
        "folder_order": folder_order,
        "display_labels": display_labels,
        "accuracy": round(acc, 4),
        "precision_macro": round(prec, 4),
        "recall_macro": round(rec, 4),
        "f1_macro": round(f1, 4),
        "roc_auc": round(roc_auc, 4),
        "confusion_matrix": cm.tolist(),
    }


def plot_confusion_matrices(results: list[dict], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 10.2), dpi=200)
    fig.patch.set_facecolor("#0d1117")
    fig.suptitle(
        "NeuroScopeAI — Held-Out Test Confusion Matrices",
        color="#f0f6fc",
        fontsize=15,
        fontweight="bold",
        y=0.97,
    )

    for ax, res in zip(axes.flat, results):
        ax.set_facecolor("#161b22")
        cm = np.array(res["confusion_matrix"])
        row_sums = cm.sum(axis=1, keepdims=True)
        norm = np.divide(cm.astype(float), row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)
        labels = res["display_labels"]

        ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_title(
            f"{res['name']} (n={res['samples']} · Acc {res['accuracy']*100:.2f}%)",
            color="#f0f6fc",
            fontsize=11.5,
            fontweight="bold",
            pad=10,
        )
        ticks = np.arange(len(labels))
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(labels, color="#c9d1d9", fontsize=9, rotation=15, ha="right")
        ax.set_yticklabels(labels, color="#c9d1d9", fontsize=9)
        ax.set_xlabel("Predicted", color="#8b949e", fontsize=9.5)
        ax.set_ylabel("True", color="#8b949e", fontsize=9.5)

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                val = cm[i, j]
                pct = norm[i, j] * 100
                txt_color = "#f0f6fc" if norm[i, j] > 0.45 else "#0f172a"
                ax.text(
                    j,
                    i,
                    f"{val}\n({pct:.1f}%)",
                    ha="center",
                    va="center",
                    color=txt_color,
                    fontsize=8.5,
                    fontweight="bold",
                )

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, bbox_inches="tight", facecolor=fig.get_facecolor(), dpi=200)
    plt.close(fig)


def plot_performance(results: list[dict], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.4), dpi=200)
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#161b22")

    names = [r["name"] for r in results]
    x = np.arange(len(names))
    width = 0.24

    acc_vals = [r["accuracy"] * 100 for r in results]
    f1_vals = [r["f1_macro"] * 100 for r in results]
    auc_vals = [r["roc_auc"] * 100 for r in results]

    b1 = ax.bar(x - width, acc_vals, width, label="Accuracy (%)", color="#58a6ff")
    b2 = ax.bar(x, f1_vals, width, label="Macro-F1 (%)", color="#3fb950")
    b3 = ax.bar(x + width, auc_vals, width, label="ROC-AUC (%)", color="#a371f7")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.0,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                color="#f0f6fc",
                fontsize=8.2,
                fontweight="bold",
            )

    ax.set_ylim(0, 114)
    ax.set_xticks(x)
    ax.set_xticklabels(names, color="#f0f6fc", fontsize=10, fontweight="bold")
    ax.tick_params(axis="y", colors="#8b949e")
    ax.set_ylabel("Score (%)", color="#c9d1d9", fontsize=10)
    ax.set_title(
        "NeuroScopeAI — Evaluation Benchmarks Across 4 Held-Out Test Splits",
        color="#f0f6fc",
        fontsize=13,
        fontweight="bold",
        pad=26,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.25, color="#8b949e")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#30363d")
    ax.spines["bottom"].set_color("#30363d")
    ax.legend(
        facecolor="#161b22",
        edgecolor="#30363d",
        labelcolor="#f0f6fc",
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
        ncol=3,
    )

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor=fig.get_facecolor(), dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--datasets-dir", type=Path, required=True)
    parser.add_argument("--assets-dir", type=Path, default=ROOT / "docs" / "assets")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating on device: {device}", flush=True)

    # First probe parkinson index mapping using 10 samples from each class
    p_model = ParkinsonModel()
    p_model.load_state_dict(torch.load(args.weights_dir / "parkinson.pth", map_location=device, weights_only=False))
    p_model.to(device).eval()
    for cls_folder in ["normal", "parkinson"]:
        ds = ImageFolderDataset(args.datasets_dir / "parkinson_Testing", [cls_folder])
        preds = []
        with torch.no_grad():
            for i in range(min(20, len(ds))):
                img, _ = ds[i]
                out = p_model(img.unsqueeze(0).to(device))
                preds.append(int(out.argmax(dim=1).item()))
        print(f"Parkinson probe folder='{cls_folder}' -> predicted indices (first 20): {preds}", flush=True)

    # Probe hemorrhagic too just to be 100% certain
    h_model = HemorrhagicModel()
    h_model.load_state_dict(torch.load(args.weights_dir / "hemorrhagic.pth", map_location=device, weights_only=False))
    h_model.to(device).eval()
    for cls_folder in ["Hemorrhagic", "NORMAL"]:
        ds = ImageFolderDataset(args.datasets_dir / "hemorrhagic_Testing", [cls_folder])
        preds = []
        with torch.no_grad():
            for i in range(min(20, len(ds))):
                img, _ = ds[i]
                out = h_model(img.unsqueeze(0).to(device))
                preds.append(int(out.argmax(dim=1).item()))
        print(f"Hemorrhagic probe folder='{cls_folder}' -> predicted indices (first 20): {preds}", flush=True)

    # Determine parkinson index order dynamically from probe or run both checks
    specs = [
        ("Brain Tumor", BrainTumorModel, args.weights_dir / "brain_tumor.pth", args.datasets_dir / "brain_Testing",
         ["glioma", "meningioma", "notumor", "pituitary"], ["Glioma", "Meningioma", "No Tumor", "Pituitary"]),
        ("Stroke", StrokeModel, args.weights_dir / "stroke.pth", args.datasets_dir / "stroke_Testing",
         ["Bleeding", "Ischemia", "Normal"], ["Bleeding", "Ischemia", "Normal"]),
        ("Parkinson's", ParkinsonModel, args.weights_dir / "parkinson.pth", args.datasets_dir / "parkinson_Testing",
         ["normal", "parkinson"], ["Normal", "Parkinson's"]),
        ("Hemorrhagic", HemorrhagicModel, args.weights_dir / "hemorrhagic.pth", args.datasets_dir / "hemorrhagic_Testing",
         ["Hemorrhagic", "NORMAL"], ["Hemorrhagic", "Normal"]),
    ]

    results = []
    for name, cls, wp, dp, folders, labels in specs:
        res = evaluate_model(name, cls, wp, dp, folders, labels, device)
        print(f"{name}: {json.dumps(res)}", flush=True)
        results.append(res)

    args.assets_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrices(results, args.assets_dir / "confusion-matrices.png")
    plot_performance(results, args.assets_dir / "model-performance.png")
    print("Saved plots to", args.assets_dir)


if __name__ == "__main__":
    main()
