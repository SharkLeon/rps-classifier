"""基础训练循环、早停机制、最优权重追踪与训练曲线绘制（流程层 train）。"""

from __future__ import annotations

import copy
import csv
import random
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from rps.common import RunContext, get_logger

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def set_global_seed(seed: int) -> None:
    """固定 Python / NumPy / PyTorch 随机种子，保证训练尽量可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_choice: str) -> torch.device:
    """根据配置选择计算设备（auto 时优先使用 CUDA）。"""
    if device_choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_choice == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("配置要求使用 cuda，但当前环境未检测到可用 GPU")
    return torch.device(device_choice)


def _run_one_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int]],
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float, float]:
    """执行一个训练轮次（optimizer 非空）或验证轮次（optimizer 为 None）。"""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_samples = 0
    y_true: list[int] = []
    y_pred: list[int] = []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            if is_train:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            preds = torch.argmax(logits, dim=1)
            y_true.extend(labels.detach().cpu().tolist())
            y_pred.extend(preds.detach().cpu().tolist())

    avg_loss = total_loss / max(total_samples, 1)
    accuracy = sum(int(t == p) for t, p in zip(y_true, y_pred)) / max(total_samples, 1)
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return avg_loss, accuracy, macro_f1


def _plot_curves(history: list[dict[str, Any]], output_path: Path) -> None:
    """将训练与验证的 Loss / Macro-F1 / Accuracy 曲线保存为 PNG。"""
    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]
    train_f1 = [row["train_macro_f1"] for row in history]
    val_f1 = [row["val_macro_f1"] for row in history]
    val_acc = [row["val_acc"] for row in history]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(epochs, train_loss, marker="o", label="Train Loss")
    axes[0].plot(epochs, val_loss, marker="s", label="Val Loss")
    axes[0].set_title("Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("CrossEntropy Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, train_f1, marker="o", label="Train Macro-F1")
    axes[1].plot(epochs, val_f1, marker="s", label="Val Macro-F1")
    axes[1].plot(epochs, val_acc, marker="^", linestyle="--", label="Val Acc")
    axes[1].set_title("Metric Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def _save_history_csv(history: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not history:
        return
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def train_loop(
    *,
    model: nn.Module,
    train_loader: DataLoader[tuple[torch.Tensor, int]],
    val_loader: DataLoader[tuple[torch.Tensor, int]],
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
    patience: int,
    run_ctx: RunContext,
) -> tuple[dict[str, torch.Tensor], float, int, list[dict[str, Any]]]:
    """执行完整训练循环（CrossEntropyLoss + Adam + 基于验证集 Macro-F1 的早停）。"""
    logger = get_logger("rps.train")
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
    no_improve_count = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        with run_ctx.timer(f"epoch_{epoch}"):
            train_loss, train_acc, train_f1 = _run_one_epoch(
                model, train_loader, criterion, device, optimizer=optimizer
            )
            val_loss, val_acc, val_f1 = _run_one_epoch(
                model, val_loader, criterion, device, optimizer=None
            )

        epoch_sec = run_ctx.stage_timings.get(f"epoch_{epoch}", 0.0)
        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "train_acc": round(train_acc, 5),
            "train_macro_f1": round(train_f1, 5),
            "val_loss": round(val_loss, 5),
            "val_acc": round(val_acc, 5),
            "val_macro_f1": round(val_f1, 5),
            "epoch_seconds": round(epoch_sec, 4),
        }
        history.append(row)

        logger.info(
            "Epoch %02d/%02d | train_loss=%.4f train_f1=%.4f | "
            "val_loss=%.4f val_acc=%.4f val_f1=%.4f | %.2fs",
            epoch,
            epochs,
            train_loss,
            train_f1,
            val_loss,
            val_acc,
            val_f1,
            epoch_sec,
        )

        # 以主指标 Macro-F1 判定最优；同分时取验证集 loss 更低者
        improved = (val_f1 > best_val_f1 + 1e-6) or (
            abs(val_f1 - best_val_f1) <= 1e-6 and val_loss < best_val_loss
        )
        if improved:
            best_val_f1 = val_f1
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            no_improve_count = 0
        else:
            no_improve_count += 1
            if no_improve_count >= patience:
                logger.info(
                    "验证集连续 %d 轮未提升，触发早停（最优在第 %d 轮）", patience, best_epoch
                )
                break

    _save_history_csv(history, run_ctx.run_dir / "history.csv")
    _plot_curves(history, run_ctx.run_dir / "curves.png")
    return best_state, float(best_val_f1), best_epoch, history
