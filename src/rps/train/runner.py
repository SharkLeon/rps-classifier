"""训练总编排入口（流程层 train，对应 M5）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from torch.utils.data import DataLoader

from rps.common import DataIntegrityError, ProjectPaths, RunContext, dump_yaml, get_logger
from rps.data import load_dataset_config, load_snapshot, load_split_csv, verify_snapshot
from rps.model_io import build_eval_transform, build_preprocess_spec, save_bundle
from rps.models import build_model, count_parameters
from rps.train.augment import build_train_transform
from rps.train.config import TrainConfig, load_train_config
from rps.train.dataset import RpsSplitDataset
from rps.train.loop import resolve_device, set_global_seed, train_loop


def run_train(
    config_path: str | Path,
    *,
    paths: ProjectPaths | None = None,
    overrides: dict[str, Any] | None = None,
    pretrained_override: bool | None = None,
    command_text: str | None = None,
) -> dict[str, Any]:
    """根据训练配置文件完成：核对快照 -> 构建模型 -> 训练 -> 保存最优模型包。"""
    project_paths = paths or ProjectPaths.from_root()
    logger = get_logger("rps.train")

    train_cfg: TrainConfig = load_train_config(config_path, overrides=overrides)
    dataset_cfg = load_dataset_config(train_cfg.dataset_name, project_paths)
    raw_dir = project_paths.resolve(dataset_cfg.raw_dir)
    processed_dir = project_paths.resolve(dataset_cfg.processed_dir)

    cmd_str = command_text or f"rps train --config {config_path} --model {train_cfg.model_name}"
    with RunContext(
        stage="train",
        dataset_name=train_cfg.dataset_name,
        tag=train_cfg.model_name,
        command_text=cmd_str,
        paths=project_paths,
        config_fingerprint=train_cfg.config_fingerprint,
    ) as run_ctx:
        # 1. 读取并强校验数据快照完整性（绝不在篡改数据上训练）
        with run_ctx.timer("verify_snapshot"):
            snapshot = load_snapshot(processed_dir / "snapshot.json")
            split_records = load_split_csv(processed_dir / "split.csv")
            verify_snapshot(
                snapshot,
                raw_dir,
                splits_filter={"train", "val"},
                split_records=split_records,
            )

        train_records = [r for r in split_records if r.split == "train"]
        val_records = [r for r in split_records if r.split == "val"]
        if not train_records or not val_records:
            raise DataIntegrityError("train 或 val 切分为空，无法开始训练")

        class_names = tuple(snapshot["class_names"])
        set_global_seed(train_cfg.seed)
        device = resolve_device(train_cfg.device)

        # 2. 懒加载构建模型（输入尺寸和学习率若训练配置未指定，则沿用模型清单默认值）
        with run_ctx.timer("build_model"):
            model, model_spec, model_kwargs = build_model(
                train_cfg.model_name,
                num_classes=len(class_names),
                paths=project_paths,
                pretrained=pretrained_override,
                in_channels=dataset_cfg.expected_channels,
                require_enabled=True,
            )
            model.to(device)
        total_params, trainable_params = count_parameters(model)

        image_size = train_cfg.image_size or model_spec.default_image_size
        lr = train_cfg.lr if train_cfg.lr is not None else model_spec.recommended_lr

        # 3. 统一计算预处理方案（模型声明 × 仅训练集统计）
        preprocess = build_preprocess_spec(
            image_size=image_size,
            in_channels=dataset_cfg.expected_channels,
            use_imagenet_norm=model_spec.use_imagenet_norm,
            train_mean=snapshot["train_mean"],
            train_std=snapshot["train_std"],
        )

        # 4. 组装训练（含配置化增强）与验证（无增强）DataLoader
        train_transform = build_train_transform(
            preprocess,
            train_cfg.augmentations,
            file_label=Path(config_path).name,
        )
        val_transform = build_eval_transform(preprocess)

        train_ds = RpsSplitDataset(
            train_records,
            raw_dir,
            in_channels=preprocess.in_channels,
            transform=train_transform,
        )
        val_ds = RpsSplitDataset(
            val_records,
            raw_dir,
            in_channels=preprocess.in_channels,
            transform=val_transform,
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=train_cfg.batch_size,
            shuffle=True,
            num_workers=train_cfg.num_workers,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=train_cfg.batch_size,
            shuffle=False,
            num_workers=train_cfg.num_workers,
        )

        # 保存本次生效的完整配置，方便事后追溯
        effective_cfg = dict(train_cfg.raw_dict)
        effective_cfg["resolved_image_size"] = image_size
        effective_cfg["resolved_lr"] = lr
        effective_cfg["resolved_device"] = str(device)
        effective_cfg["resolved_pretrained"] = bool(model_kwargs.get("pretrained", False))
        dump_yaml(effective_cfg, run_ctx.run_dir / "effective_train_config.yaml")

        logger.info(
            "模型=%s | 设备=%s | 尺寸=%d | lr=%g | batch=%d | epochs=%d | "
            "参数量=%d | train=%d val=%d",
            train_cfg.model_name,
            device,
            image_size,
            lr,
            train_cfg.batch_size,
            train_cfg.epochs,
            total_params,
            len(train_records),
            len(val_records),
        )

        # 5. 执行训练循环并恢复最优权重
        best_state, best_val_f1, best_epoch, history = train_loop(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            epochs=train_cfg.epochs,
            lr=lr,
            weight_decay=train_cfg.weight_decay,
            patience=train_cfg.patience,
            run_ctx=run_ctx,
        )
        model.load_state_dict(best_state, strict=True)

        # 6. 通过共享模块 model_io 保存完整模型包
        bundle_path = save_bundle(
            run_ctx.run_dir / "bundle.pt",
            model=model,
            model_name=train_cfg.model_name,
            model_kwargs=model_kwargs,
            class_names=class_names,
            preprocess=preprocess,
            dataset_name=train_cfg.dataset_name,
            data_snapshot_fingerprint=snapshot["fingerprint"],
            train_config_fingerprint=train_cfg.config_fingerprint,
            git_commit=run_ctx.git_commit,
            best_val_metric=best_val_f1,
            extra_meta={
                "best_epoch": best_epoch,
                "total_params": total_params,
                "trainable_params": trainable_params,
                "epochs_ran": len(history),
                "image_size": image_size,
                "lr": lr,
                "device": str(device),
            },
        )

        summary: dict[str, Any] = {
            "dataset_name": train_cfg.dataset_name,
            "model_name": train_cfg.model_name,
            "run_dir": str(run_ctx.run_dir),
            "bundle_path": str(bundle_path),
            "best_epoch": best_epoch,
            "best_val_macro_f1": round(best_val_f1, 5),
            "epochs_ran": len(history),
            "total_params": total_params,
            "trainable_params": trainable_params,
            "device": str(device),
            "snapshot_fingerprint": snapshot["fingerprint"],
            "train_config_fingerprint": train_cfg.config_fingerprint,
        }
        (run_ctx.run_dir / "train_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        run_ctx.extra_meta = summary
        return summary
