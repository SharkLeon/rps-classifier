"""rps.cli：统一命令行入口（入口层，对应 M2）。

支持通过 `uv run rps ...` 执行全部流程：
- prepare  : 扫描、体检、导出 issues.csv、划分并生成数据快照指纹
- train    : 校验快照、按配置训练指定模型并导出 model_io 模型包
- evaluate : 强校验模型包与快照指纹，生成 JSON/Markdown 报告与混淆矩阵
- compare  : 同一快照下对比多个模型包，生成对比 Markdown 表
- predict  : 单图或目录推理，逐张校验并导出 predictions.csv
- serve    : 启动 FastAPI 动态推理服务与 Web 工作台（X21）
- list     : 查看已注册的组织形式、检查项、划分器与模型清单
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from rps.common import ProjectPaths, RpsError
from rps.data import CHECK_REGISTRY, LAYOUT_REGISTRY, SPLIT_REGISTRY, run_prepare
from rps.evaluate import run_compare, run_evaluate
from rps.infer import run_predict
from rps.models import load_models_config
from rps.train import run_train


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rps",
        description="石头剪刀布（rps-classifier）统一工程化命令行入口",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # prepare
    p_prep = sub.add_parser("prepare", help="运行数据准备流水线（扫描、检查、划分、快照）")
    p_prep.add_argument("dataset", help="数据集名称，如 rps")
    p_prep.add_argument(
        "--allow-errors",
        action="store_true",
        help="允许存在未剔除的 error 级检查项时继续执行（仅用于调试）",
    )

    # train
    p_train = sub.add_parser("train", help="训练指定模型并保存模型包")
    p_train.add_argument(
        "--config",
        default="configs/train/default.yaml",
        help="训练 YAML 配置路径（默认 configs/train/default.yaml）",
    )
    p_train.add_argument("--dataset", default=None, help="覆盖数据集名称")
    p_train.add_argument(
        "--model", default=None, help="覆盖模型名称（如 SimpleCNN / ResNet18 / MobileNetV2）"
    )
    p_train.add_argument("--epochs", type=int, default=None, help="覆盖训练轮数")
    p_train.add_argument("--batch-size", type=int, default=None, help="覆盖 batch size")
    p_train.add_argument("--lr", type=float, default=None, help="覆盖学习率")
    p_train.add_argument("--image-size", type=int, default=None, help="覆盖输入图片尺寸")
    p_train.add_argument("--patience", type=int, default=None, help="覆盖早停耐心轮数")
    p_train.add_argument("--seed", type=int, default=None, help="覆盖随机种子")
    p_train.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default=None, help="覆盖运行设备"
    )
    p_train.add_argument("--no-pretrained", action="store_true", help="强制不使用预训练权重")

    # evaluate
    p_eval = sub.add_parser("evaluate", help="评估单个模型包（先校验快照指纹）")
    p_eval.add_argument("dataset", help="数据集名称，如 rps")
    p_eval.add_argument(
        "--bundle", default=None, help="模型包路径 bundle.pt（省略时自动取本数据集最新训练结果）"
    )
    p_eval.add_argument(
        "--split", choices=("train", "val", "test"), default="test", help="评估切分（默认 test）"
    )
    p_eval.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto", help="运行设备"
    )

    # compare
    p_cmp = sub.add_parser("compare", help="在同一快照下评估并对比多个模型包")
    p_cmp.add_argument("dataset", help="数据集名称，如 rps")
    p_cmp.add_argument("--bundles", nargs="+", required=True, help="多个 bundle.pt 路径")
    p_cmp.add_argument(
        "--split", choices=("train", "val", "test"), default="test", help="评估切分（默认 test）"
    )
    p_cmp.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="运行设备")

    # predict
    p_pred = sub.add_parser("predict", help="使用模型包对单张图片或目录进行推理")
    p_pred.add_argument("--source", required=True, help="图片文件或目录路径")
    p_pred.add_argument("--dataset", default="rps", help="未指定 --bundle 时查找模型包的数据集名")
    p_pred.add_argument("--bundle", default=None, help="模型包路径 bundle.pt")
    p_pred.add_argument(
        "--output", default=None, help="输出 CSV 路径（默认写入运行目录 predictions.csv）"
    )
    p_pred.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto", help="运行设备"
    )

    # serve
    p_serve = sub.add_parser("serve", help="启动 FastAPI 动态推理服务与 Web 交互页面（X21）")
    p_serve.add_argument("--dataset", default="rps", help="数据集名称（默认 rps）")
    p_serve.add_argument(
        "--bundle",
        nargs="+",
        default=None,
        help="可选：显式指定一个或多个 bundle.pt 路径（默认自动扫描每个模型最新训练结果）",
    )
    p_serve.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1）")
    p_serve.add_argument("--port", type=int, default=8000, help="监听端口（默认 8000）")
    p_serve.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto", help="推理运行设备"
    )

    # list
    sub.add_parser("list", help="列出当前已注册的数据组织形式、检查项、划分策略与模型清单")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    paths = ProjectPaths.from_root()
    cmd_text = "rps " + " ".join(argv if argv is not None else sys.argv[1:])

    try:
        if args.command == "prepare":
            result = run_prepare(
                args.dataset,
                paths=paths,
                command_text=cmd_text,
                allow_error_findings=args.allow_errors,
            )
            print(
                f"[prepare 完成] 数据集={result['dataset_name']} 样本总数={result['total_samples']}"
            )
            print(f"  划分数量 : {result['split_totals']}")
            print(f"  训练集均值  : {result['train_mean']}")
            print(f"  训练集标准差: {result['train_std']}")
            print(f"  检查汇总 : {result['severity_counts']}")
            print(f"  快照指纹 : {result['snapshot_fingerprint'][:16]}...")
            print(f"  产物目录 : {result['processed_dir']}")
            print(f"  问题清单 : {result['issues_csv']}")
            return 0

        if args.command == "train":
            overrides = {
                "dataset_name": args.dataset,
                "model_name": args.model,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "image_size": args.image_size,
                "patience": args.patience,
                "seed": args.seed,
                "device": args.device,
            }
            pretrained_override = False if args.no_pretrained else None
            result = run_train(
                paths.resolve(args.config),
                paths=paths,
                overrides=overrides,
                pretrained_override=pretrained_override,
                command_text=cmd_text,
            )
            print(f"[train 完成] 模型={result['model_name']} 设备={result['device']}")
            print(f"  运行轮数     : {result['epochs_ran']} (最优第 {result['best_epoch']} 轮)")
            print(f"  最优 Val F1  : {result['best_val_macro_f1']:.4f}")
            print(f"  参数量       : {result['total_params']:,}")
            print(f"  模型包路径   : {result['bundle_path']}")
            return 0

        if args.command == "evaluate":
            result = run_evaluate(
                args.dataset,
                bundle_path=args.bundle,
                split=args.split,
                device=args.device,
                paths=paths,
                command_text=cmd_text,
            )
            print(f"[evaluate 完成] {result['model_name']} ({result['split']})")
            print(f"  Accuracy     : {result['accuracy']:.4f}")
            print(f"  Macro-F1     : {result['macro_f1']:.4f}")
            print(f"  参数量       : {result['total_params']:,}")
            print(f"  单张平均耗时 : {result['avg_latency_ms']:.2f} ms")
            print(f"  运行目录     : {result['run_dir']}")
            return 0

        if args.command == "compare":
            result = run_compare(
                args.dataset,
                bundle_paths=args.bundles,
                split=args.split,
                device=args.device,
                paths=paths,
            )
            print(f"[compare 完成] 数据集={result['dataset_name']} 切分={result['split']}")
            print(f"  对比 Markdown: {result['compare_md']}")
            print(f"  对比 JSON    : {result['compare_json']}")
            for m in result["models"]:
                print(
                    f"  - {m['model_name']:<12} Acc={m['accuracy']:.4f}  "
                    f"Macro-F1={m['macro_f1']:.4f}  Params={m['total_params']:,}  "
                    f"Latency={m['avg_latency_ms']:.2f}ms"
                )
            return 0

        if args.command == "predict":
            result = run_predict(
                args.source,
                dataset_name=args.dataset,
                bundle_path=args.bundle,
                output_csv=args.output,
                device=args.device,
                paths=paths,
                command_text=cmd_text,
            )
            print(
                f"[predict 完成] 模型={result['model_name']} "
                f"总计={result['total']} (成功 {result['ok']} / 失败 {result['error']})"
            )
            print(f"  输出 CSV: {result['output_csv']}")
            for item in result["results"][:10]:
                if item["status"] == "ok":
                    truth = f" (真实={item['true_class']})" if item["true_class"] else ""
                    print(
                        f"  - {item['path']} -> {item['predicted_class']} "
                        f"(置信度={item['confidence']:.4f}, 原模式={item['raw_mode']}){truth}"
                    )
                else:
                    print(f"  - {item['path']} -> [ERROR] {item['error']}")
            if len(result["results"]) > 10:
                print(f"  ... 共 {len(result['results'])} 条，完整结果请查看 CSV")
            return 0

        if args.command == "serve":
            import uvicorn

            from rps.web import create_app

            app = create_app(
                dataset_name=args.dataset,
                bundle_paths=args.bundle,
                device=args.device,
                paths=paths,
            )
            print(f"[serve 启动] 访问地址: http://{args.host}:{args.port}")
            print(f"[serve 启动] API 文档: http://{args.host}:{args.port}/docs")
            uvicorn.run(app, host=args.host, port=args.port)
            return 0

        if args.command == "list":
            models_cfg = load_models_config(paths)
            print("已注册的数据组织形式:", LAYOUT_REGISTRY.names())
            print("已注册的数据检查项  :", CHECK_REGISTRY.names())
            print("已注册的数据集划分器:", SPLIT_REGISTRY.names())
            print("模型清单 (configs/models.yaml):")
            for name, spec in models_cfg.items():
                status = "启用" if spec.enabled else "停用"
                print(
                    f"  - {name:<12} [{status}] 默认尺寸={spec.default_image_size} "
                    f"预训练={spec.pretrained} | {spec.description}"
                )
            return 0

    except RpsError as exc:
        print(f"[错误] {exc}", file=sys.stderr)
        return 1

    parser.error(f"未知命令: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
