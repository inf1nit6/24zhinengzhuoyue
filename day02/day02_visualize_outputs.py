from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"


def parse_metrics_report(path: Path) -> dict[str, float]:
    """从文本报告中解析出需要绘图的指标。"""
    text = path.read_text(encoding="utf-8")
    # 逐行清洗，便于处理“键在一行、值在下一行”的格式。
    lines = [line.strip() for line in text.splitlines()]
    metrics: dict[str, float] = {}
    target_keys = {"accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro"}

    for index, line in enumerate(lines):
        # 只处理形如“accuracy:”这样的键名行。
        if not line.endswith(":"):
            continue
        key = line[:-1].strip()
        if key not in target_keys:
            continue
        if index + 1 >= len(lines):
            continue
        value = lines[index + 1].strip()
        try:
            metrics[key] = float(value)
        except ValueError:
            continue
    return metrics


def plot_logistic_metrics(metrics: dict[str, float]) -> None:
    """将逻辑回归多个评价指标绘制为柱状图。"""
    labels = ["accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro"]
    values = [metrics.get(label, 0.0) for label in labels]
    # display_labels 用于控制图表中更友好的换行显示。
    display_labels = ["Accuracy", "Balanced\nAccuracy", "Precision\nMacro", "Recall\nMacro", "F1\nMacro"]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(display_labels, values, color=["#4c78a8", "#72b7b2", "#f58518", "#54a24b", "#e45756"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("score")
    ax.set_title("Logistic Regression Metrics")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.015,
            f"{value:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "logistic_regression_metrics.png", dpi=200)
    plt.close(fig)


def plot_svm_confusion_matrix(path: Path) -> None:
    """根据混淆矩阵 CSV 绘制热力图。"""
    df = pd.read_csv(path)
    labels = [str(col) for col in df.columns]

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    # 用颜色深浅表示分类数量大小。
    im = ax.imshow(df.values, cmap="Blues")
    ax.set_title("SVM Confusion Matrix")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)

    # 为了让深色和浅色单元格中的数字都清晰可见，这里动态切换文字颜色。
    max_value = df.values.max()
    for row in range(df.shape[0]):
        for col in range(df.shape[1]):
            value = int(df.iloc[row, col])
            color = "white" if value > max_value * 0.5 else "black"
            ax.text(col, row, str(value), ha="center", va="center", color=color, fontsize=9)

    fig.colorbar(im, ax=ax, shrink=0.85)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "svm_confusion_matrix_heatmap.png", dpi=200)
    plt.close(fig)


def plot_error_samples(path: Path) -> None:
    """将错误样本的预测置信度绘制为柱状图。"""
    df = pd.read_csv(path)
    # 若没有错误样本，则无需生成图像。
    if df.empty:
        return

    df = df.copy()
    # 将真实标签与预测标签拼成“真值->预测值”的形式，便于横轴展示。
    df["sample"] = df.apply(lambda row: f"{int(row['true_label'])}->{int(row['pred_label'])}", axis=1)

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(df["sample"], df["confidence"], color="#dd8452")
    ax.set_title("SVM Error Sample Confidence")
    ax.set_xlabel("True -> Predicted")
    ax.set_ylabel("confidence")
    ax.set_ylim(0, max(1.0, float(df["confidence"].max()) + 0.1))
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    for bar, value in zip(bars, df["confidence"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            float(value) + 0.015,
            f"{float(value):.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "svm_error_confidence.png", dpi=200)
    plt.close(fig)


def main() -> None:
    """读取 Day02 输出文件并生成配套可视化图像。"""
    logistic_report_path = OUTPUT_DIR / "logistic_regression_report.txt"
    svm_confusion_path = OUTPUT_DIR / "svm_confusion_matrix.csv"
    svm_error_path = OUTPUT_DIR / "svm_error_samples.csv"

    # 在绘图前先检查输入文件是否齐全，避免后续读取时报错不明确。
    if not logistic_report_path.exists():
        raise FileNotFoundError(f"未找到文件: {logistic_report_path}")
    if not svm_confusion_path.exists():
        raise FileNotFoundError(f"未找到文件: {svm_confusion_path}")
    if not svm_error_path.exists():
        raise FileNotFoundError(f"未找到文件: {svm_error_path}")

    # 依次生成逻辑回归指标图、SVM 混淆矩阵热力图和错误样本置信度图。
    metrics = parse_metrics_report(logistic_report_path)
    plot_logistic_metrics(metrics)
    plot_svm_confusion_matrix(svm_confusion_path)
    plot_error_samples(svm_error_path)

    print("=== Day02 输出结果可视化完成 ===")
    print(f"- {OUTPUT_DIR / 'logistic_regression_metrics.png'}")
    print(f"- {OUTPUT_DIR / 'svm_confusion_matrix_heatmap.png'}")
    print(f"- {OUTPUT_DIR / 'svm_error_confidence.png'}")


if __name__ == "__main__":
    main()
