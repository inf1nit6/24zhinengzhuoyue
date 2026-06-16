from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parent
# 鸢尾花 CSV 数据文件位置。
DATA_FILE = ROOT / "data" / "iris.csv"
# 图像和统计结果的输出目录。
OUTPUT_DIR = ROOT / "outputs"

# 数值标签到类别名称的映射，便于图表显示。
LABEL_NAMES = {
    0: "setosa",
    1: "versicolor",
    2: "virginica",
}


def load_data() -> pd.DataFrame:
    """读取数据并补充可读的类别名称列。"""
    df = pd.read_csv(DATA_FILE)
    # 将整数标签映射为字符串类别名，方便后续分组和绘图。
    df["species"] = df["label"].map(LABEL_NAMES)
    return df


def save_feature_summary(df: pd.DataFrame, feature_cols: list[str]) -> None:
    """保存特征总体统计信息和按类别的均值统计。"""
    # describe() 给出均值、标准差、分位数等基础统计量。
    summary = df[feature_cols].describe().round(3)
    summary.to_csv(OUTPUT_DIR / "feature_summary.csv", encoding="utf-8-sig")

    # 按类别分组后求均值，用于比较不同花种的整体特征差异。
    class_means = df.groupby("species")[feature_cols].mean().round(3)
    class_means.to_csv(OUTPUT_DIR / "class_feature_means.csv", encoding="utf-8-sig")

    print("已保存统计结果:")
    print(f"- {OUTPUT_DIR / 'feature_summary.csv'}")
    print(f"- {OUTPUT_DIR / 'class_feature_means.csv'}")


def plot_histograms(df: pd.DataFrame, feature_cols: list[str]) -> None:
    """绘制每个特征的直方图，观察分布形态。"""
    # 2x2 子图布局，正好对应鸢尾花的 4 个数值特征。
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()

    for ax, col in zip(axes, feature_cols):
        # 在同一张图里叠加三个类别的直方图，方便横向比较。
        for species in LABEL_NAMES.values():
            ax.hist(
                df.loc[df["species"] == species, col],
                bins=12,
                alpha=0.5,
                label=species,
            )
        ax.set_title(f"{col} distribution")
        ax.set_xlabel(col)
        ax.set_ylabel("count")
        ax.legend(fontsize=8)

    # 自动调整布局，避免标题和坐标轴重叠。
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "feature_histograms.png", dpi=200)
    plt.close(fig)


def plot_boxplots(df: pd.DataFrame, feature_cols: list[str]) -> None:
    """绘制箱线图，观察中位数、离散程度和异常值。"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()
    # 固定类别顺序，保证各个特征图的横轴顺序一致。
    species_order = list(LABEL_NAMES.values())

    for ax, col in zip(axes, feature_cols):
        # 每个特征分别收集三个类别的样本数据。
        data = [df.loc[df["species"] == species, col] for species in species_order]
        ax.boxplot(data, tick_labels=species_order)
        ax.set_title(f"{col} by species")
        ax.set_ylabel(col)
        ax.tick_params(axis="x", rotation=15)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "feature_boxplots.png", dpi=200)
    plt.close(fig)


def plot_scatter(df: pd.DataFrame) -> None:
    """绘制二维散点图，直观看类别之间是否可分。"""
    # 为不同花种指定固定颜色，避免颜色含义混乱。
    colors = {
        "setosa": "#1f77b4",
        "versicolor": "#ff7f0e",
        "virginica": "#2ca02c",
    }
    fig, ax = plt.subplots(figsize=(8, 6))
    for species, color in colors.items():
        # 取出当前类别的样本子集，用萼片长度和花瓣长度做二维展示。
        subset = df[df["species"] == species]
        ax.scatter(
            subset["sepal length (cm)"],
            subset["petal length (cm)"],
            label=species,
            alpha=0.8,
            s=45,
            color=color,
        )

    ax.set_title("Sepal length vs petal length")
    ax.set_xlabel("sepal length (cm)")
    ax.set_ylabel("petal length (cm)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "feature_scatter.png", dpi=200)
    plt.close(fig)


def plot_heatmap(df: pd.DataFrame, feature_cols: list[str]) -> None:
    """绘制特征相关性热力图。"""
    # 计算特征两两之间的皮尔逊相关系数。
    corr = df[feature_cols].corr().round(3)
    corr.to_csv(OUTPUT_DIR / "correlation_matrix.csv", encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(8, 6))
    # 使用颜色深浅展示相关性的强弱和正负方向。
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(feature_cols)))
    ax.set_xticklabels(feature_cols, rotation=30, ha="right")
    ax.set_yticks(range(len(feature_cols)))
    ax.set_yticklabels(feature_cols)
    ax.set_title("Feature correlation heatmap")

    # 在热力图单元格中直接写出数值，方便课堂讲解。
    for row in range(len(feature_cols)):
        for col in range(len(feature_cols)):
            ax.text(
                col,
                row,
                f"{corr.iloc[row, col]:.2f}",
                ha="center",
                va="center",
                color="black",
                fontsize=9,
            )

    fig.colorbar(im, ax=ax, shrink=0.85)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=200)
    plt.close(fig)

    print(f"- {OUTPUT_DIR / 'correlation_matrix.csv'}")
    print(f"- {OUTPUT_DIR / 'correlation_heatmap.png'}")


def plot_class_mean_heatmap(df: pd.DataFrame, feature_cols: list[str]) -> None:
    """绘制按类别平均特征值热力图。"""
    # 先计算每个类别在各特征上的平均值。
    class_means = df.groupby("species")[feature_cols].mean().round(3)
    # 为了让不同量纲的特征可以放在同一色阶下对比，这里做列内归一化。
    normalized = class_means.copy()
    for col in normalized.columns:
        col_min = normalized[col].min()
        col_max = normalized[col].max()
        if col_max > col_min:
            normalized[col] = (normalized[col] - col_min) / (col_max - col_min)
        else:
            normalized[col] = 0.0

    fig, ax = plt.subplots(figsize=(10, 4.8))
    im = ax.imshow(normalized.values, cmap="YlOrRd", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(feature_cols)))
    ax.set_xticklabels(feature_cols, rotation=25, ha="right")
    ax.set_yticks(range(len(class_means.index)))
    ax.set_yticklabels(class_means.index)
    ax.set_title("Class feature mean heatmap")

    # 热力图中显示原始均值，便于学生同时看到“颜色强弱”和“具体数值”。
    for row in range(len(class_means.index)):
        for col in range(len(feature_cols)):
            ax.text(
                col,
                row,
                f"{class_means.iloc[row, col]:.2f}",
                ha="center",
                va="center",
                color="black",
                fontsize=9,
            )

    fig.colorbar(im, ax=ax, shrink=0.85, label="normalized mean")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "class_feature_heatmap.png", dpi=200)
    plt.close(fig)

    print(f"- {OUTPUT_DIR / 'class_feature_heatmap.png'}")


def main() -> None:
    """执行 Day01 的特征统计与可视化任务。"""
    # 如果输出目录不存在则自动创建。
    OUTPUT_DIR.mkdir(exist_ok=True)
    df = load_data()
    # 自动筛出真正用于分析的数值特征列。
    feature_cols = [col for col in df.columns if col not in {"label", "species"}]

    print("=== Day01 特征可视化分析 ===")
    print(f"数据文件: {DATA_FILE}")
    print(f"样本数: {len(df)}")
    print(f"特征列: {feature_cols}")
    print("类别分布:")
    print(df["species"].value_counts().sort_index().to_string())

    save_feature_summary(df, feature_cols)
    plot_histograms(df, feature_cols)
    plot_boxplots(df, feature_cols)
    plot_scatter(df)
    plot_heatmap(df, feature_cols)
    plot_class_mean_heatmap(df, feature_cols)

    # 汇总输出文件路径，方便教师或学生直接查看结果图。
    print("已保存图像结果:")
    print(f"- {OUTPUT_DIR / 'feature_histograms.png'}")
    print(f"- {OUTPUT_DIR / 'feature_boxplots.png'}")
    print(f"- {OUTPUT_DIR / 'feature_scatter.png'}")
    print(f"- {OUTPUT_DIR / 'correlation_heatmap.png'}")
    print(f"- {OUTPUT_DIR / 'class_feature_heatmap.png'}")
    print("分析完成，可结合图像讲解特征分布、类别差异与特征相关性。")


if __name__ == "__main__":
    main()
