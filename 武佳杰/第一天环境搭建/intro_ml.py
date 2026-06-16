from __future__ import annotations

import sys
from pathlib import Path

from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
# 将项目根目录加入模块搜索路径，便于导入 common 目录下的公共工具。
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from common.data_utils import make_cluster_data


def supervised_demo() -> None:
    """监督学习示例：使用逻辑回归完成鸢尾花分类。"""
    # 加载带有真实标签的鸢尾花数据集。
    iris = load_iris()
    # 按分层方式切分训练集和测试集，保证各类别比例基本一致。
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data,
        iris.target,
        test_size=0.2,
        random_state=42,
        stratify=iris.target,
    )
    # 构建逻辑回归分类模型。
    model = LogisticRegression(max_iter=200)
    # 在训练集上拟合模型参数。
    model.fit(X_train, y_train)
    # 用训练完成的模型对测试集做预测。
    pred = model.predict(X_test)

    # 输出监督学习场景下的核心信息，帮助学生理解“特征 + 标签 -> 分类模型”。
    print("=== 监督学习示例：鸢尾花分类 ===")
    print(f"训练集样本数: {len(X_train)}")
    print(f"测试集样本数: {len(X_test)}")
    print(f"分类准确率: {accuracy_score(y_test, pred):.4f}")
    print(f"第一条样本特征: {iris.data[0]}")
    print(f"第一条样本标签: {iris.target[0]}")


def unsupervised_demo() -> None:
    """无监督学习示例：使用 K-means 对数据做自动分组。"""
    # 生成没有直接用于训练标签的聚类样本数据。
    X, _ = make_cluster_data()
    # 设置 4 个簇，演示 K-means 如何发现数据内部结构。
    model = KMeans(n_clusters=4, random_state=42, n_init=10)
    # fit_predict 会在训练完成后直接返回每个样本所属的簇标签。
    labels = model.fit_predict(X)

    # 输出无监督学习的结果，突出“没有人工标签也能发现结构”。
    print("\n=== 无监督学习示例：K-means 聚类 ===")
    print(f"数据形状: {X.shape}")
    print(f"聚类中心:\n{model.cluster_centers_}")
    print(f"前 10 个聚类标签: {labels[:10]}")


if __name__ == "__main__":
    # 先演示监督学习，再演示无监督学习，便于课堂上做对比。
    supervised_demo()
    unsupervised_demo()
