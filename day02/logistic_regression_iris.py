from __future__ import annotations

import sys
from pathlib import Path

from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
# 补充项目根目录到搜索路径，便于导入 common 工具模块。
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from common.data_utils import ensure_dir, load_iris_split
from common.metrics_utils import classification_metrics, write_report


def main() -> None:
    """训练逻辑回归模型并输出分类结果。"""
    # 读取已经封装好的鸢尾花训练集和测试集。
    X_train, X_test, y_train, y_test = load_iris_split()
    # 构建逻辑回归模型，max_iter 用于避免迭代次数不足导致未收敛。
    model = LogisticRegression(max_iter=500, C=1.0)
    # 使用训练集拟合模型参数。
    model.fit(X_train, y_train)
    # 在测试集上做预测。
    pred = model.predict(X_test)

    # 统一计算准确率、宏平均指标和分类报告。
    metrics = classification_metrics(y_test, pred)
    print("=== 逻辑回归分类结果 ===")
    print(f"准确率: {metrics['accuracy']}")
    print(metrics["report"])

    # 创建输出目录，并将结果写入文本报告中。
    output_dir = ensure_dir(Path(__file__).resolve().parent / "outputs")
    write_report(metrics, output_dir / "logistic_regression_report.txt")
    print(f"结果已保存到: {output_dir}")


if __name__ == "__main__":
    main()
