from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

from data_prepare import prepare_data


def main():
    # =========================
    # 1. 获取数据
    # =========================
    (
        train_texts, val_texts, test_texts,
        train_labels, val_labels, test_labels
    ) = prepare_data()

    # =========================
    # 2. TF-IDF 向量化
    # =========================
    vectorizer = TfidfVectorizer(max_features=20000)

    X_train = vectorizer.fit_transform(train_texts)
    X_val = vectorizer.transform(val_texts)

    print("训练特征形状：", X_train.shape)
    print("验证特征形状：", X_val.shape)

    # =========================
    # 3. 训练逻辑回归模型
    # =========================
    model = LogisticRegression(
        max_iter=1000,
        random_state=42
    )

    model.fit(X_train, train_labels)

    # =========================
    # 4. 验证集预测
    # =========================
    val_pred = model.predict(X_val)

    # 正面评论的预测概率
    val_prob = model.predict_proba(X_val)[:, 1]

    # =========================
    # 5. 计算评价指标
    # =========================
    accuracy = accuracy_score(val_labels, val_pred)

    macro_f1 = f1_score(
        val_labels,
        val_pred,
        average="macro"
    )

    auc = roc_auc_score(val_labels, val_prob)

    print("\n===== 验证集评估结果 =====")
    print(f"Accuracy：{accuracy:.4f}")
    print(f"Macro-F1：{macro_f1:.4f}")
    print(f"AUC：{auc:.4f}")

    # =========================
    # 6. 创建图片保存目录
    # =========================
    save_dir = Path(__file__).resolve().parent / "results" / "figures"
    save_dir.mkdir(parents=True, exist_ok=True)

    # =========================
    # 7. 绘制混淆矩阵
    # =========================
    fig, ax = plt.subplots(figsize=(6, 5))

    ConfusionMatrixDisplay.from_predictions(
        val_labels,
        val_pred,
        labels=[0, 1],
        display_labels=["Negative", "Positive"],
        cmap="Blues",
        ax=ax
    )

    ax.set_title("Baseline Confusion Matrix")
    fig.tight_layout()

    fig.savefig(
        save_dir / "baseline_confusion_matrix.png",
        dpi=150
    )

    # =========================
    # 8. 绘制 ROC 曲线
    # =========================
    fig, ax = plt.subplots(figsize=(6, 5))

    RocCurveDisplay.from_predictions(
        val_labels,
        val_prob,
        ax=ax
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray"
    )

    ax.set_title("Baseline ROC Curve")
    fig.tight_layout()

    fig.savefig(
        save_dir / "baseline_roc.png",
        dpi=150
    )

    print("\n图片保存位置：", save_dir)

    plt.show()


if __name__ == "__main__":
    main()