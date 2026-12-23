import csv
import json
from pathlib import Path

import joblib
import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

from data_prepare import prepare_data
from fusion import (
    load_cnn,
    load_bilstm,
    predict_cnn,
    predict_bilstm
)

PROJECT_DIR = Path(__file__).resolve().parent
FUSION_DIR = PROJECT_DIR / "results" / "fusion"
OUTPUT_DIR = PROJECT_DIR / "results" / "final_test"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def evaluate(labels, probs, threshold):
    preds = (probs >= threshold).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(
            f1_score(labels, preds, average="macro", zero_division=0)
        ),
        "auc": float(roc_auc_score(labels, probs))
    }

    return metrics, preds


def save_figures(name, labels, preds, probs):
    fig, ax = plt.subplots(figsize=(6, 5))

    ConfusionMatrixDisplay.from_predictions(
        labels,
        preds,
        labels=[0, 1],
        display_labels=["Negative", "Positive"],
        cmap="Blues",
        ax=ax
    )

    ax.set_title(f"{name} Test Confusion Matrix")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{name}_confusion_matrix.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))

    RocCurveDisplay.from_predictions(labels, probs, ax=ax)
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_title(f"{name} Test ROC")

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{name}_roc.png", dpi=150)
    plt.close(fig)


def save_errors(texts, labels, preds, probs):
    wrong_indices = np.flatnonzero(labels != preds)

    with open(
        OUTPUT_DIR / "fusion_errors.csv",
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        writer = csv.writer(file)
        writer.writerow([
            "sample_index",
            "text",
            "true_label",
            "predicted_label",
            "positive_probability"
        ])

        for index in wrong_indices:
            writer.writerow([
                int(index),
                texts[index],
                int(labels[index]),
                int(preds[index]),
                f"{probs[index]:.6f}"
            ])


def main():
    print("正在准备测试数据……", flush=True)

    (
        _,
        _,
        test_texts,
        _,
        _,
        test_labels
    ) = prepare_data()

    labels = np.array(test_labels)
    print("测试集数量：", len(labels))

    with open(
        FUSION_DIR / "fusion_config.json",
        encoding="utf-8"
    ) as file:
        config = json.load(file)

    threshold = config["threshold"]

    # 加载已经训练好的 LR
    print("正在评估 LR……", flush=True)

    lr_data = joblib.load(FUSION_DIR / "lr_model.joblib")

    X_test = lr_data["vectorizer"].transform(test_texts)
    lr_probs = lr_data["model"].predict_proba(X_test)[:, 1]

    # 加载 TextCNN
    print("正在评估 TextCNN……", flush=True)

    cnn_model, cnn_vocab = load_cnn()
    cnn_probs = predict_cnn(
        cnn_model, cnn_vocab, test_texts, test_labels
    )

    # 加载 BiLSTM
    print("正在评估 BiLSTM，CPU 预测可能需要一些时间……", flush=True)

    lstm_model, lstm_vocab = load_bilstm()
    lstm_probs = predict_bilstm(
        lstm_model, lstm_vocab, test_texts, test_labels
    )

    # 使用验证集确定的权重
    fusion_probs = (
        config["lr_weight"] * lr_probs
        + config["cnn_weight"] * cnn_probs
        + config["bilstm_weight"] * lstm_probs
    )

    results = []

    for name, probs in [
        ("LR", lr_probs),
        ("TextCNN", cnn_probs),
        ("BiLSTM", lstm_probs),
        ("Fusion", fusion_probs)
    ]:
        metrics, preds = evaluate(labels, probs, threshold)

        results.append({"model": name, **metrics})

        print(
            f"{name} | "
            f"Accuracy: {metrics['accuracy']:.4f} | "
            f"Macro-F1: {metrics['macro_f1']:.4f} | "
            f"AUC: {metrics['auc']:.4f}"
        )

        save_figures(name, labels, preds, probs)

        if name == "Fusion":
            save_errors(test_texts, labels, preds, probs)

    with open(
        OUTPUT_DIR / "test_results.csv",
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["model", "accuracy", "macro_f1", "auc"]
        )
        writer.writeheader()
        writer.writerows(results)

    print("测试完成，结果保存至", OUTPUT_DIR)


if __name__ == "__main__":
    main()