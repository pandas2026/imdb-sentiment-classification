import csv
import json
from pathlib import Path

import joblib
import numpy as np
import torch

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_prepare import prepare_data
from textcnn import TextCNN, make_loader as cnn_loader
from bilstm import BiLSTM, make_loader as lstm_loader


# =========================
# 1. 路径设置
# =========================

PROJECT_DIR = Path(__file__).resolve().parent

CNN_PATH = PROJECT_DIR / "results" / "models" / "textcnn_best.pt"

LSTM_PATH = (
    PROJECT_DIR / "results" / "bilstm"
    / "models" / "bilstm_best.pt"
)

OUTPUT_DIR = PROJECT_DIR / "results" / "fusion"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device("cpu")


# =========================
# 2. 计算指标
# =========================

def evaluate(labels, probs):
    preds = (probs >= 0.5).astype(int)

    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(
            labels, preds, average="macro", zero_division=0
        ),
        "auc": roc_auc_score(labels, probs)
    }


# =========================
# 3. 训练 LR
# =========================

def train_lr(train_texts, val_texts, train_labels):
    print("正在训练 TF-IDF + LR……", flush=True)

    vectorizer = TfidfVectorizer(max_features=20000)

    X_train = vectorizer.fit_transform(train_texts)
    X_val = vectorizer.transform(val_texts)

    model = LogisticRegression(
        max_iter=1000,
        random_state=42
    )

    model.fit(X_train, train_labels)

    probs = model.predict_proba(X_val)[:, 1]

    joblib.dump(
        {"vectorizer": vectorizer, "model": model},
        OUTPUT_DIR / "lr_model.joblib"
    )

    return probs


# =========================
# 4. 加载 TextCNN
# =========================

def load_cnn():
    checkpoint = torch.load(
        CNN_PATH,
        map_location=device,
        weights_only=True
    )

    vocab = checkpoint["vocab"]

    model = TextCNN(len(vocab)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, vocab


# =========================
# 5. 加载 BiLSTM
# =========================

def load_bilstm():
    checkpoint = torch.load(
        LSTM_PATH,
        map_location=device,
        weights_only=True
    )

    vocab = checkpoint["vocab"]
    config = checkpoint["config"]

    model = BiLSTM(
        vocab_size=len(vocab),
        embed_dim=config["embed_dim"],
        hidden_dim=config["hidden_dim"],
        dropout=config["dropout"]
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, vocab


# =========================
# 6. 获取深度模型概率
# =========================

def predict_cnn(model, vocab, texts, labels):
    loader = cnn_loader(texts, labels, vocab, shuffle=False)

    probabilities = []

    with torch.no_grad():
        for inputs, _ in loader:
            outputs = model(inputs.to(device))

            probs = torch.softmax(outputs, dim=1)[:, 1]
            probabilities.extend(probs.cpu().tolist())

    return np.array(probabilities)


def predict_bilstm(model, vocab, texts, labels):
    loader = lstm_loader(texts, labels, vocab, shuffle=False)

    probabilities = []

    with torch.no_grad():
        for inputs, lengths, _ in loader:
            outputs = model(inputs.to(device), lengths)

            probs = torch.softmax(outputs, dim=1)[:, 1]
            probabilities.extend(probs.cpu().tolist())

    return np.array(probabilities)


# =========================
# 7. 搜索融合权重
# =========================

def search_weights(labels, lr_probs, cnn_probs, lstm_probs):
    best_score = -1.0
    best_weights = None
    best_probs = None
    records = []

    # 权重以 0.1 为间隔，总和为 1
    for lr_step in range(11):
        for cnn_step in range(11 - lr_step):
            lstm_step = 10 - lr_step - cnn_step

            w_lr = lr_step / 10
            w_cnn = cnn_step / 10
            w_lstm = lstm_step / 10

            # 融合至少两个模型
            if sum(w > 0 for w in (w_lr, w_cnn, w_lstm)) < 2:
                continue

            probs = (
                w_lr * lr_probs
                + w_cnn * cnn_probs
                + w_lstm * lstm_probs
            )

            metrics = evaluate(labels, probs)

            records.append({
                "lr_weight": w_lr,
                "cnn_weight": w_cnn,
                "bilstm_weight": w_lstm,
                **metrics
            })

            if metrics["macro_f1"] > best_score:
                best_score = metrics["macro_f1"]
                best_weights = (w_lr, w_cnn, w_lstm)
                best_probs = probs

    return best_weights, best_probs, records


# =========================
# 8. 保存融合图表
# =========================

def save_figures(labels, probs):
    preds = (probs >= 0.5).astype(int)

    fig, ax = plt.subplots(figsize=(6, 5))

    ConfusionMatrixDisplay.from_predictions(
        labels,
        preds,
        labels=[0, 1],
        display_labels=["Negative", "Positive"],
        cmap="Blues",
        ax=ax
    )

    ax.set_title("Ensemble Validation Confusion Matrix")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fusion_confusion_matrix.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))

    RocCurveDisplay.from_predictions(labels, probs, ax=ax)
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_title("Ensemble Validation ROC")

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fusion_roc.png", dpi=150)
    plt.close(fig)


# =========================
# 9. 主程序
# =========================

def main():
    for path in (CNN_PATH, LSTM_PATH):
        if not path.exists():
            raise FileNotFoundError(f"找不到模型文件：{path}")

    (
        train_texts,
        val_texts,
        _,
        train_labels,
        val_labels,
        _
    ) = prepare_data()

    print("训练集数量：", len(train_texts))
    print("验证集数量：", len(val_texts))

    # LR 验证集概率
    lr_probs = train_lr(train_texts, val_texts, train_labels)

    # TextCNN 验证集概率
    print("正在加载 TextCNN……", flush=True)
    cnn_model, cnn_vocab = load_cnn()

    cnn_probs = predict_cnn(
        cnn_model, cnn_vocab, val_texts, val_labels
    )

    # BiLSTM 验证集概率
    print("正在加载 BiLSTM……", flush=True)
    lstm_model, lstm_vocab = load_bilstm()

    lstm_probs = predict_bilstm(
        lstm_model, lstm_vocab, val_texts, val_labels
    )

    # 单模型验证结果
    print("\n===== 单模型验证结果 =====")

    for name, probs in (
        ("LR", lr_probs),
        ("TextCNN", cnn_probs),
        ("BiLSTM", lstm_probs)
    ):
        metrics = evaluate(val_labels, probs)

        print(
            f"{name} | "
            f"Accuracy: {metrics['accuracy']:.4f} | "
            f"Macro-F1: {metrics['macro_f1']:.4f} | "
            f"AUC: {metrics['auc']:.4f}"
        )

    print("\n正在搜索融合权重……")

    weights, fused_probs, records = search_weights(
        val_labels, lr_probs, cnn_probs, lstm_probs
    )

    metrics = evaluate(val_labels, fused_probs)

    print("\n===== 最佳融合结果 =====")
    print(f"LR 权重：{weights[0]:.1f}")
    print(f"TextCNN 权重：{weights[1]:.1f}")
    print(f"BiLSTM 权重：{weights[2]:.1f}")

    print(f"Accuracy：{metrics['accuracy']:.4f}")
    print(f"Macro-F1：{metrics['macro_f1']:.4f}")
    print(f"AUC：{metrics['auc']:.4f}")

    # 保存全部权重实验结果
    with open(
        OUTPUT_DIR / "weight_search.csv",
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=list(records[0].keys())
        )
        writer.writeheader()
        writer.writerows(records)

    # 保存最佳融合权重
    config = {
        "lr_weight": weights[0],
        "cnn_weight": weights[1],
        "bilstm_weight": weights[2],
        "threshold": 0.5,
        "validation_metrics": metrics
    }

    with open(
        OUTPUT_DIR / "fusion_config.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(config, file, ensure_ascii=False, indent=2)

    save_figures(val_labels, fused_probs)

    print("\n融合实验完成")
    print("结果保存位置：", OUTPUT_DIR)


if __name__ == "__main__":
    main()