import csv
import random
import time
from pathlib import Path
from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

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


# =========================
# 1. 参数设置
# =========================

SEED = 42

MAX_LEN = 200
VOCAB_SIZE = 10000
EMBED_DIM = 64
NUM_FILTERS = 32

BATCH_SIZE = 32
EPOCHS = 10
PATIENCE = 3
LEARNING_RATE = 0.001

# 本次调参的唯一训练参数改动
DROPOUT = 0.5

device = torch.device("cpu")

torch.set_num_threads(4)
random.seed(SEED)
torch.manual_seed(SEED)

# 独立保存本次实验，避免覆盖第一次结果
RESULT_DIR = (
    Path(__file__).resolve().parent
    / "results"
    / "textcnn_dropout05"
)

FIGURE_DIR = RESULT_DIR / "figures"
MODEL_DIR = RESULT_DIR / "models"
LOG_DIR = RESULT_DIR / "logs"

for directory in (FIGURE_DIR, MODEL_DIR, LOG_DIR):
    directory.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "textcnn_best.pt"
LOG_PATH = LOG_DIR / "textcnn_training.csv"


# =========================
# 2. 构建词表
# =========================

def build_vocab(texts):
    counter = Counter()

    for text in texts:
        counter.update(text.split())

    vocab = {
        "<PAD>": 0,
        "<UNK>": 1
    }

    for word, _ in counter.most_common(VOCAB_SIZE - 2):
        vocab[word] = len(vocab)

    return vocab


# =========================
# 3. 文本编码
# =========================

def encode_texts(texts, vocab):
    encoded = []

    for text in texts:
        words = text.split()[:MAX_LEN]

        ids = [vocab.get(word, 1) for word in words]

        ids += [0] * (MAX_LEN - len(ids))

        encoded.append(ids)

    return torch.tensor(encoded, dtype=torch.long)


# =========================
# 4. TextCNN 模型
# =========================

class TextCNN(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            EMBED_DIM,
            padding_idx=0
        )

        self.convs = nn.ModuleList([
            nn.Conv1d(
                in_channels=EMBED_DIM,
                out_channels=NUM_FILTERS,
                kernel_size=k
            )
            for k in (3, 4, 5)
        ])

        self.relu = nn.ReLU()

        self.dropout = nn.Dropout(DROPOUT)

        self.fc = nn.Linear(
            NUM_FILTERS * 3,
            2
        )

    def forward(self, x):
        # 词向量
        x = self.embedding(x)

        # 调整维度
        x = x.transpose(1, 2)

        features = []

        for conv in self.convs:
            # 卷积和激活
            h = self.relu(conv(x))

            # 最大池化
            h = torch.amax(h, dim=2)

            features.append(h)

        # 合并特征
        x = torch.cat(features, dim=1)

        # Dropout 正则化
        x = self.dropout(x)

        return self.fc(x)


# =========================
# 5. 数据加载器
# =========================

def make_loader(texts, labels, vocab, shuffle=False):
    X = encode_texts(texts, vocab)
    y = torch.tensor(labels, dtype=torch.long)

    dataset = TensorDataset(X, y)

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0
    )


# =========================
# 6. 训练
# =========================

def train_one_epoch(model, loader, criterion, optimizer):
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch_index, (inputs, labels) in enumerate(loader):
        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(inputs)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size

        preds = outputs.argmax(dim=1)

        total_correct += (preds == labels).sum().item()
        total_samples += batch_size

        if (batch_index + 1) % 100 == 0:
            print(
                f"  训练进度：{batch_index + 1}/{len(loader)} 批",
                flush=True
            )

    return (
        total_loss / total_samples,
        total_correct / total_samples
    )


# =========================
# 7. 验证
# =========================

def validate(model, loader, criterion):
    model.eval()

    total_loss = 0.0
    total_samples = 0

    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)

            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)
            total_samples += labels.size(0)

            preds = outputs.argmax(dim=1)

            probs = torch.softmax(outputs, dim=1)[:, 1]

            all_labels.extend(labels.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())
            all_probs.extend(probs.cpu().tolist())

    avg_loss = total_loss / total_samples

    accuracy = accuracy_score(all_labels, all_preds)

    macro_f1 = f1_score(
        all_labels,
        all_preds,
        average="macro",
        zero_division=0
    )

    auc = roc_auc_score(all_labels, all_probs)

    return (
        avg_loss,
        accuracy,
        macro_f1,
        auc,
        all_labels,
        all_preds,
        all_probs
    )


# =========================
# 8. 保存训练日志
# =========================

def save_log(history):
    with open(
        LOG_PATH,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(history[0].keys())
        )

        writer.writeheader()
        writer.writerows(history)


# =========================
# 9. 绘制训练曲线
# =========================

def plot_training(history):
    epochs = [row["epoch"] for row in history]

    # Loss 曲线
    fig, ax = plt.subplots(figsize=(7, 5))

    ax.plot(
        epochs,
        [row["train_loss"] for row in history],
        marker="o",
        label="Train Loss"
    )

    ax.plot(
        epochs,
        [row["val_loss"] for row in history],
        marker="o",
        label="Validation Loss"
    )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("TextCNN Loss - Dropout 0.5")
    ax.legend()
    ax.grid(True)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "textcnn_loss.png",
        dpi=150
    )

    plt.close(fig)

    # Accuracy 曲线
    fig, ax = plt.subplots(figsize=(7, 5))

    ax.plot(
        epochs,
        [row["train_accuracy"] for row in history],
        marker="o",
        label="Train Accuracy"
    )

    ax.plot(
        epochs,
        [row["val_accuracy"] for row in history],
        marker="o",
        label="Validation Accuracy"
    )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("TextCNN Accuracy - Dropout 0.5")
    ax.legend()
    ax.grid(True)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "textcnn_accuracy.png",
        dpi=150
    )

    plt.close(fig)

    # Macro-F1 曲线
    fig, ax = plt.subplots(figsize=(7, 5))

    ax.plot(
        epochs,
        [row["val_macro_f1"] for row in history],
        marker="o",
        label="Validation Macro-F1"
    )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Macro-F1")
    ax.set_title("TextCNN Macro-F1 - Dropout 0.5")
    ax.legend()
    ax.grid(True)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "textcnn_macro_f1.png",
        dpi=150
    )

    plt.close(fig)


# =========================
# 10. 绘制评估图
# =========================

def plot_evaluation(labels, preds, probs):
    # 混淆矩阵
    fig, ax = plt.subplots(figsize=(6, 5))

    ConfusionMatrixDisplay.from_predictions(
        labels,
        preds,
        labels=[0, 1],
        display_labels=["Negative", "Positive"],
        cmap="Blues",
        ax=ax
    )

    ax.set_title("TextCNN Validation Confusion Matrix")

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "textcnn_confusion_matrix.png",
        dpi=150
    )

    plt.close(fig)

    # ROC 曲线
    fig, ax = plt.subplots(figsize=(6, 5))

    RocCurveDisplay.from_predictions(
        labels,
        probs,
        ax=ax
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray"
    )

    ax.set_title("TextCNN Validation ROC")

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "textcnn_roc.png",
        dpi=150
    )

    plt.close(fig)


# =========================
# 11. 主程序
# =========================

def main():
    print("运行设备：", device)
    print("Dropout：", DROPOUT)
    print("学习率：", LEARNING_RATE)
    print("最大轮数：", EPOCHS)

    # 获取数据，测试集不参与调参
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

    # 构建词表
    print("正在构建词表……")

    vocab = build_vocab(train_texts)

    print("词表大小：", len(vocab))

    # 编码数据
    print("正在编码数据……")

    train_loader = make_loader(
        train_texts,
        train_labels,
        vocab,
        shuffle=True
    )

    val_loader = make_loader(
        val_texts,
        val_labels,
        vocab,
        shuffle=False
    )

    # 创建模型
    model = TextCNN(len(vocab)).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # 学习率调度
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=1
    )

    best_f1 = -1.0
    best_epoch = 0
    no_improve = 0

    history = []

    print("\n===== 开始调参实验 =====")

    for epoch in range(1, EPOCHS + 1):
        start_time = time.time()

        current_lr = optimizer.param_groups[0]["lr"]

        print(f"\n第 {epoch}/{EPOCHS} 轮开始")

        # 训练
        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        # 验证
        (
            val_loss,
            val_acc,
            val_f1,
            val_auc,
            _,
            _,
            _
        ) = validate(
            model,
            val_loader,
            criterion
        )

        elapsed = time.time() - start_time

        print(f"训练 Loss：{train_loss:.4f}")
        print(f"训练 Accuracy：{train_acc:.4f}")
        print(f"验证 Loss：{val_loss:.4f}")
        print(f"验证 Accuracy：{val_acc:.4f}")
        print(f"验证 Macro-F1：{val_f1:.4f}")
        print(f"验证 AUC：{val_auc:.4f}")
        print(f"学习率：{current_lr:.6f}")
        print(f"本轮耗时：{elapsed:.1f} 秒")

        # 记录实验数据
        history.append({
            "epoch": epoch,
            "dropout": DROPOUT,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "val_macro_f1": val_f1,
            "val_auc": val_auc,
            "learning_rate": current_lr,
            "seconds": elapsed
        })

        save_log(history)

        # 保存最佳模型
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            no_improve = 0

            torch.save({
                "model_state_dict": model.state_dict(),
                "vocab": vocab,
                "epoch": epoch,
                "val_macro_f1": val_f1,
                "config": {
                    "max_len": MAX_LEN,
                    "embed_dim": EMBED_DIM,
                    "num_filters": NUM_FILTERS,
                    "dropout": DROPOUT
                }
            }, MODEL_PATH)

            print("发现更好的模型，已保存")

        else:
            no_improve += 1

            print(
                f"验证指标未提升："
                f"{no_improve}/{PATIENCE}"
            )

        # 更新学习率
        scheduler.step(val_f1)

        # 早停
        if no_improve >= PATIENCE:
            print("\n触发早停，结束训练")
            break

    # =========================
    # 12. 恢复最佳模型
    # =========================

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print("\n===== 最佳模型 =====")
    print("Dropout：", DROPOUT)
    print("最佳轮数：", best_epoch)

    # 最佳模型验证集评估
    (
        val_loss,
        val_acc,
        val_f1,
        val_auc,
        labels,
        preds,
        probs
    ) = validate(
        model,
        val_loader,
        criterion
    )

    print(f"Accuracy：{val_acc:.4f}")
    print(f"Macro-F1：{val_f1:.4f}")
    print(f"AUC：{val_auc:.4f}")

    # 保存图表
    plot_training(history)

    plot_evaluation(
        labels,
        preds,
        probs
    )

    print("\n训练完成")
    print("模型位置：", MODEL_PATH)
    print("日志位置：", LOG_PATH)
    print("图片位置：", FIGURE_DIR)


if __name__ == "__main__":
    main()