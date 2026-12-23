import csv
import random
import time
from pathlib import Path
from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.nn.utils.rnn import pack_padded_sequence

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
HIDDEN_DIM = 64

DROPOUT = 0.3

BATCH_SIZE = 32
EPOCHS = 10
PATIENCE = 3
LEARNING_RATE = 0.001

device = torch.device("cpu")

torch.set_num_threads(4)

random.seed(SEED)
torch.manual_seed(SEED)

RESULT_DIR = (
    Path(__file__).resolve().parent
    / "results"
    / "bilstm"
)

MODEL_DIR = RESULT_DIR / "models"
LOG_DIR = RESULT_DIR / "logs"
FIGURE_DIR = RESULT_DIR / "figures"

for directory in (MODEL_DIR, LOG_DIR, FIGURE_DIR):
    directory.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "bilstm_best.pt"
LOG_PATH = LOG_DIR / "bilstm_training.csv"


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
    lengths = []

    for text in texts:
        words = text.split()[:MAX_LEN]

        ids = [vocab.get(word, 1) for word in words]

        # 空文本至少保留一个未知词
        if not ids:
            ids = [1]

        length = len(ids)

        # 补齐到固定长度
        ids += [0] * (MAX_LEN - length)

        encoded.append(ids)
        lengths.append(length)

    return (
        torch.tensor(encoded, dtype=torch.long),
        torch.tensor(lengths, dtype=torch.long)
    )


def make_loader(texts, labels, vocab, shuffle=False):
    X, lengths = encode_texts(texts, vocab)

    y = torch.tensor(labels, dtype=torch.long)

    dataset = TensorDataset(X, lengths, y)

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0
    )


# =========================
# 4. 定义 BiLSTM
# =========================

class BiLSTM(nn.Module):

    def __init__(
        self,
        vocab_size,
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        dropout=DROPOUT
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embed_dim,
            padding_idx=0
        )

        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        self.dropout = nn.Dropout(dropout)

        # 双向 LSTM 的两个隐藏状态拼接
        self.fc = nn.Linear(
            hidden_dim * 2,
            2
        )

    def forward(self, x, lengths):

        # 转换成词向量
        embedded = self.embedding(x)

        embedded = self.dropout(embedded)

        # 跳过每条评论末尾的填充部分
        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        _, (hidden, _) = self.lstm(packed)

        # 正向最后一个隐藏状态
        forward_hidden = hidden[-2]

        # 反向最后一个隐藏状态
        backward_hidden = hidden[-1]

        # 拼接两个方向
        combined = torch.cat(
            [forward_hidden, backward_hidden],
            dim=1
        )

        combined = self.dropout(combined)

        return self.fc(combined)


# =========================
# 5. 训练一轮
# =========================

def train_one_epoch(model, loader, criterion, optimizer):
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch_index, (inputs, lengths, labels) in enumerate(loader):

        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(inputs, lengths)

        loss = criterion(outputs, labels)

        loss.backward()

        # 防止梯度过大
        nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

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
# 6. 验证模型
# =========================

def validate(model, loader, criterion):
    model.eval()

    total_loss = 0.0
    total_samples = 0

    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():

        for inputs, lengths, labels in loader:

            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs, lengths)

            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)

            total_samples += labels.size(0)

            preds = outputs.argmax(dim=1)

            # 正面评论的概率
            probs = torch.softmax(
                outputs,
                dim=1
            )[:, 1]

            all_labels.extend(labels.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())
            all_probs.extend(probs.cpu().tolist())

    val_loss = total_loss / total_samples

    accuracy = accuracy_score(
        all_labels,
        all_preds
    )

    macro_f1 = f1_score(
        all_labels,
        all_preds,
        average="macro",
        zero_division=0
    )

    auc = roc_auc_score(
        all_labels,
        all_probs
    )

    return (
        val_loss,
        accuracy,
        macro_f1,
        auc,
        all_labels,
        all_preds,
        all_probs
    )


# =========================
# 7. 保存训练日志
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
# 8. 绘制训练曲线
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
    ax.set_title("BiLSTM Loss")
    ax.legend()
    ax.grid(True)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "bilstm_loss.png",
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
    ax.set_title("BiLSTM Accuracy")
    ax.legend()
    ax.grid(True)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "bilstm_accuracy.png",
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
    ax.set_title("BiLSTM Macro-F1")
    ax.legend()
    ax.grid(True)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "bilstm_macro_f1.png",
        dpi=150
    )

    plt.close(fig)


# =========================
# 9. 绘制评估图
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

    ax.set_title("BiLSTM Validation Confusion Matrix")

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "bilstm_confusion_matrix.png",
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

    ax.set_title("BiLSTM Validation ROC")

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "bilstm_roc.png",
        dpi=150
    )

    plt.close(fig)


# =========================
# 10. 主程序
# =========================

def main():

    print("运行设备：", device)

    # 获取数据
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

    # 创建数据加载器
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
    model = BiLSTM(len(vocab)).to(device)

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

    print("\n===== 开始训练 BiLSTM =====")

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

        # 记录日志
        history.append({
            "epoch": epoch,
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
                    "hidden_dim": HIDDEN_DIM,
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
    # 11. 恢复最佳模型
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

    print("最佳轮数：", best_epoch)

    print(
        f"最佳验证 Macro-F1：{best_f1:.4f}"
    )

    # =========================
    # 12. 最佳模型评估
    # =========================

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

    print("\nBiLSTM 训练完成")
    print("模型位置：", MODEL_PATH)
    print("日志位置：", LOG_PATH)
    print("图片位置：", FIGURE_DIR)


if __name__ == "__main__":
    main()