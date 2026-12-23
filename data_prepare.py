from pathlib import Path
import re
from sklearn.model_selection import train_test_split

DATA_DIR = Path(r"G:\aclImdb")


# 读取评论和标签
def read_reviews(split):
    texts = []
    labels = []

    for folder, label in [("pos", 1), ("neg", 0)]:
        folder_path = DATA_DIR / split / folder

        for file_path in sorted(folder_path.glob("*.txt")):
            text = file_path.read_text(encoding="utf-8")
            texts.append(text)
            labels.append(label)

    return texts, labels


# 清洗文本
def clean_text(text):
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# 分词
def tokenize(text):
    return clean_text(text).split()


# 准备全部数据
def prepare_data():
    # 读取官方训练集和测试集
    train_texts, train_labels = read_reviews("train")
    test_texts, test_labels = read_reviews("test")

    # 清洗文本
    train_texts = [clean_text(t) for t in train_texts]
    test_texts = [clean_text(t) for t in test_texts]

    # 分层划分训练集和验证集
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        train_texts,
        train_labels,
        test_size=0.2,
        random_state=42,
        stratify=train_labels
    )

    return (
        train_texts, val_texts, test_texts,
        train_labels, val_labels, test_labels
    )


if __name__ == "__main__":
    (
        train_texts, val_texts, test_texts,
        train_labels, val_labels, test_labels
    ) = prepare_data()

    print("训练集数量：", len(train_texts))
    print("验证集数量：", len(val_texts))
    print("测试集数量：", len(test_texts))

    print("训练集正面：", train_labels.count(1))
    print("训练集负面：", train_labels.count(0))
    print("验证集正面：", val_labels.count(1))
    print("验证集负面：", val_labels.count(0))

    print("分词示例：", tokenize(train_texts[0])[:20])