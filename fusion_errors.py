import csv
import re
from collections import Counter
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent

INPUT_PATH = PROJECT_DIR / "results" / "final_test" / "fusion_errors.csv"
OUTPUT_DIR = PROJECT_DIR / "results" / "error_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def detect_patterns(text):
    text = text.lower()
    categories = []

    # 否定表达，兼容清洗后 isn t、doesn t 等形式
    if re.search(r"\b(not|never|no|cannot|isn t|wasn t|doesn t|didn t)\b", text):
        categories.append("否定表达")

    positive_words = {
        "good", "great", "excellent", "amazing",
        "love", "wonderful", "funny", "beautiful"
    }

    negative_words = {
        "bad", "terrible", "boring", "awful",
        "poor", "worst", "hate", "disappointing"
    }

    words = set(text.split())

    # 同时出现正负情感词
    if words & positive_words and words & negative_words:
        categories.append("正负情感词混合")

    # 长文本，以清洗后的词数为准
    if len(text.split()) > 200:
        categories.append("长文本")

    if not categories:
        categories.append("其他待人工分析")

    return categories


def main():
    counts = Counter()
    analyzed_rows = []

    with open(INPUT_PATH, encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            text = row["text"]
            categories = detect_patterns(text)

            counts.update(categories)

            row["word_count"] = len(text.split())
            row["possible_patterns"] = "、".join(categories)

            analyzed_rows.append(row)

    if not analyzed_rows:
        print("没有发现误分类样本。")
        return

    total = len(analyzed_rows)

    print("误分类总数：", total)

    print("\n===== 真实标签分布 =====")

    false_positive = sum(
        row["true_label"] == "0" and row["predicted_label"] == "1"
        for row in analyzed_rows
    )

    false_negative = sum(
        row["true_label"] == "1" and row["predicted_label"] == "0"
        for row in analyzed_rows
    )

    print("负面误判为正面：", false_positive)
    print("正面误判为负面：", false_negative)

    print("\n===== 文本特征统计 =====")

    for category, count in counts.most_common():
        print(f"{category}：{count} 条，占错例的 {count / total:.2%}")

    output_path = OUTPUT_DIR / "analyzed_errors.csv"

    with open(output_path, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(analyzed_rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(analyzed_rows)

    print("\n===== 前三条错例 =====")

    for row in analyzed_rows[:3]:
        print("\n样本编号：", row["sample_index"])
        print("真实标签：", row["true_label"])
        print("预测标签：", row["predicted_label"])
        print("可能涉及：", row["possible_patterns"])
        print("评论片段：", row["text"][:250])

    print("\n分析结果已保存：", output_path)


if __name__ == "__main__":
    main()