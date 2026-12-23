# IMDB 电影评论情感分类

综合课程设计 II 自然语言处理方向项目。使用 TF-IDF 与逻辑回归、TextCNN、BiLSTM 对英文电影评论进行正负情感分类，并在验证集上选择概率融合权重。

## 数据准备

从 Stanford 的 Large Movie Review Dataset 页面下载有标签数据：
https://nlp.stanford.edu/~amaas/data/sentiment/index.html

解压后将 data_prepare.py 中的 DATA_DIR 改为本机 aclImdb 目录。目录下应有 train/pos、train/neg、test/pos、test/neg。官方训练集 25000 条，按类别分层划分出 5000 条验证数据，随机种子为 42。测试集 25000 条。

## 运行环境

本次实验使用 Windows、Python 3.11.18、CPU 版 PyTorch 2.16.0。安装依赖后，在项目目录运行以下命令。

~~~text
python -m pip install -r requirements.txt
python data_prepare.py
python baseline.py
python textcnn.py
python bilstm.py
python fusion.py
python final_evaluate.py
python fusion_errors.py
~~~

深度模型使用 CPU 训练，BiLSTM 可能耗时较长。训练脚本会写入 results 下的同名文件，运行前可备份已有实验结果。textcnn.py 使用 Dropout 0.3，textcnn_dropout05.py 用于复现 0.5 的调参实验。融合使用 results/models/textcnn_best.pt 和 results/bilstm/models/bilstm_best.pt。

## 实验结果

测试集结果保存在 results/final_test/test_results.csv。融合权重保存在 results/fusion/fusion_config.json。验证集选择的权重为 LR 0.8、TextCNN 0、BiLSTM 0.2，分类阈值为 0.5。测试准确率分别为 LR 88.088%、TextCNN 84.460%、BiLSTM 85.444%、融合 88.204%。

训练日志、权重搜索结果、混淆矩阵和 ROC 曲线均保存在 results 中。误差分析脚本读取 final_test/fusion_errors.csv。若仓库未附错例原文，先运行 final_evaluate.py 生成该文件。
