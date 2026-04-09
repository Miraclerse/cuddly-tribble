# 基于深度学习的网络攻击检测

## 项目简介
本项目基于深度学习（LSTM/CNN）实现网络攻击检测，以CIC-IDS2018数据集为实验数据，完成从数据预处理、模型训练到结果可视化的全流程，支持DDoS、DoS、暴力破解、SQL注入等13类网络攻击的多分类检测。

## 核心功能
- 📊 数据预处理：CIC-IDS2018数据集清洗、编码、归一化、类别平衡
- 🧠 深度学习模型：LSTM/CNN/MLP多分类模型实现
- 📈 结果可视化：准确率/精确率/召回率/F1指标展示、混淆矩阵热力图
- 📝 完整评估报告：支持txt文件解析，一键生成可视化结果

## 技术栈
- 深度学习框架：TensorFlow/PyTorch（可选）
- 前端可视化：HTML + Chart.js + Bootstrap
- 数据处理：Python + Pandas + NumPy

## 快速使用
### 1. 环境准备
```bash
pip install tensorflow pandas numpy scikit-learn
