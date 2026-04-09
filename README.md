# CIC-IDS-2018 网络入侵检测系统

基于深度学习的CIC-IDS-2018数据集网络攻击检测项目。

## 📁 项目结构
- `01_data_preprocessing.py`: 数据预处理与特征工程
- `02_model_training.py`: 深度学习模型训练
- `03_model_evaluation.py`: 模型评估与可视化分析
- `utils/`: 工具函数集合

## 🚀 环境依赖
```bash
pip install -r requirements.txt
🚀 运行步骤
下载 CIC-IDS-2018 数据集并放入 data/ 目录
执行预处理: python 01_data_preprocessing.py
训练模型: python 02_model_training.py
评估模型: python 03_model_evaluation.py
📊 项目成果展示
混淆矩阵: 展示模型分类效果
训练曲线: 展示模型收敛过程
评估指标: 包含准确率、召回率、F1-score
可视化仪表盘: ids_dashboard.html (可直接在浏览器打开)
