import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.font_manager import FontProperties
import numpy as np


def setup_chinese_font():
    """设置中文字体，防止乱码"""
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 正常显示中文标签
    plt.rcParams['axes.unicode_minus'] = False  # 正常显示负号

    # 尝试查找中文字体
    try:
        font = FontProperties(fname='C:/Windows/Fonts/simhei.ttf')
    except:
        font = None
        print("未找到SimHei字体，使用默认字体")

    return font


def plot_label_distribution(labels, label_names, title='标签分布'):
    """绘制标签分布柱状图（兼容字符串标签和整数索引）"""
    font = setup_chinese_font()
    fig = plt.figure(figsize=(14, 8))  # 明确创建Figure对象并赋值给fig

    label_counts = labels.value_counts()

    # 处理x轴标签
    if all(isinstance(idx, (int, np.integer)) for idx in label_counts.index):
        x_labels = [label_names[i] for i in label_counts.index]
    else:
        x_labels = list(label_counts.index)

    bars = plt.bar(range(len(label_counts)), label_counts.values)

    plt.title(title, fontsize=16, fontproperties=font)
    plt.xlabel('攻击类型', fontproperties=font)
    plt.ylabel('样本数量', fontproperties=font)
    plt.xticks(range(len(label_counts)), x_labels, rotation=45, fontproperties=font)

    # 在柱子上添加数值标签
    for bar, count in zip(bars, label_counts.values):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                 f'{count}', ha='center', va='bottom', fontproperties=font)

    plt.tight_layout()
    return fig  # 返回Figure对象，而非plt


def plot_training_history(history, title='训练过程'):
    """绘制训练过程中的准确率和损失曲线"""
    font = setup_chinese_font()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))  # fig是Figure对象

    # 绘制准确率曲线
    ax1.plot(history.history['accuracy'], label='训练准确率')
    ax1.plot(history.history['val_accuracy'], label='验证准确率')
    ax1.set_title(f'{title} - 准确率', fontproperties=font)
    ax1.set_xlabel('训练轮次', fontproperties=font)
    ax1.set_ylabel('准确率', fontproperties=font)
    ax1.legend(prop=font)
    ax1.grid(True)

    # 绘制损失曲线
    ax2.plot(history.history['loss'], label='训练损失')
    ax2.plot(history.history['val_loss'], label='验证损失')
    ax2.set_title(f'{title} - 损失', fontproperties=font)
    ax2.set_xlabel('训练轮次', fontproperties=font)
    ax2.set_ylabel('损失', fontproperties=font)
    ax2.legend(prop=font)
    ax2.grid(True)

    plt.tight_layout()
    return fig  # 返回Figure对象，而非plt


def plot_confusion_matrix(cm, class_names, title='混淆矩阵'):
    """绘制混淆矩阵"""
    font = setup_chinese_font()
    fig = plt.figure(figsize=(12, 10))  # 明确创建Figure对象

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names)

    plt.title(title, fontsize=16, fontproperties=font)
    plt.xlabel('预测标签', fontproperties=font)
    plt.ylabel('真实标签', fontproperties=font)
    plt.xticks(rotation=45, fontproperties=font)
    plt.yticks(rotation=0, fontproperties=font)

    plt.tight_layout()
    return fig  # 返回Figure对象，而非plt


def plot_class_weights(class_weights, class_names, title='类别权重'):
    """绘制类别权重分布图"""
    font = setup_chinese_font()
    fig = plt.figure(figsize=(12, 6))  # 明确创建Figure对象

    indices = list(class_weights.keys())
    weights = [class_weights[i] for i in indices]
    labels = [class_names[i] for i in indices]

    bars = plt.bar(range(len(weights)), weights)
    plt.title(title, fontsize=16, fontproperties=font)
    plt.xlabel('攻击类型', fontproperties=font)
    plt.ylabel('权重值', fontproperties=font)
    plt.xticks(range(len(weights)), labels, rotation=45, fontproperties=font)

    # 添加数值标签
    for bar, weight in zip(bars, weights):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                 f'{weight:.2f}', ha='center', va='bottom', fontproperties=font)

    plt.tight_layout()
    return fig  # 返回Figure对象，而非plt