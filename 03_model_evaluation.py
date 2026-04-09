import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
import pickle
import os
import sys
from pathlib import Path

# 添加当前目录到系统路径
sys.path.append(str(Path(__file__).parent))
try:
    from utils.plot_utils import plot_confusion_matrix
    import matplotlib.pyplot as plt  # 确保导入matplotlib
except ImportError as e:
    print(f"警告: 无法导入plot_confusion_matrix - {e}")
    print("将跳过混淆矩阵绘图功能")
    plot_confusion_matrix = None
    plt = None


def clean_invalid_values(arr):
    """增强版数据清理函数，确保数据类型兼容"""
    # 处理无效值
    arr = np.nan_to_num(arr, nan=0.0, posinf=1e6, neginf=-1e6)

    # 确保数组是数值类型
    if arr.dtype.kind not in 'iufc':  # 整数、无符号整数、浮点数、复数
        arr = arr.astype(np.float32)

    # 转换为float32以匹配TensorFlow默认类型
    return arr.astype(np.float32)


def evaluate_model():
    """评估模型性能（增强数据类型处理）"""
    print("开始模型评估...")
    print(f"使用TensorFlow版本: {tf.__version__}")

    # 检查文件是否存在的工具函数
    def check_file(file_path):
        exists = os.path.exists(file_path)
        print(f"{'✓' if exists else '✗'} {file_path} {'存在' if exists else '不存在'}")
        return exists

    # 定义所需文件
    data_file = 'processed_data.npz'
    preproc_file = 'preprocessing_objects.pkl'
    model_files = ['best_model.h5', 'final_model.h5']

    # 检查所有必要文件
    print("\n=== 检查必要文件 ===")
    all_files_exist = True

    if not check_file(data_file):
        all_files_exist = False
    if not check_file(preproc_file):
        all_files_exist = False

    model_found = False
    for model_file in model_files:
        if check_file(model_file):
            model_found = True
            break
    if not model_found:
        all_files_exist = False

    if not all_files_exist:
        print("\n错误: 缺少必要文件，无法继续评估")
        return None, None

    # 加载测试数据
    try:
        print("\n=== 加载测试数据 ===")
        with np.load(data_file, allow_pickle=True) as data:
            # 验证必要的键存在
            required_keys = ['X_test', 'y_test']
            missing_keys = [k for k in required_keys if k not in data]

            if missing_keys:
                print(f"错误: 数据文件缺少必要键: {missing_keys}")
                return None, None

            X_test = data['X_test']
            y_test = data['y_test']

        # 数据类型检查与转换
        print(f"原始数据类型 - X_test: {X_test.dtype}, y_test: {y_test.dtype}")
        print(f"原始数据形状 - X_test: {X_test.shape}, y_test: {y_test.shape}")

        # 处理X_test（特征数据）
        X_test = clean_invalid_values(X_test)

        # 处理y_test（标签数据）
        try:
            # 确保标签是整数类型
            if y_test.dtype.kind not in 'iu':
                y_test = y_test.astype(np.int32)
        except Exception as e:
            print(f"标签类型转换警告: {e}，尝试强制转换")
            y_test = np.asarray(y_test, dtype=np.int32)

        # 验证数据有效性
        print(f"处理后数据类型 - X_test: {X_test.dtype}, y_test: {y_test.dtype}")
        print(f"是否包含NaN值 - X_test: {np.isnan(X_test).any()}, y_test: {np.isnan(y_test).any()}")
        print(f"是否包含无穷值 - X_test: {np.isinf(X_test).any()}, y_test: {np.isinf(y_test).any()}")

        if len(y_test) == 0:
            print("错误: 测试标签集为空")
            return None, None

        # 转换为TensorFlow张量（直接使用张量进行后续操作）
        X_test = tf.convert_to_tensor(X_test, dtype=tf.float32)
        y_test = tf.convert_to_tensor(y_test, dtype=tf.int32)

    except Exception as e:
        print(f"加载数据时出错: {str(e)}")
        return None, None

    # 加载预处理对象
    try:
        print("\n=== 加载预处理对象 ===")
        with open(preproc_file, 'rb') as f:
            preprocessing_objects = pickle.load(f)

        if 'label_encoder' not in preprocessing_objects:
            print("错误: 预处理对象中缺少label_encoder")
            return None, None

        label_encoder = preprocessing_objects['label_encoder']
        all_classes = label_encoder.classes_
        print(f"发现 {len(all_classes)} 个类别: {all_classes}")

    except Exception as e:
        print(f"加载预处理对象时出错: {str(e)}")
        return None, None

    # 加载模型
    try:
        print("\n=== 加载模型 ===")
        model = None
        for model_file in model_files:
            if os.path.exists(model_file):
                model = tf.keras.models.load_model(
                    model_file,
                    compile=False
                )
                # 手动编译模型确保兼容性
                model.compile(
                    optimizer=tf.keras.optimizers.Adam(),
                    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
                    metrics=['accuracy']
                )
                print(f"成功加载模型: {model_file}")
                break

        if model is None:
            print("错误: 未找到任何模型文件")
            return None, None

        model.summary()

    except Exception as e:
        print(f"加载模型时出错: {str(e)}")
        return None, None

    # 执行预测
    try:
        print("\n=== 执行预测 ===")
        # 先进行小批量预测测试
        test_batch_size = min(10, X_test.shape[0])
        test_batch = X_test[:test_batch_size]

        # 测试预测
        test_pred = model.predict(test_batch, verbose=0)
        print(f"测试预测成功，形状: {test_pred.shape}")

        # 完整预测
        print("正在进行完整预测...")
        y_pred_proba = model.predict(X_test, verbose=1)
        y_pred = np.argmax(y_pred_proba, axis=1)

        # 转换y_test为numpy数组用于评估
        y_test_np = y_test.numpy()

        # 预测结果分析
        unique_preds, pred_counts = np.unique(y_pred, return_counts=True)
        print(f"预测类别分布: {dict(zip(unique_preds, pred_counts))}")

    except Exception as e:
        print(f"预测过程中出错: {str(e)}")
        return None, None

    # 计算评估指标
    try:
        print("\n=== 计算评估指标 ===")
        # 获取测试集中实际存在的类别
        present_labels = np.unique(y_test_np)
        present_class_names = [all_classes[i] for i in present_labels]

        # 计算基本指标
        accuracy = accuracy_score(y_test_np, y_pred)
        precision = precision_score(y_test_np, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test_np, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test_np, y_pred, average='weighted', zero_division=0)

        # 打印主要指标
        print(f"准确率: {accuracy:.4f}")
        print(f"加权精确率: {precision:.4f}")
        print(f"加权召回率: {recall:.4f}")
        print(f"加权F1分数: {f1:.4f}")

        # 生成详细分类报告
        print("\n=== 详细分类报告 ===")
        report = classification_report(
            y_test_np,
            y_pred,
            labels=present_labels,
            target_names=present_class_names,
            zero_division=0
        )
        print(report)

        # 生成混淆矩阵
        print("\n=== 混淆矩阵 ===")
        cm = confusion_matrix(y_test_np, y_pred, labels=present_labels)
        print(cm)

        # 绘制并保存混淆矩阵
        if plot_confusion_matrix is not None and plt is not None:
            try:
                fig = plot_confusion_matrix(cm, present_class_names, '网络攻击检测混淆矩阵')
                fig.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
                print("混淆矩阵已保存为 'confusion_matrix.png'")
                plt.close(fig)  # 关闭图形避免内存泄漏
            except Exception as e:
                print(f"绘制混淆矩阵时出错: {str(e)}")

        # 保存评估结果
        with open('evaluation_results.txt', 'w', encoding='utf-8') as f:
            f.write("模型评估结果\n")
            f.write("==============\n\n")
            f.write(f"TensorFlow版本: {tf.__version__}\n\n")
            f.write(f"准确率: {accuracy:.4f}\n")
            f.write(f"加权精确率: {precision:.4f}\n")
            f.write(f"加权召回率: {recall:.4f}\n")
            f.write(f"加权F1分数: {f1:.4f}\n\n")
            f.write("详细分类报告:\n")
            f.write(report)
            f.write("\n混淆矩阵:\n")
            f.write(str(cm))

        print("\n评估结果已保存为 'evaluation_results.txt'")

    except Exception as e:
        print(f"计算评估指标时出错: {str(e)}")
        return None, None

    print("\n模型评估完成!")
    return y_pred, y_test_np


if __name__ == "__main__":
    # 设置TensorFlow日志级别
    tf.get_logger().setLevel('ERROR')

    print("启动模型评估程序...")
    y_pred, y_test = evaluate_model()

    if y_pred is None:
        print("评估失败，请查看上述错误信息")
    else:
        print("评估成功完成")
