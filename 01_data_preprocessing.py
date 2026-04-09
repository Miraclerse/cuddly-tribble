import pandas as pd
import numpy as np
import glob
import os
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import pickle
from utils.plot_utils import plot_label_distribution
from collections import Counter


def calculate_class_weights(y):
    """计算类别权重处理数据不平衡"""
    counter = Counter(y)
    total = sum(counter.values())
    class_weights = {}
    for class_index, count in counter.items():
        class_weights[class_index] = total / (len(counter) * count)  # 逆频率加权
    return class_weights


def load_and_preprocess_data(data_path):
    """加载和预处理数据（修复分层抽样错误和pandas警告）"""
    print("正在加载数据...")
    csv_files = glob.glob(os.path.join(data_path, '*.csv'))
    print(f"找到 {len(csv_files)} 个CSV文件")

    # 分批读取数据
    chunks = []
    for file in csv_files:
        print(f"正在读取: {os.path.basename(file)}")
        try:
            chunk = pd.read_csv(file, low_memory=False, nrows=100000)  # 限制行数避免内存压力
            chunks.append(chunk)
        except Exception as e:
            print(f"读取文件 {file} 时出错: {e}")

    # 合并数据
    if not chunks:
        raise ValueError("未成功加载任何数据文件，请检查数据路径和文件格式")
    df = pd.concat(chunks, ignore_index=True)
    print(f"合并后数据形状: {df.shape}")

    # 数据清洗（增强健壮性）
    print("正在进行数据清洗...")
    # 校验标签列非空
    if 'Label' not in df.columns:
        raise ValueError("数据集中未找到'Label'列")

    # 处理标签列缺失值
    label_missing = df['Label'].isnull().sum()
    if label_missing > 0:
        print(f"发现 {label_missing} 条标签缺失数据，删除这些行")
        df = df[df['Label'].notnull()].copy()  # 使用copy()避免链式赋值警告

    # 填充数值特征缺失值（修复pandas警告）
    for col in df.columns:
        if df[col].dtype in [np.float64, np.float32] and df[col].isnull().any():
            # 直接赋值，不使用inplace=True
            df[col] = df[col].fillna(df[col].mean())

    # 处理无穷值和全缺失行
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(subset=df.columns.drop('Label'), how='all', inplace=True)
    df.drop_duplicates(inplace=True)
    print(f"清洗后数据形状: {df.shape}")

    # 显示标签分布
    original_labels = df['Label'].copy()
    plot_label_distribution(original_labels, original_labels.unique(), '原始标签分布').show()

    # 标签编码
    print("正在进行标签编码...")
    label_encoder = LabelEncoder()
    df['label_encoded'] = label_encoder.fit_transform(df['Label'])

    # 检查类别分布，确保分层抽样可行性
    y = df['label_encoded']
    class_counts = Counter(y)
    print(f"类别分布: {class_counts}")

    # 找出样本数过少的类别（少于5个样本）
    small_classes = [cls for cls, count in class_counts.items() if count < 5]
    if small_classes:
        print(f"警告：以下类别样本数过少（<5），可能影响分层抽样: {small_classes}")
        # 可选：合并小类别或删除（根据业务需求调整）
        # 这里选择保留，但分层抽样时可能自动降级为随机抽样

    # 分离特征和标签
    X = df.drop(['Label', 'label_encoded'], axis=1)

    # 处理类别特征
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    if len(categorical_cols) > 0:
        print(f"找到类别特征: {categorical_cols}")

        # 1. 计算基数
        cardinalities = {col: X[col].nunique() for col in categorical_cols}
        print(f"分类列基数（唯一值数量）: {cardinalities}")

        # 2. 阈值区分低/高基数列
        threshold = 100
        low_cardinality_cols = [col for col in categorical_cols if cardinalities[col] < threshold]
        high_cardinality_cols = [col for col in categorical_cols if cardinalities[col] >= threshold]

        print(f"低基数列（独热编码）: {low_cardinality_cols}")
        print(f"高基数列（特殊处理）: {high_cardinality_cols}")

        # 3. 独热编码低基数列
        X = pd.get_dummies(X, columns=low_cardinality_cols)

        # 4. 处理高基数列（区分无意义列）
        meaningless_cols = ['Flow ID', 'Timestamp']  # CICIDS2018常见无意义列
        for col in high_cardinality_cols:
            if col in meaningless_cols:
                X = X.drop(columns=col)
                print(f"删除无意义高基数列: {col}")
            else:
                # 频率编码
                freq_map = X[col].value_counts(normalize=True).to_dict()
                X[col] = X[col].map(freq_map).fillna(0)

    # 特征缩放（适配离散/数值特征）
    print("正在进行特征缩放...")
    numerical_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    encoded_categorical_cols = [col for col in X.columns if col not in numerical_cols]

    scaler = None
    if numerical_cols:
        scaler = StandardScaler()
        X[numerical_cols] = scaler.fit_transform(X[numerical_cols])

    X_scaled = X.values  # 转换为数组

    # 数据集划分（修复分层抽样错误）
    print("正在划分数据集...")
    # 检查是否适合分层抽样
    valid_stratify = y if len(class_counts) > 1 and all(count >= 2 for count in class_counts.values()) else None
    if valid_stratify is None:
        print("样本分布不适合分层抽样，将使用随机抽样")

    # 第一次划分：训练集和临时集
    X_train, X_temp, y_train, y_temp = train_test_split(
        X_scaled, y,
        test_size=0.3,
        random_state=42,
        stratify=valid_stratify  # 只有有效时才使用分层抽样
    )

    # 第二次划分：验证集和测试集（使用临时集的标签进行分层）
    temp_stratify = y_temp if valid_stratify is not None else None
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.33,  # 约占总数据的10%
        random_state=42,
        stratify=temp_stratify
    )

    print(f"训练集: {X_train.shape}, {y_train.shape}")
    print(f"验证集: {X_val.shape}, {y_val.shape}")
    print(f"测试集: {X_test.shape}, {y_test.shape}")

    # 计算类别权重
    print("正在计算类别权重...")
    class_weights = calculate_class_weights(y_train)
    print("类别权重:", class_weights)

    # 保存预处理对象（防覆盖）
    save_path = 'preprocessing_objects.pkl'
    if os.path.exists(save_path):
        choice = input(f"{save_path} 已存在，是否覆盖？(y/n): ")
        if choice.lower() != 'y':
            save_path = input("请输入新保存路径: ") or save_path

    with open(save_path, 'wb') as f:
        try:
            pickle.dump({
                'label_encoder': label_encoder,
                'scaler': scaler,
                'feature_names': X.columns.tolist(),
                'class_weights': class_weights
            }, f)
            print(f"预处理对象已保存至 {save_path}")
        except IOError as e:
            print(f"保存预处理对象失败: {e}")

    # 保存处理后的数据（防覆盖）
    data_save_path = 'processed_data.npz'
    if os.path.exists(data_save_path):
        choice = input(f"{data_save_path} 已存在，是否覆盖？(y/n): ")
        if choice.lower() != 'y':
            data_save_path = input("请输入新数据保存路径: ") or data_save_path

    try:
        np.savez(data_save_path,
                 X_train=X_train, y_train=y_train,
                 X_val=X_val, y_val=y_val,
                 X_test=X_test, y_test=y_test)
        print(f"处理后数据已保存至 {data_save_path}")
    except IOError as e:
        print(f"保存处理后数据失败: {e}")

    print("数据预处理完成！")

    return {
        'X_train': X_train, 'y_train': y_train,
        'X_val': X_val, 'y_val': y_val,
        'X_test': X_test, 'y_test': y_test,
        'label_encoder': label_encoder,
        'scaler': scaler,
        'class_weights': class_weights
    }


if __name__ == "__main__":
    data_path = "./data"  # 修改为实际数据路径
    processed_data = load_and_preprocess_data(data_path)
