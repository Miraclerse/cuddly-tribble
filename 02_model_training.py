import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, Callback
import pickle
import os

# 每100个epoch保存一次中间模型的回调
class EpochCheckpoint(Callback):
    def __init__(self, save_freq=100, save_dir='epoch_checkpoints'):
        super().__init__()
        self.save_freq = save_freq  # 每100个epoch保存一次
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)  # 创建保存目录

    def on_epoch_end(self, epoch, logs=None):
        # epoch从0开始计数，+1后判断是否为100的倍数
        if (epoch + 1) % self.save_freq == 0:
            checkpoint_path = os.path.join(self.save_dir, f'model_epoch_{epoch + 1}.h5')
            self.model.save(checkpoint_path)
            print(f"\n=== 已保存第 {epoch + 1} 个epoch的模型: {checkpoint_path} ===")


def train_model(loop_count=3):
    """多次循环训练模型，每100个epoch自动保存中间模型"""
    # 加载数据并处理
    print("正在加载数据...")
    data = np.load('processed_data.npz', allow_pickle=True)

    X_train = data['X_train']
    y_train = data['y_train']
    X_val = data['X_val']
    y_val = data['y_val']

    # 数据类型转换和清洗
    print("\n检查并转换数据类型...")
    try:
        X_train = X_train.astype('float32')
        X_val = X_val.astype('float32')
        y_train = y_train.astype('int32')
        y_val = y_val.astype('int32')
    except Exception as e:
        print(f"数据类型转换失败: {e}，尝试严格清洗...")
        X_train = np.asarray(X_train, dtype='float32')
        X_val = np.asarray(X_val, dtype='float32')
        y_train = np.asarray(y_train, dtype='int32')
        y_val = np.asarray(y_val, dtype='int32')

    # 处理无效值
    def clean_invalid_values(arr):
        return np.nan_to_num(arr, nan=0.0, posinf=1e6, neginf=-1e6)

    X_train = clean_invalid_values(X_train)
    X_val = clean_invalid_values(X_val)

    # 打印数据信息
    print(f"X_train 类型: {X_train.dtype}, 形状: {X_train.shape}")
    print(f"y_train 类型: {y_train.dtype}, 形状: {y_train.shape}")

    # 加载预处理对象
    with open('preprocessing_objects.pkl', 'rb') as f:
        preprocessing_objects = pickle.load(f)

    label_encoder = preprocessing_objects['label_encoder']
    class_weights = preprocessing_objects['class_weights']
    num_classes = len(label_encoder.classes_)

    print(f"\n类别数量: {num_classes}")
    print(f"输入维度: {X_train.shape[1]}")
    print(f"总循环训练次数: {loop_count}")

    # 绘制类别权重图（保持原引用方式）
    from utils.plot_utils import plot_class_weights
    plot_class_weights(class_weights, label_encoder.classes_, '类别权重分布').savefig('class_weights.png')
    print("类别权重图已保存为 'class_weights.png'")

    # 初始化模型和历史记录
    model = None
    all_history = []
    total_epochs = 0  # 记录总训练epoch数（跨循环累计）

    for loop in range(loop_count):
        print(f"\n=== 开始第 {loop + 1}/{loop_count} 次循环训练 ===")

        # 加载模型（首次用新模型，后续用最佳模型）
        if loop == 0 or not os.path.exists('best_model.h5'):
            print("构建新模型...")
            from models.model_builder import build_deep_model, compile_model
            model = build_deep_model(X_train.shape[1], num_classes)
            model = compile_model(model, learning_rate=0.0005)
        else:
            print("加载上一次最佳模型继续训练...")
            model = tf.keras.models.load_model('best_model.h5')
            from models.model_builder import compile_model
            model = compile_model(model, learning_rate=0.0005)

        model.summary()

        # 回调函数
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=8, min_lr=1e-6, verbose=1),
            ModelCheckpoint('best_model.h5', monitor='val_accuracy', save_best_only=True, mode='max', verbose=1),
            EpochCheckpoint(save_freq=100)  # 每100个epoch保存一次中间模型
        ]

        # 训练模型
        print(f"第 {loop + 1} 次循环训练开始...")
        history = model.fit(
            X_train, y_train,
            epochs=100,  # 每次循环训练100个epoch
            batch_size=1024,
            validation_data=(X_val, y_val),
            callbacks=callbacks,
            class_weight=class_weights,
            verbose=1,
            initial_epoch=total_epochs  # 保证checkpoint编号连续
        )
        all_history.append(history)
        total_epochs += len(history.epoch)  # 更新总epoch数

        print(f"第 {loop + 1} 次循环训练完成！累计训练 {total_epochs} 个epoch")

    # 保存最终模型
    try:
        final_best_model = tf.keras.models.load_model('best_model.h5')
        final_best_model.save('final_model.h5')
        print("\n最终模型已保存为 'final_model.h5'")
    except Exception as e:
        print(f"\n加载最佳模型失败: {e}，使用最后一次训练的模型作为最终模型")
        model.save('final_model.h5')

    # 绘制训练历史
    if all_history:
        from utils.plot_utils import plot_training_history
        plot_training_history(all_history[-1], f'训练过程（共{total_epochs}个epoch）').savefig('training_history.png')
        print("训练历史图已保存为 'training_history.png'")

    return all_history, model



if __name__ == "__main__":
    train_model(loop_count=3)  # 循环3次，每次100epoch，共300epoch（每100epoch自动保存）
