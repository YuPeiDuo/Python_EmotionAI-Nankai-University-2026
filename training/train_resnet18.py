
import os
import random
import argparse
import csv
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim

from pathlib import Path
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support
)


# ============================================================
# 1. 基础配置
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "fer2013"

MODEL_DIR = PROJECT_ROOT / "models"

OUTPUT_MODEL_PATH = MODEL_DIR / "emotion_model_v4.pth"

HISTORY_PATH = PROJECT_ROOT / "outputs" / "resnet18_training_history.csv"


CLASS_NAMES = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]

NUM_CLASSES = 7
IMAGE_SIZE = 48

BATCH_SIZE = 64
EPOCHS = 20

LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001

PATIENCE = 10

CLASS_WEIGHT_POWER = 0.25

RANDOM_SEED = 42


# ============================================================
# 2. 随机种子
# ============================================================

def set_seed(seed=42):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False


# ============================================================
# 3. 设备配置
# ============================================================

def get_device():

    if torch.cuda.is_available():

        device = torch.device("cuda")

    else:

        device = torch.device("cpu")

        torch.set_num_threads(4)

    return device


# ============================================================
# 4. 数据增强
# ============================================================

def get_transforms():

    train_transform = transforms.Compose([

        transforms.Grayscale(num_output_channels=1),

        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

        transforms.RandomHorizontalFlip(p=0.5),

        transforms.RandomRotation(degrees=10),

        transforms.ColorJitter(
            brightness=0.15,
            contrast=0.15
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.5],
            std=[0.5]
        )

    ])


    eval_transform = transforms.Compose([

        transforms.Grayscale(num_output_channels=1),

        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.5],
            std=[0.5]
        )

    ])

    return train_transform, eval_transform


# ============================================================
# 5. 加载数据集
# ============================================================

def create_dataloaders(batch_size):

    print("\n正在加载 FER2013 数据集...")

    train_transform, eval_transform = get_transforms()

    train_base = datasets.ImageFolder(
        DATA_DIR / "train",
        transform=train_transform
    )

    val_base = datasets.ImageFolder(
        DATA_DIR / "train",
        transform=eval_transform
    )

    test_dataset = datasets.ImageFolder(
        DATA_DIR / "test",
        transform=eval_transform
    )

    if train_base.classes != CLASS_NAMES:

        raise ValueError(
            f"训练集类别顺序不正确：{train_base.classes}"
        )

    if test_dataset.classes != CLASS_NAMES:

        raise ValueError(
            f"测试集类别顺序不正确：{test_dataset.classes}"
        )

    # 与之前版本保持相同的随机划分方式
    total_size = len(train_base)

    val_size = int(total_size * 0.1)

    train_size = total_size - val_size

    generator = torch.Generator()

    generator.manual_seed(RANDOM_SEED)

    indices = torch.randperm(
        total_size,
        generator=generator
    ).tolist()

    train_indices = indices[:train_size]

    val_indices = indices[train_size:]

    train_dataset = Subset(
        train_base,
        train_indices
    )

    val_dataset = Subset(
        val_base,
        val_indices
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        generator=torch.Generator().manual_seed(RANDOM_SEED)
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    print(f"训练集数量：{len(train_dataset)}")
    print(f"验证集数量：{len(val_dataset)}")
    print(f"测试集数量：{len(test_dataset)}")

    return (
        train_loader,
        val_loader,
        test_loader,
        train_base,
        train_indices
    )


# ============================================================
# 6. 计算类别权重
# ============================================================

def calculate_class_weights(train_base, train_indices, device):

    counts = np.zeros(NUM_CLASSES, dtype=np.int64)

    for index in train_indices:

        label = train_base.targets[index]

        counts[label] += 1

    total = counts.sum()

    weights = (
        total / (NUM_CLASSES * counts)
    ) ** CLASS_WEIGHT_POWER

    weights = weights / weights.mean()

    weights = torch.tensor(
        weights,
        dtype=torch.float32,
        device=device
    )

    print("\n训练子集类别数量：")

    for i, name in enumerate(CLASS_NAMES):

        print(f"{name:12s}: {counts[i]}")

    print("\nV4 类别权重：")

    for i, name in enumerate(CLASS_NAMES):

        print(f"{name:12s}: {weights[i].item():.4f}")

    return weights


# ============================================================
# 7. 创建 ResNet18
# ============================================================

def create_model():

    print("\n正在创建 ResNet18 模型...")

    model = models.resnet18(weights=None)

    # 修改第一层卷积：
    # RGB 三通道改为灰度单通道
    # 7x7 改为 3x3，步长改为 1
    model.conv1 = nn.Conv2d(
        in_channels=1,
        out_channels=64,
        kernel_size=3,
        stride=1,
        padding=1,
        bias=False
    )

    # 去掉标准 ResNet 的最大池化
    # 保留 48x48 图像的空间信息
    model.maxpool = nn.Identity()

    # 修改最终分类层
    model.fc = nn.Linear(
        model.fc.in_features,
        NUM_CLASSES
    )

    print("ResNet18 创建成功！")
    print("输入尺寸：(N, 1, 48, 48)")
    print("输出尺寸：(N, 7)")

    return model


# ============================================================
# 8. 训练一个 Epoch
# ============================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device
):

    model.train()

    total_loss = 0.0

    all_labels = []

    all_predictions = []

    for images, labels in loader:

        images = images.to(device)

        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item() * images.size(0)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        all_labels.extend(
            labels.cpu().numpy()
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

    average_loss = total_loss / len(loader.dataset)

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    return average_loss, accuracy


# ============================================================
# 9. 验证模型
# ============================================================

def evaluate_model(
    model,
    loader,
    criterion,
    device
):

    model.eval()

    total_loss = 0.0

    all_labels = []

    all_predictions = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)

            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

    average_loss = total_loss / len(loader.dataset)

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    _, _, macro_f1, _ = precision_recall_fscore_support(
        all_labels,
        all_predictions,
        labels=list(range(NUM_CLASSES)),
        average="macro",
        zero_division=0
    )

    return (
        average_loss,
        accuracy,
        macro_f1
    )


# ============================================================
# 10. 测试集最终评估
# ============================================================

def final_test(
    model,
    test_loader,
    device
):

    print("\n========== V4 测试集最终评估 ==========")

    model.eval()

    all_labels = []

    all_predictions = []

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)

            outputs = model(images)

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            all_labels.extend(
                labels.numpy()
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            all_labels,
            all_predictions,
            labels=list(range(NUM_CLASSES)),
            zero_division=0
        )
    )

    macro_f1 = np.mean(f1)

    print(f"\nTest Accuracy：{accuracy * 100:.2f}%")

    print(f"Test Macro F1：{macro_f1 * 100:.2f}%")

    print("\n========== 各类别测试结果 ==========")

    print(
        f"{'类别':12s}"
        f"{'Accuracy':12s}"
        f"{'Precision':12s}"
        f"{'Recall':12s}"
        f"{'F1':12s}"
        f"{'样本数':10s}"
    )

    for i, name in enumerate(CLASS_NAMES):

        class_accuracy = recall[i]

        print(
            f"{name:12s}"
            f"{class_accuracy * 100:8.2f}%"
            f"{precision[i] * 100:10.2f}%"
            f"{recall[i] * 100:10.2f}%"
            f"{f1[i] * 100:10.2f}%"
            f"{support[i]:10d}"
        )

    matrix = confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(NUM_CLASSES))
    )

    print("\n========== 混淆矩阵 ==========")

    print(matrix)

    return accuracy, macro_f1


# ============================================================
# 11. 保存训练记录
# ============================================================

def save_history(history):

    HISTORY_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        HISTORY_PATH,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "epoch",
            "train_loss",
            "train_accuracy",
            "val_loss",
            "val_accuracy",
            "val_macro_f1",
            "learning_rate"
        ])

        writer.writerows(history)

    print(f"\n训练记录已保存：{HISTORY_PATH}")


# ============================================================
# 12. 主训练流程
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="EmotionAI ResNet18 V4 Training"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE
    )

    args = parser.parse_args()

    set_seed(RANDOM_SEED)

    device = get_device()

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n========== EmotionAI ResNet18 第四版训练 ==========")

    print(f"运行设备：{device}")

    print(f"最大训练轮数：{args.epochs}")

    print(f"Batch Size：{args.batch_size}")

    print(f"学习率：{LEARNING_RATE}")

    print(f"权重衰减：{WEIGHT_DECAY}")

    print("模型：ResNet18（从头训练）")

    print("输入：48x48 灰度图")

    print("类别权重：四次方根倒数")

    print("Early Stopping：10轮")

    # --------------------------------------------------------
    # 加载数据
    # --------------------------------------------------------

    (
        train_loader,
        val_loader,
        test_loader,
        train_base,
        train_indices
    ) = create_dataloaders(args.batch_size)

    class_weights = calculate_class_weights(
        train_base,
        train_indices,
        device
    )

    # --------------------------------------------------------
    # 创建模型
    # --------------------------------------------------------

    model = create_model().to(device)

    # --------------------------------------------------------
    # 损失函数
    # --------------------------------------------------------

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    # --------------------------------------------------------
    # 优化器
    # --------------------------------------------------------

    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    # --------------------------------------------------------
    # 学习率调度器
    # --------------------------------------------------------

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3,
        min_lr=1e-6
    )

    # --------------------------------------------------------
    # 训练状态
    # --------------------------------------------------------

    best_macro_f1 = -1.0

    best_val_accuracy = 0.0

    best_epoch = 0

    early_stop_counter = 0

    history = []

    print("\n========== 开始 ResNet18 训练 ==========")

    # --------------------------------------------------------
    # Epoch 循环
    # --------------------------------------------------------

    for epoch in range(1, args.epochs + 1):

        print(f"\n========== Epoch {epoch}/{args.epochs} ==========")

        current_lr = optimizer.param_groups[0]["lr"]

        print(f"学习率：{current_lr:.7f}")

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        val_loss, val_accuracy, val_macro_f1 = evaluate_model(
            model,
            val_loader,
            criterion,
            device
        )

        print(
            f"训练集 Loss：{train_loss:.4f} "
            f"Accuracy：{train_accuracy * 100:.2f}%"
        )

        print(
            f"验证集 Loss：{val_loss:.4f} "
            f"Accuracy：{val_accuracy * 100:.2f}%"
        )

        print(
            f"验证集 Macro F1：{val_macro_f1 * 100:.2f}%"
        )

        history.append([
            epoch,
            train_loss,
            train_accuracy,
            val_loss,
            val_accuracy,
            val_macro_f1,
            current_lr
        ])

        # 学习率根据验证集 Macro F1 调整
        scheduler.step(val_macro_f1)

        # ----------------------------------------------------
        # 保存最佳模型
        # ----------------------------------------------------

        if val_macro_f1 > best_macro_f1:

            best_macro_f1 = val_macro_f1

            best_val_accuracy = val_accuracy

            best_epoch = epoch

            early_stop_counter = 0

            checkpoint = {

                "model_state_dict": model.state_dict(),

                "class_names": CLASS_NAMES,

                "class_to_idx": {
                    name: i
                    for i, name in enumerate(CLASS_NAMES)
                },

                "num_classes": NUM_CLASSES,

                "image_size": IMAGE_SIZE,

                "input_channels": 1,

                "normalization_mean": [0.5],

                "normalization_std": [0.5],

                "best_val_accuracy": best_val_accuracy,

                "best_val_macro_f1": best_macro_f1,

                "best_epoch": best_epoch,

                "model_name": "ResNet18",

                "version": "V4",

                "pretrained_from": None,

                "class_weight_power": CLASS_WEIGHT_POWER,

                "augmentation": [
                    "HorizontalFlip",
                    "Rotation",
                    "ColorJitter"
                ]

            }

            temp_path = MODEL_DIR / "emotion_model_v4.tmp.pth"

            torch.save(
                checkpoint,
                temp_path
            )

            temp_path.replace(
                OUTPUT_MODEL_PATH
            )

            print("发现更好的模型，已保存。")

        else:

            early_stop_counter += 1

            print(
                "验证集 Macro F1 没有提升，"
                f"连续 {early_stop_counter} 轮未提升。"
            )

        # ----------------------------------------------------
        # Early Stopping
        # ----------------------------------------------------

        if early_stop_counter >= PATIENCE:

            print("\n触发 Early Stopping，提前结束训练。")

            break

    # --------------------------------------------------------
    # 保存训练记录
    # --------------------------------------------------------

    save_history(history)

    # --------------------------------------------------------
    # 加载最佳模型
    # --------------------------------------------------------

    print("\n========== ResNet18 训练结束 ==========")

    print(f"最佳训练轮数：{best_epoch}")

    print(
        f"最佳验证集 Accuracy："
        f"{best_val_accuracy * 100:.2f}%"
    )

    print(
        f"最佳验证集 Macro F1："
        f"{best_macro_f1 * 100:.2f}%"
    )

    print(f"模型保存位置：{OUTPUT_MODEL_PATH}")

    if not OUTPUT_MODEL_PATH.exists():

        raise RuntimeError("训练未能生成 V4 模型文件。")

    checkpoint = torch.load(
        OUTPUT_MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print("\n已加载验证集表现最好的 V4 模型。")

    # --------------------------------------------------------
    # 最终测试
    # --------------------------------------------------------

    final_test(
        model,
        test_loader,
        device
    )

    print("\n========== V4 全部训练流程完成 ==========")


if __name__ == "__main__":

    main()
