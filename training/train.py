
import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support
)

from training.model import EmotionCNN


# ============================================================
# 1. 项目路径和配置
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_ROOT = PROJECT_ROOT / "data" / "fer2013"
MODEL_DIR = PROJECT_ROOT / "models"

# 第二版最佳模型：作为第三版微调的起点
PRETRAINED_MODEL_PATH = MODEL_DIR / "emotion_model_v2.pth"

# 第三版模型：不覆盖第一版和第二版
OUTPUT_MODEL_PATH = MODEL_DIR / "emotion_model_v3.pth"

CLASS_NAMES = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]

NUM_CLASSES = len(CLASS_NAMES)
IMAGE_SIZE = 48

SEED = 42

BATCH_SIZE = 64
EPOCHS = 30

LEARNING_RATE = 0.0001
WEIGHT_DECAY = 0.0001

VALIDATION_RATIO = 0.1
EARLY_STOPPING_PATIENCE = 8

NUM_WORKERS = 0


# ============================================================
# 2. 随机种子
# ============================================================

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 3. 数据预处理
# ============================================================

def get_transforms():

    # 第三版训练数据增强
    train_transform = transforms.Compose([

        transforms.Grayscale(
            num_output_channels=1
        ),

        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        ),

        transforms.RandomHorizontalFlip(
            p=0.5
        ),

        transforms.RandomRotation(
            degrees=10
        ),

        # 适度调整亮度和对比度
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

    # 验证集和测试集不使用随机增强
    val_transform = transforms.Compose([

        transforms.Grayscale(
            num_output_channels=1
        ),

        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.5],
            std=[0.5]
        )
    ])

    return train_transform, val_transform


# ============================================================
# 4. 加载数据集
# ============================================================

def load_datasets():

    print("\n正在加载 FER2013 数据集...")

    train_transform, val_transform = get_transforms()

    train_dir = DATA_ROOT / "train"
    test_dir = DATA_ROOT / "test"

    if not train_dir.exists():
        raise FileNotFoundError(
            f"训练集目录不存在：{train_dir}"
        )

    if not test_dir.exists():
        raise FileNotFoundError(
            f"测试集目录不存在：{test_dir}"
        )

    # 训练集使用增强
    train_dataset = datasets.ImageFolder(
        root=str(train_dir),
        transform=train_transform
    )

    # 验证集使用原始预处理
    val_dataset = datasets.ImageFolder(
        root=str(train_dir),
        transform=val_transform
    )

    # 测试集使用原始预处理
    test_dataset = datasets.ImageFolder(
        root=str(test_dir),
        transform=val_transform
    )

    expected_mapping = {
        name: index
        for index, name in enumerate(CLASS_NAMES)
    }

    if train_dataset.class_to_idx != expected_mapping:
        raise ValueError(
            "训练集类别映射错误！\n"
            f"实际：{train_dataset.class_to_idx}\n"
            f"预期：{expected_mapping}"
        )

    if val_dataset.class_to_idx != expected_mapping:
        raise ValueError("验证集类别映射错误！")

    if test_dataset.class_to_idx != expected_mapping:
        raise ValueError("测试集类别映射错误！")

    # 使用固定随机种子，保持与之前实验相同的划分方式
    generator = torch.Generator()
    generator.manual_seed(SEED)

    total_size = len(train_dataset)

    indices = torch.randperm(
        total_size,
        generator=generator
    ).tolist()

    val_size = int(
        total_size * VALIDATION_RATIO
    )

    train_size = total_size - val_size

    train_indices = indices[:train_size]
    val_indices = indices[train_size:]

    train_subset = Subset(
        train_dataset,
        train_indices
    )

    val_subset = Subset(
        val_dataset,
        val_indices
    )

    print(f"训练集数量：{len(train_subset)}")
    print(f"验证集数量：{len(val_subset)}")
    print(f"测试集数量：{len(test_dataset)}")

    return (
        train_subset,
        val_subset,
        test_dataset,
        train_dataset.targets,
        train_indices,
        expected_mapping
    )


# ============================================================
# 5. 计算第三版类别权重
# ============================================================

def calculate_class_weights(
    targets,
    train_indices
):

    counts = np.zeros(
        NUM_CLASSES,
        dtype=np.int64
    )

    for index in train_indices:

        label = targets[index]

        counts[label] += 1

    print("\n训练子集类别数量：")

    for index, name in enumerate(CLASS_NAMES):

        print(
            f"{name:12s}: {counts[index]}"
        )

    if np.any(counts == 0):
        raise ValueError(
            "存在没有训练样本的类别！"
        )

    total = counts.sum()

    # 第三版使用更温和的类别权重
    #
    # 第二版：指数 0.5（平方根）
    # 第三版：指数 0.25（四次方根）
    #
    # 这样可以减小少数类别权重过大的影响

    weights = (
        total / (NUM_CLASSES * counts)
    ) ** 0.25

    # 归一化，使平均权重为 1
    weights = weights / weights.mean()

    weights_tensor = torch.tensor(
        weights,
        dtype=torch.float32
    )

    print("\n第三版类别权重：")

    for index, name in enumerate(CLASS_NAMES):

        print(
            f"{name:12s}: {weights[index]:.4f}"
        )

    return weights_tensor


# ============================================================
# 6. 加载第二版最佳模型
# ============================================================

def load_pretrained_model(device):

    print("\n正在加载第二版最佳模型...")

    if not PRETRAINED_MODEL_PATH.exists():

        raise FileNotFoundError(
            f"第二版模型不存在：{PRETRAINED_MODEL_PATH}\n"
            "请检查 emotion_model_v2.pth 是否存在。"
        )

    checkpoint = torch.load(
        PRETRAINED_MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    if "model_state_dict" not in checkpoint:

        raise ValueError(
            "第二版模型中没有 model_state_dict！"
        )

    saved_class_names = checkpoint.get(
        "class_names"
    )

    if saved_class_names != CLASS_NAMES:

        raise ValueError(
            "第二版模型的类别顺序不正确！"
        )

    expected_mapping = {
        name: index
        for index, name in enumerate(CLASS_NAMES)
    }

    if checkpoint.get("class_to_idx") != expected_mapping:

        raise ValueError(
            "第二版模型的类别映射不正确！"
        )

    model = EmotionCNN(
        num_classes=NUM_CLASSES
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print("第二版模型加载成功！")

    print(
        "第二版最佳 Epoch：",
        checkpoint.get("best_epoch", "未知")
    )

    print(
        "第二版最佳验证准确率：",
        checkpoint.get("best_val_accuracy", "未知")
    )

    return model


# ============================================================
# 7. 单轮训练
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
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

        batch_size = labels.size(0)

        total_loss += (
            loss.item() * batch_size
        )

        predictions = outputs.argmax(dim=1)

        correct += (
            predictions == labels
        ).sum().item()

        total += batch_size

    average_loss = total_loss / total

    accuracy = correct / total * 100

    return average_loss, accuracy


# ============================================================
# 8. 验证或测试
# ============================================================

def evaluate(
    model,
    loader,
    criterion,
    device
):

    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    all_labels = []
    all_predictions = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            batch_size = labels.size(0)

            total_loss += (
                loss.item() * batch_size
            )

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += batch_size

            all_labels.extend(
                labels.cpu().numpy().tolist()
            )

            all_predictions.extend(
                predictions.cpu().numpy().tolist()
            )

    average_loss = total_loss / total

    accuracy = correct / total * 100

    return (
        average_loss,
        accuracy,
        all_labels,
        all_predictions
    )


# ============================================================
# 9. 计算 Macro F1
# ============================================================

def calculate_macro_f1(
    labels,
    predictions
):

    _, _, f1_scores, _ = precision_recall_fscore_support(
        labels,
        predictions,
        labels=list(range(NUM_CLASSES)),
        zero_division=0
    )

    return float(np.mean(f1_scores) * 100)


# ============================================================
# 10. 保存第三版最佳模型
# ============================================================

def save_best_model(
    model,
    epoch,
    accuracy,
    macro_f1,
    class_to_idx
):

    checkpoint = {

        "model_state_dict": model.state_dict(),

        "class_to_idx": class_to_idx,

        "class_names": CLASS_NAMES,

        "num_classes": NUM_CLASSES,

        "image_size": IMAGE_SIZE,

        "input_channels": 1,

        "normalization_mean": [0.5],

        "normalization_std": [0.5],

        "best_val_accuracy": accuracy,

        "best_val_macro_f1": macro_f1,

        "best_epoch": epoch,

        "model_name": "EmotionCNN",

        "version": "v3",

        "pretrained_from": "emotion_model_v2.pth",

        "class_weight_power": 0.25,

        "augmentation": "ColorJitter"
    }

    # 先写临时文件，再替换，减少写入中断导致文件损坏的风险
    temp_path = OUTPUT_MODEL_PATH.with_name(
        OUTPUT_MODEL_PATH.stem + ".tmp.pth"
    )

    torch.save(
        checkpoint,
        temp_path
    )

    temp_path.replace(
        OUTPUT_MODEL_PATH
    )

    print("发现更好的模型，已保存。")


# ============================================================
# 11. 输出最终分类结果
# ============================================================

def print_test_results(
    labels,
    predictions
):

    matrix = confusion_matrix(
        labels,
        predictions,
        labels=list(range(NUM_CLASSES))
    )

    total = matrix.sum()

    correct = np.trace(matrix)

    accuracy = correct / total * 100

    precision, recall, f1, support = precision_recall_fscore_support(
        labels,
        predictions,
        labels=list(range(NUM_CLASSES)),
        zero_division=0
    )

    macro_f1 = np.mean(f1) * 100

    print("\n========== 测试集最终评估 ==========")

    print(f"测试集 Accuracy：{accuracy:.2f}%")

    print(f"测试集 Macro F1：{macro_f1:.2f}%")

    print("\n各类别指标：")

    for index, name in enumerate(CLASS_NAMES):

        class_accuracy = (
            matrix[index, index]
            / matrix[index].sum()
            * 100
            if matrix[index].sum() > 0
            else 0.0
        )

        print(
            f"{name:12s}: "
            f"Accuracy {class_accuracy:6.2f}% | "
            f"Precision {precision[index] * 100:6.2f}% | "
            f"Recall {recall[index] * 100:6.2f}% | "
            f"F1 {f1[index] * 100:6.2f}% | "
            f"样本数 {support[index]}"
        )

    print("\n混淆矩阵：")

    header = "真实类别 \\ 预测类别".ljust(16)

    for name in CLASS_NAMES:

        header += f"{name[:7]:>9}"

    print(header)

    for index, name in enumerate(CLASS_NAMES):

        row = name.ljust(16)

        for value in matrix[index]:

            row += f"{value:9d}"

        print(row)


# ============================================================
# 12. 主训练流程
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="EmotionAI CNN 第三版微调训练"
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

    if args.epochs <= 0 or args.batch_size <= 0:

        raise ValueError(
            "Epoch 和 Batch Size 必须大于 0！"
        )

    set_seed(SEED)

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.set_num_threads(4)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(
        "\n========== EmotionAI CNN 第三版微调 =========="
    )

    print(f"运行设备：{device}")

    print(f"最大训练轮数：{args.epochs}")

    print(f"Batch Size：{args.batch_size}")

    print(f"学习率：{LEARNING_RATE}")

    print(f"权重衰减：{WEIGHT_DECAY}")

    print("数据增强：HorizontalFlip + Rotation + ColorJitter")

    print("类别权重：四次方根倒数")

    # 加载数据集
    (
        train_dataset,
        val_dataset,
        test_dataset,
        targets,
        train_indices,
        class_to_idx
    ) = load_datasets()

    # DataLoader
    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
        generator=generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda")
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda")
    )

    # 计算第三版类别权重
    class_weights = calculate_class_weights(
        targets,
        train_indices
    ).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    # 加载第二版模型
    model = load_pretrained_model(device)

    # 重新初始化优化器
    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    # 学习率调度器：根据验证集 Macro F1 调整
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
        min_lr=1e-6
    )

    # 使用验证集 Macro F1 选择模型
    best_val_macro_f1 = -1.0
    best_val_accuracy = 0.0

    best_epoch = 0

    patience_counter = 0

    print("\n========== 开始第三版微调 ==========")

    for epoch in range(1, args.epochs + 1):

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"\n========== Epoch {epoch}/{args.epochs} =========="
        )

        print(f"学习率：{current_lr:.7f}")

        # 训练
        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        # 验证
        (
            val_loss,
            val_accuracy,
            val_labels,
            val_predictions
        ) = evaluate(
            model,
            val_loader,
            criterion,
            device
        )

        val_macro_f1 = calculate_macro_f1(
            val_labels,
            val_predictions
        )

        print(
            f"训练集 Loss：{train_loss:.4f} "
            f"Accuracy：{train_accuracy:.2f}%"
        )

        print(
            f"验证集 Loss：{val_loss:.4f} "
            f"Accuracy：{val_accuracy:.2f}%"
        )

        print(
            f"验证集 Macro F1：{val_macro_f1:.2f}%"
        )

        # 根据 Macro F1 调整学习率
        scheduler.step(val_macro_f1)

        # 根据 Macro F1 选择最佳模型
        if val_macro_f1 > best_val_macro_f1:

            best_val_macro_f1 = val_macro_f1

            best_val_accuracy = val_accuracy

            best_epoch = epoch

            patience_counter = 0

            save_best_model(
                model,
                epoch,
                val_accuracy,
                val_macro_f1,
                class_to_idx
            )

        else:

            patience_counter += 1

            print(
                f"验证集 Macro F1 没有提升，"
                f"连续 {patience_counter} 轮未提升。"
            )

        # Early Stopping
        if patience_counter >= EARLY_STOPPING_PATIENCE:

            print(
                "\n触发 Early Stopping，提前结束训练。"
            )

            break

    # ========================================================
    # 13. 加载第三版最佳模型
    # ========================================================

    print("\n========== 第三版训练结束 ==========")

    print(f"最佳训练轮数：{best_epoch}")

    print(
        f"最佳验证集 Accuracy：{best_val_accuracy:.2f}%"
    )

    print(
        f"最佳验证集 Macro F1：{best_val_macro_f1:.2f}%"
    )

    print(f"模型保存位置：{OUTPUT_MODEL_PATH}")

    if best_epoch == 0:

        raise RuntimeError(
            "没有生成有效的第三版模型！"
        )

    best_checkpoint = torch.load(
        OUTPUT_MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(
        best_checkpoint["model_state_dict"]
    )

    # 测试集只在训练完成后评估一次
    (
        test_loss,
        test_accuracy,
        test_labels,
        test_predictions
    ) = evaluate(
        model,
        test_loader,
        criterion,
        device
    )

    print(f"\n测试集 Loss：{test_loss:.4f}")

    print(f"测试集 Accuracy：{test_accuracy:.2f}%")

    print_test_results(
        test_labels,
        test_predictions
    )

    print("\n========== 第三版微调全部完成 ==========")

    print(f"第二版模型：{PRETRAINED_MODEL_PATH}")

    print(f"第三版模型：{OUTPUT_MODEL_PATH}")


if __name__ == "__main__":
    main()
