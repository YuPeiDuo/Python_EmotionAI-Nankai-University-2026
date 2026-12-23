
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# =========================
# 路径配置
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_ROOT = PROJECT_ROOT / "data" / "fer2013"

TRAIN_DIR = DATA_ROOT / "train"
TEST_DIR = DATA_ROOT / "test"


# =========================
# 类别配置
# =========================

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


def get_transforms():
    """
    获取训练集和测试集的数据预处理方法。
    """

    train_transform = transforms.Compose([
        # FER2013 使用灰度图片
        transforms.Grayscale(num_output_channels=1),

        # 统一图片尺寸
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

        # 轻量级数据增强
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),

        # 转换为 Tensor
        transforms.ToTensor(),

        # 将像素值归一化到 [-1, 1]
        transforms.Normalize(
            mean=(0.5,),
            std=(0.5,)
        )
    ])

    test_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),

        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=(0.5,),
            std=(0.5,)
        )
    ])

    return train_transform, test_transform


def check_dataset_directories():
    """
    检查训练集和测试集目录是否存在，
    并检查七个类别文件夹是否齐全。
    """

    if not TRAIN_DIR.exists():
        raise FileNotFoundError(
            f"找不到训练集目录：{TRAIN_DIR}"
        )

    if not TEST_DIR.exists():
        raise FileNotFoundError(
            f"找不到测试集目录：{TEST_DIR}"
        )

    for directory in [TRAIN_DIR, TEST_DIR]:
        actual_classes = {
            path.name
            for path in directory.iterdir()
            if path.is_dir()
        }

        expected_classes = set(CLASS_NAMES)

        if actual_classes != expected_classes:
            raise ValueError(
                f"\n目录 {directory} 的类别文件夹不正确。\n"
                f"期望类别：{sorted(expected_classes)}\n"
                f"实际类别：{sorted(actual_classes)}"
            )


def create_datasets():
    """
    创建 FER2013 训练集和测试集。
    """

    check_dataset_directories()

    train_transform, test_transform = get_transforms()

    train_dataset = datasets.ImageFolder(
        root=str(TRAIN_DIR),
        transform=train_transform
    )

    test_dataset = datasets.ImageFolder(
        root=str(TEST_DIR),
        transform=test_transform
    )

    # 检查两个数据集的类别映射是否一致
    expected_mapping = {
        name: index
        for index, name in enumerate(CLASS_NAMES)
    }

    if train_dataset.class_to_idx != expected_mapping:
        raise ValueError(
            "训练集标签映射不符合预期："
            f"{train_dataset.class_to_idx}"
        )

    if test_dataset.class_to_idx != expected_mapping:
        raise ValueError(
            "测试集标签映射不符合预期："
            f"{test_dataset.class_to_idx}"
        )

    return train_dataset, test_dataset


def create_dataloaders(batch_size=64, num_workers=0):
    """
    创建训练集和测试集 DataLoader。

    参数：
        batch_size：每批次图片数量
        num_workers：数据加载进程数

    返回：
        train_loader
        test_loader
        class_to_idx
    """

    train_dataset, test_dataset = create_datasets()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False
    )

    return (
        train_loader,
        test_loader,
        train_dataset.class_to_idx
    )


def print_dataset_info():
    """
    打印数据集基本信息。
    """

    train_dataset, test_dataset = create_datasets()

    print("\n========== FER2013 数据集信息 ==========")

    print("数据集路径：", DATA_ROOT)

    print("\n类别标签映射：")

    for class_name, label in train_dataset.class_to_idx.items():
        print(f"{label}: {class_name}")

    print("\n训练集图片数量：", len(train_dataset))
    print("测试集图片数量：", len(test_dataset))

    print("\n各类别图片数量：")

    print("\n训练集：")

    for class_name in CLASS_NAMES:
        count = len(
            list((TRAIN_DIR / class_name).glob("*"))
        )
        print(f"{class_name:<12}: {count}")

    print("\n测试集：")

    for class_name in CLASS_NAMES:
        count = len(
            list((TEST_DIR / class_name).glob("*"))
        )
        print(f"{class_name:<12}: {count}")

    # 读取一张图片，检查处理结果
    image, label = train_dataset[0]

    print("\n图片预处理检查：")
    print("图片 Tensor 形状：", tuple(image.shape))
    print("图片标签：", label)
    print("图片数据类型：", image.dtype)
    print(
        "像素值范围：",
        float(image.min()),
        "至",
        float(image.max())
    )

    print("\n数据集读取检查完成。")


if __name__ == "__main__":
    print_dataset_info()
