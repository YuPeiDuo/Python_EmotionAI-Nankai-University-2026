
from training.dataset import (
    create_datasets,
    create_dataloaders,
    print_dataset_info
)


def main():
    print("开始检查 FER2013 数据集...")

    # 1. 检查数据集目录和图片数量
    print_dataset_info()

    # 2. 创建 DataLoader
    print("\n========== DataLoader 测试 ==========")

    train_loader, test_loader, class_to_idx = (
        create_dataloaders(
            batch_size=64,
            num_workers=0
        )
    )

    print("训练集批次数量：", len(train_loader))
    print("测试集批次数量：", len(test_loader))

    print("\n类别映射：", class_to_idx)

    # 3. 读取一个训练批次
    images, labels = next(iter(train_loader))

    print("\n========== 批次数据检查 ==========")

    print("图片批次形状：", tuple(images.shape))
    print("标签批次形状：", tuple(labels.shape))

    print("图片数据类型：", images.dtype)
    print("标签数据类型：", labels.dtype)

    print(
        "图片像素范围：",
        float(images.min()),
        "至",
        float(images.max())
    )

    print("当前批次标签：", labels.tolist())

    print("\nFER2013 数据集测试全部完成！")


if __name__ == "__main__":
    main()
