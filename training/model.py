
import torch
import torch.nn as nn


class EmotionCNN(nn.Module):
    """
    FER2013 七分类轻量级 CNN。

    输入：
        [batch_size, 1, 48, 48]

    输出：
        [batch_size, 7]

    输出为七个类别的 logits，训练时交给 CrossEntropyLoss。
    """

    def __init__(self, num_classes=7):
        super().__init__()

        # 第一组卷积：提取基础面部特征
        self.block1 = nn.Sequential(
            nn.Conv2d(
                in_channels=1,
                out_channels=32,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                in_channels=32,
                out_channels=32,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(kernel_size=2),
            nn.Dropout2d(p=0.15)
        )

        # 第二组卷积：提取更复杂的局部特征
        self.block2 = nn.Sequential(
            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                in_channels=64,
                out_channels=64,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(kernel_size=2),
            nn.Dropout2d(p=0.20)
        )

        # 第三组卷积：提取高级表情特征
        self.block3 = nn.Sequential(
            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                in_channels=128,
                out_channels=128,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(kernel_size=2),
            nn.Dropout2d(p=0.25)
        )

        # 自适应平均池化
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # 分类器
        self.classifier = nn.Sequential(
            nn.Flatten(),

            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),

            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)

        x = self.global_pool(x)

        x = self.classifier(x)

        return x


if __name__ == "__main__":
    model = EmotionCNN(num_classes=7)

    # 创建一批模拟输入
    test_input = torch.randn(4, 1, 48, 48)

    # 前向传播
    output = model(test_input)

    print("模型结构：")
    print(model)

    print("\n输入形状：", tuple(test_input.shape))
    print("输出形状：", tuple(output.shape))

    print("\nCNN 模型检查通过。")
