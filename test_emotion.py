
import cv2
import sys

from pathlib import Path

from backend.services.emotion_service import EmotionService


def main():

    print("=" * 50)
    print("EmotionAI V3 情绪识别服务测试")
    print("=" * 50)

    # 项目根目录
    project_root = Path(__file__).resolve().parent

    # 测试图片路径
    if len(sys.argv) >= 2:

        image_path = Path(sys.argv[1])

    else:

        print("\n请提供一张测试人脸图片路径。")

        print(
            '例如：python test_emotion.py "D:\\EmotionAI\\test.jpg"'
        )

        return

    if not image_path.exists():

        print(f"\n图片不存在：{image_path}")

        return

    # 读取图片
    image = cv2.imread(
        str(image_path)
    )

    if image is None:

        print("\n图片读取失败！")

        return

    print(f"\n图片路径：{image_path}")

    print(f"图片尺寸：{image.shape}")

    # 初始化服务
    with EmotionService() as emotion_service:

        print("\n开始情绪识别...")

        result = emotion_service.predict(
            image
        )

        print("\n========== 情绪识别结果 ==========")

        print(f"识别状态：{result['success']}")

        print(
            f"最终情绪：{result['emotion_cn']} "
            f"({result['emotion']})"
        )

        print(
            f"置信度：{result['confidence_percent']}%"
        )

        print("\n========== 七种情绪概率 ==========")

        for emotion, probability in result[
            "probabilities"
        ].items():

            emotion_cn = emotion_service.CLASS_NAMES_CN[
                emotion
            ]

            print(
                f"{emotion_cn:6s} "
                f"{probability * 100:7.2f}%"
            )

        print("\n========== Top 3 情绪 ==========")

        for index, item in enumerate(
            result["top3"],
            start=1
        ):

            print(
                f"{index}. "
                f"{item['emotion_cn']} "
                f"({item['emotion']}) "
                f"{item['probability'] * 100:.2f}%"
            )

    print("\n测试完成！")


if __name__ == "__main__":

    main()
