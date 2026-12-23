import argparse
import json
from pathlib import Path

import cv2

from backend.services.image_analysis_service import (
    ImageAnalysisService
)


DEFAULT_IMAGE = Path(r"D:\EmotionAI\test.jpg")

OUTPUT_DIR = Path(r"D:\EmotionAI\outputs")


def print_result(result):
    print("\n")
    print("=" * 55)
    print("EmotionAI 完整人脸分析结果")
    print("=" * 55)

    print(f"图片尺寸：{result['image_width']} × {result['image_height']}")
    print(f"检测到人脸数量：{result['face_count']}")

    if result["face_count"] == 0:
        print("\n没有检测到人脸，无法进行情绪识别。")
        return

    for face in result["faces"]:
        print("\n" + "-" * 45)
        print(f"人脸 {face['face_id'] + 1}")
        print("-" * 45)

        box = face["bounding_box"]

        print("\n【人脸位置】")
        print(f"X：{box['x_min']} ~ {box['x_max']}")
        print(f"Y：{box['y_min']} ~ {box['y_max']}")
        print(f"宽度：{box['width']}")
        print(f"高度：{box['height']}")

        emotion = face["emotion"]

        print("\n【情绪识别】")
        print(
            f"最终情绪：{emotion['emotion_cn']} "
            f"({emotion['emotion']})"
        )
        print(
            f"置信度：{emotion['confidence_percent']:.2f}%"
        )

        print("\n七种情绪概率：")

        for name, probability in emotion["probabilities"].items():
            name_cn = emotion["top3"]

            # 从情绪服务映射中文名称
            from backend.services.emotion_service import EmotionService

            emotion_cn = EmotionService.CLASS_NAMES_CN[name]

            print(
                f"  {emotion_cn:<6} "
                f"{probability * 100:>7.2f}%"
            )

        print("\n【Top 3 情绪】")

        for index, item in enumerate(emotion["top3"], start=1):
            print(
                f"  {index}. {item['emotion_cn']} "
                f"({item['emotion']}) "
                f"{item['probability_percent']:.2f}%"
            )

        print("\n【头部姿态】")

        pose = face["head_pose"]

        if pose["success"]:
            print(f"Pitch：{pose['pitch']}°")
            print(f"Yaw：{pose['yaw']}°")
            print(f"Roll：{pose['roll']}°")
        else:
            print(f"分析失败：{pose['message']}")

        print("\n【面部动作】")

        blendshape = face["blendshape_analysis"]

        if blendshape.get("success"):
            print(
                f"Blendshapes 数量："
                f"{blendshape['blendshape_count']}"
            )

            print("重点动作分数：")

            for action, score in blendshape[
                "action_scores"
            ].items():
                print(f"  {action:<18} {score:.4f}")

            detected = blendshape["detected_actions"]

            if detected:
                print("\n达到阈值的动作：")

                for item in detected:
                    print(
                        f"  {item['name']}："
                        f"{item['score']:.4f}"
                    )
            else:
                print("  没有动作达到当前判定阈值。")
        else:
            print(f"分析失败：{blendshape.get('message')}")

    print("\n" + "=" * 55)
    print("完整分析结束！")
    print("=" * 55)

    if "output_files" in result:
        print("\n输出文件：")

        for name, path in result["output_files"].items():
            if isinstance(path, list):
                for item in path:
                    print(f"{name}：{item}")
            else:
                print(f"{name}：{path}")


def main():
    parser = argparse.ArgumentParser(
        description="EmotionAI 单张图片完整人脸分析"
    )

    parser.add_argument(
        "image",
        nargs="?",
        default=str(DEFAULT_IMAGE),
        help="待分析图片路径"
    )

    args = parser.parse_args()

    image_path = Path(args.image)

    print("=" * 55)
    print("EmotionAI 单张图片完整分析测试")
    print("=" * 55)

    print(f"\n图片路径：{image_path}")

    if not image_path.exists():
        raise FileNotFoundError(
            f"找不到测试图片：{image_path}"
        )

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(
            f"无法读取图片：{image_path}"
        )

    print(f"图片尺寸：{image.shape}")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print(f"输出目录：{OUTPUT_DIR}")

    with ImageAnalysisService() as service:
        result = service.analyze(
            image=image,
            output_dir=OUTPUT_DIR
        )

    print_result(result)

    print("\n测试完成！")


if __name__ == "__main__":
    main()