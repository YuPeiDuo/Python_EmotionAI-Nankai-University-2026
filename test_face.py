
import json
import sys
from pathlib import Path

import cv2

from backend.services.face_service import FaceAnalysisService
from backend.services.pose_service import HeadPoseService
from backend.services.blendshape_service import BlendshapeAnalysisService


def main():
    # 检查命令行参数
    if len(sys.argv) < 2:
        print("用法：python test_face.py 图片路径")
        return

    image_path = Path(sys.argv[1])

    # 检查图片是否存在
    if not image_path.exists():
        print(f"图片不存在：{image_path}")
        return

    # 读取图片
    image = cv2.imread(str(image_path))

    if image is None:
        print("图片读取失败，请检查图片格式")
        return

    face_service = None

    try:
        # 初始化人脸分析服务
        print("正在加载 MediaPipe Face Landmarker...")
        face_service = FaceAnalysisService()

        # 初始化面部动作分析服务
        blendshape_service = BlendshapeAnalysisService(
            action_threshold=0.5
        )

        # 分析图片
        print("正在分析图片...")
        result = face_service.analyze(image)

        print("\n========== 人脸分析结果 ==========")
        print("分析成功：", result["success"])
        print(
            "图片尺寸：",
            result["image_width"],
            "x",
            result["image_height"]
        )
        print("检测到的人脸数量：", result["face_count"])

        # 遍历所有检测到的人脸
        for face in result["faces"]:

            print(
                f"\n========== 人脸 {face['face_id'] + 1} =========="
            )

            # ==============================
            # 1. 人脸基础信息
            # ==============================

            print("\n---------- 人脸基础信息 ----------")
            print("关键点数量：", face["landmark_count"])
            print("Blendshapes 数量：", len(face["blendshapes"]))
            print("边界框：", face["bounding_box"])

            # ==============================
            # 2. 头部姿态估计
            # ==============================

            print("\n---------- 头部姿态估计 ----------")

            pose = HeadPoseService.analyze(
                face["facial_transformation_matrix"]
            )

            print("Pitch（绕 X 轴）：", pose["pitch"], "度")
            print("Yaw（绕 Y 轴）：", pose["yaw"], "度")
            print("Roll（绕 Z 轴）：", pose["roll"], "度")

            face["head_pose"] = pose

            # ==============================
            # 3. Blendshapes 面部动作分析
            # ==============================

            print("\n---------- 面部动作分析 ----------")

            blendshape_result = blendshape_service.analyze(
                face["blendshapes"]
            )

            print(
                "有效 Blendshapes 数量：",
                blendshape_result["blendshape_count"]
            )

            print("\n分数最高的 10 个面部动作参数：")

            for item in blendshape_result["top_blendshapes"]:
                print(
                    f"{item['name']:<25} "
                    f"{item['score']:.4f}"
                )

            print("\n重点面部动作指标：")

            for action, score in blendshape_result[
                "action_scores"
            ].items():
                print(
                    f"{action:<20} "
                    f"{score:.4f}"
                )

            print("\n检测到的面部动作：")

            detected_actions = blendshape_result[
                "detected_actions"
            ]

            if detected_actions:
                for action in detected_actions:
                    print(
                        f"{action['name']}："
                        f"{action['score']:.4f}"
                    )
            else:
                print("没有面部动作达到当前判断阈值")

            # 将分析结果保存到人脸数据中
            face["blendshape_analysis"] = blendshape_result

        # ==============================
        # 4. 保存 JSON 结果
        # ==============================

        output_dir = Path("outputs")
        output_dir.mkdir(exist_ok=True)

        output_path = output_dir / "face_analysis.json"

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(
                result,
                f,
                ensure_ascii=False,
                indent=4
            )

        print("\n========== 分析完成 ==========")
        print("完整分析结果已保存：", output_path.resolve())

    except Exception as e:
        print("\n分析过程中发生错误：", e)
        raise

    finally:
        # 释放 MediaPipe 资源
        if face_service is not None:
            face_service.close()


if __name__ == "__main__":
    main()
