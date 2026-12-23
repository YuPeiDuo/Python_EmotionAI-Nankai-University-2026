import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.services.face_service import FaceAnalysisService
from backend.services.pose_service import HeadPoseService
from backend.services.blendshape_service import BlendshapeAnalysisService
from backend.services.emotion_service import EmotionService
from backend.core.paths import write_image


class ImageAnalysisService:
    """
    EmotionAI 单张图片完整分析服务。

    分析流程：
    1. MediaPipe 检测人脸
    2. 获取人脸边界框
    3. 扩展边界框并裁剪人脸
    4. 使用 V3 CNN 识别情绪
    5. 使用 HeadPoseService 分析头部姿态
    6. 使用 BlendshapeAnalysisService 分析面部动作
    7. 保存 JSON、裁剪人脸和标注图片
    """

    def __init__(
        self,
        face_padding_ratio: float = 0.20,
        action_threshold: float = 0.5
    ):
        if face_padding_ratio < 0:
            raise ValueError("人脸裁剪扩展比例不能小于 0")

        self.face_padding_ratio = face_padding_ratio

        print("\n正在初始化 EmotionAI 完整图片分析服务...")

        self.face_service = FaceAnalysisService()

        self.emotion_service = None

        try:
            self.emotion_service = EmotionService()
        except Exception:
            self.face_service.close()
            raise

        self.pose_service = HeadPoseService()

        self.blendshape_service = BlendshapeAnalysisService(
            action_threshold=action_threshold
        )

        print("EmotionAI 完整图片分析服务初始化成功！")

    def _crop_face(
        self,
        image: np.ndarray,
        bounding_box: dict[str, Any]
    ) -> tuple[np.ndarray, dict[str, int]]:
        """
        根据人脸边界框裁剪人脸，并向四周扩展一定比例。
        """

        image_height, image_width = image.shape[:2]

        x_min = int(bounding_box["x_min"])
        y_min = int(bounding_box["y_min"])
        x_max = int(bounding_box["x_max"])
        y_max = int(bounding_box["y_max"])

        face_width = x_max - x_min
        face_height = y_max - y_min

        if face_width <= 0 or face_height <= 0:
            raise ValueError("检测到的人脸边界框无效")

        padding_x = int(face_width * self.face_padding_ratio)
        padding_y = int(face_height * self.face_padding_ratio)

        crop_x_min = max(0, x_min - padding_x)
        crop_y_min = max(0, y_min - padding_y)

        crop_x_max = min(
            image_width,
            x_max + padding_x
        )

        crop_y_max = min(
            image_height,
            y_max + padding_y
        )

        face_image = image[
            crop_y_min:crop_y_max,
            crop_x_min:crop_x_max
        ]

        if face_image.size == 0:
            raise ValueError("人脸裁剪结果为空")

        crop_info = {
            "x_min": crop_x_min,
            "y_min": crop_y_min,
            "x_max": crop_x_max,
            "y_max": crop_y_max,
            "width": crop_x_max - crop_x_min,
            "height": crop_y_max - crop_y_min
        }

        return face_image, crop_info

    @staticmethod
    def _analyze_pose(face: dict[str, Any]):
        matrix = face.get("facial_transformation_matrix")

        if matrix is None:
            return {
                "success": False,
                "message": "未获取到面部变换矩阵"
            }

        try:
            result = HeadPoseService.analyze(matrix)

            return {
                "success": True,
                **result
            }

        except Exception as exc:
            return {
                "success": False,
                "message": str(exc)
            }

    def _analyze_blendshapes(self, face: dict[str, Any]):
        blendshapes = face.get("blendshapes", [])

        if not blendshapes:
            return {
                "success": False,
                "message": "未获取到 Blendshapes"
            }

        try:
            return self.blendshape_service.analyze(
                blendshapes
            )

        except Exception as exc:
            return {
                "success": False,
                "message": str(exc)
            }

    @staticmethod
    def _draw_face_result(
        image: np.ndarray,
        bounding_box: dict[str, Any],
        emotion_result: dict[str, Any],
        face_id: int
    ):
        x_min = int(bounding_box["x_min"])
        y_min = int(bounding_box["y_min"])
        x_max = int(bounding_box["x_max"])
        y_max = int(bounding_box["y_max"])

        cv2.rectangle(
            image,
            (x_min, y_min),
            (x_max, y_max),
            (0, 255, 0),
            3
        )

        label = (
            f"Face {face_id + 1}: "
            f"{emotion_result['emotion']} "
            f"{emotion_result['confidence_percent']:.2f}%"
        )

        text_y = max(30, y_min - 12)

        cv2.putText(
            image,
            label,
            (x_min, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )

    def analyze(
        self,
        image: np.ndarray,
        output_dir: str | Path | None = None
    ) -> dict[str, Any]:
        """
        分析一张 OpenCV BGR 图片。

        output_dir 不为空时，保存：
        - full_analysis.json
        - annotated_result.jpg
        - face_1.jpg、face_2.jpg 等
        """

        if image is None or not isinstance(image, np.ndarray):
            raise ValueError("输入图片无效")

        if image.size == 0:
            raise ValueError("输入图片为空")

        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("输入图片必须是三通道 BGR 图片")

        image_height, image_width = image.shape[:2]

        annotated_image = image.copy()

        print("\n正在使用 MediaPipe 检测人脸...")

        face_data = self.face_service.analyze(image)

        face_count = face_data["face_count"]

        print(f"检测到人脸数量：{face_count}")

        results = []

        if face_count == 0:
            print("没有检测到人脸。")

        for face_index, face in enumerate(face_data["faces"]):
            print(
                f"\n正在分析第 {face_index + 1} 张人脸..."
            )

            bounding_box = face["bounding_box"]

            # 1. 裁剪人脸
            face_image, crop_info = self._crop_face(
                image,
                bounding_box
            )

            # 2. V3 情绪识别
            emotion_result = self.emotion_service.predict(
                face_image
            )

            # 3. 头部姿态
            pose_result = self._analyze_pose(face)

            # 4. Blendshapes 面部动作
            blendshape_result = self._analyze_blendshapes(
                face
            )

            # 5. 绘制人脸框和情绪标签
            self._draw_face_result(
                annotated_image,
                bounding_box,
                emotion_result,
                face_index
            )

            face_result = {
                "face_id": face_index,
                "bounding_box": bounding_box,
                "crop_info": crop_info,
                "crop_image_size": {
                    "width": int(face_image.shape[1]),
                    "height": int(face_image.shape[0])
                },
                "landmark_count": face["landmark_count"],
                "emotion": emotion_result,
                "head_pose": pose_result,
                "blendshape_analysis": blendshape_result
            }

            results.append(face_result)

            print(
                f"情绪：{emotion_result['emotion_cn']} "
                f"({emotion_result['confidence_percent']:.2f}%)"
            )

            if pose_result["success"]:
                print(
                    "头部姿态："
                    f"Pitch={pose_result['pitch']}°，"
                    f"Yaw={pose_result['yaw']}°，"
                    f"Roll={pose_result['roll']}°"
                )
            else:
                print(
                    f"头部姿态分析失败：{pose_result['message']}"
                )

            if blendshape_result.get("success"):
                print(
                    "Blendshapes 分析完成，"
                    f"检测到 {blendshape_result['blendshape_count']} 个动作参数"
                )

        analysis_result = {
            "success": True,
            "image_width": int(image_width),
            "image_height": int(image_height),
            "face_count": int(face_count),
            "model": "EmotionAI-CNN-V3",
            "faces": results
        }

        # 保存结果文件
        if output_dir is not None:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)

            # 保存每张裁剪人脸
            for face_result in results:
                face_id = face_result["face_id"]

                crop_info = face_result["crop_info"]

                face_image = image[
                    crop_info["y_min"]:crop_info["y_max"],
                    crop_info["x_min"]:crop_info["x_max"]
                ]

                face_file = output_path / f"face_{face_id + 1}.jpg"

                if not write_image(face_file, face_image):
                    raise IOError(
                        f"无法保存裁剪人脸图片：{face_file}"
                    )

            # 保存标注图片
            annotated_file = (
                output_path / "annotated_result.jpg"
            )

            if not write_image(annotated_file, annotated_image):
                raise IOError(
                    f"无法保存标注图片：{annotated_file}"
                )

            analysis_result["output_files"] = {
                "annotated_image": str(annotated_file),
                "face_images": [
                    str(
                        output_path / f"face_{i + 1}.jpg"
                    )
                    for i in range(len(results))
                ],
                "json": str(
                    output_path / "full_analysis.json"
                )
            }

            json_file = output_path / "full_analysis.json"

            with open(
                json_file,
                "w",
                encoding="utf-8"
            ) as file:
                json.dump(
                    analysis_result,
                    file,
                    ensure_ascii=False,
                    indent=4
                )

            print("\n分析文件保存成功：")
            print(f"JSON：{json_file}")
            print(f"标注图片：{annotated_file}")

        return analysis_result

    def close(self):
        if self.face_service is not None:
            self.face_service.close()
            self.face_service = None

        if self.emotion_service is not None:
            self.emotion_service.close()
            self.emotion_service = None

        print("EmotionAI 完整图片分析服务已关闭。")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()