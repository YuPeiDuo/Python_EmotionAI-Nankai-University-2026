
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

from backend.core.paths import ascii_safe_model_path


class FaceAnalysisService:
    """
    MediaPipe 人脸分析服务。

    输入：OpenCV 读取的 BGR 图片
    输出：人脸关键点、Blendshapes、面部变换矩阵
    """

    def __init__(
        self,
        model_path: str | None = None,
        num_faces: int = 5,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
    ):
        # 项目根目录：D:/EmotionAI
        project_root = Path(__file__).resolve().parents[2]

        if model_path is None:
            model_path = str(
                project_root / "models" / "face_landmarker.task"
            )

        self.model_path = Path(model_path)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"找不到 MediaPipe 模型文件：{self.model_path}"
            )

        # MediaPipe Tasks API
        BaseOptions = mp.tasks.BaseOptions
        FaceLandmarker = mp.tasks.vision.FaceLandmarker
        FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
        RunningMode = mp.tasks.vision.RunningMode

        options = FaceLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=ascii_safe_model_path(self.model_path)
            ),
            running_mode=RunningMode.IMAGE,
            num_faces=num_faces,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_presence_confidence,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )

        self.landmarker = FaceLandmarker.create_from_options(options)

    def analyze(self, image: np.ndarray) -> dict[str, Any]:
        """
        分析一张图片。

        参数：
            image: OpenCV BGR 格式图片

        返回：
            包含人脸数量、关键点、Blendshapes、
            面部变换矩阵的字典
        """

        if image is None or not isinstance(image, np.ndarray):
            raise ValueError("输入图片无效")

        if image.size == 0:
            raise ValueError("输入图片为空")

        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("图片必须是三通道 BGR 格式")

        height, width = image.shape[:2]

        # OpenCV BGR 转 MediaPipe 所需的 RGB
        rgb_image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_image
        )

        # 执行人脸关键点检测
        result = self.landmarker.detect(mp_image)

        faces = []

        for face_index, landmarks in enumerate(result.face_landmarks):

            # 1. 提取关键点
            landmark_data = []

            for point in landmarks:
                landmark_data.append({
                    "x": float(point.x),
                    "y": float(point.y),
                    "z": float(point.z),

                    # 转换为原始图片中的像素坐标
                    "pixel_x": int(round(point.x * width)),
                    "pixel_y": int(round(point.y * height)),
                })

            # 2. 根据关键点计算人脸边界框
            xs = [point["x"] for point in landmark_data]
            ys = [point["y"] for point in landmark_data]

            x_min = max(0.0, min(xs))
            y_min = max(0.0, min(ys))
            x_max = min(1.0, max(xs))
            y_max = min(1.0, max(ys))

            bounding_box = {
                "x_min": int(x_min * width),
                "y_min": int(y_min * height),
                "x_max": int(x_max * width),
                "y_max": int(y_max * height),
                "width": int((x_max - x_min) * width),
                "height": int((y_max - y_min) * height),
            }

            # 3. 提取 Blendshapes
            blendshapes = []

            if (
                result.face_blendshapes
                and face_index < len(result.face_blendshapes)
            ):
                for category in result.face_blendshapes[face_index]:
                    blendshapes.append({
                        "name": category.category_name,
                        "score": float(category.score),
                    })

            # 4. 提取面部变换矩阵
            transformation_matrix = None

            if (
                result.facial_transformation_matrixes
                and face_index < len(
                    result.facial_transformation_matrixes
                )
            ):
                matrix = result.facial_transformation_matrixes[
                    face_index
                ]

                transformation_matrix = np.asarray(
                    matrix
                ).tolist()

            faces.append({
                "face_id": face_index,
                "landmark_count": len(landmark_data),
                "bounding_box": bounding_box,
                "landmarks": landmark_data,
                "blendshapes": blendshapes,
                "facial_transformation_matrix":
                    transformation_matrix,
            })

        return {
            "success": True,
            "image_width": width,
            "image_height": height,
            "face_count": len(faces),
            "faces": faces,
        }

    def close(self):
        """释放 MediaPipe 资源。"""
        if self.landmarker is not None:
            self.landmarker.close()
            self.landmarker = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
