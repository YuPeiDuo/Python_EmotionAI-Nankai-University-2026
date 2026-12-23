
# backend/services/realtime_service.py

import os
import time
import cv2
import numpy as np
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from backend.services.emotion_service import EmotionService
from backend.services.pose_service import HeadPoseService
from backend.services.blendshape_service import BlendshapeAnalysisService
from backend.core.paths import ascii_safe_model_path


class RealtimeAnalysisService:
    """
    EmotionAI 实时人脸与情绪分析服务。

    功能：
    1. MediaPipe VIDEO 模式人脸检测
    2. 人脸关键点和边界框提取
    3. FER2013 七分类情绪识别
    4. 头部姿态分析
    5. Blendshapes 面部动作分析
    6. 实时画面绘制
    """

    CLASS_NAMES_CN = {
        "angry": "愤怒",
        "disgust": "厌恶",
        "fear": "恐惧",
        "happy": "开心",
        "neutral": "中性",
        "sad": "悲伤",
        "surprise": "惊讶"
    }

    def __init__(
        self,
        face_model_path=None,
        emotion_model_path=None,
        num_faces=5,
        emotion_interval=3
    ):
        project_root = os.path.dirname(
            os.path.dirname(
                os.path.dirname(os.path.abspath(__file__))
            )
        )

        if face_model_path is None:
            face_model_path = os.path.join(
                project_root,
                "models",
                "face_landmarker.task"
            )

        if emotion_model_path is None:
            emotion_model_path = os.path.join(
                project_root,
                "models",
                "emotion_model_v3.pth"
            )

        if not os.path.exists(face_model_path):
            raise FileNotFoundError(
                f"MediaPipe 模型不存在：{face_model_path}"
            )

        if not os.path.exists(emotion_model_path):
            raise FileNotFoundError(
                f"情绪识别模型不存在：{emotion_model_path}"
            )

        self.emotion_interval = max(1, int(emotion_interval))
        self.frame_count = 0
        self.start_time = time.perf_counter()
        self.last_timestamp_ms = -1

        # 缓存最近一次情绪识别结果
        self.emotion_cache = {}

        # 初始化 MediaPipe VIDEO 模式
        base_options = python.BaseOptions(
            model_asset_path=ascii_safe_model_path(face_model_path)
        )

        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=num_faces,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True
        )

        self.face_landmarker = (
            vision.FaceLandmarker.create_from_options(options)
        )

        # 初始化情绪识别服务
        self.emotion_service = EmotionService(
            model_path=emotion_model_path,
            device="cpu"
        )

        # 初始化姿态和动作分析服务
        self.pose_service = HeadPoseService()

        self.blendshape_service = BlendshapeAnalysisService(
            action_threshold=0.5
        )

        print("实时分析服务初始化成功！")
        print("MediaPipe：VIDEO 模式")
        print("情绪模型：EmotionAI V3")
        print("运行设备：CPU")

    @staticmethod
    def _get_bounding_box(landmarks, image_width, image_height):
        """根据人脸关键点计算边界框。"""

        x_values = [
            landmark.x * image_width
            for landmark in landmarks
        ]

        y_values = [
            landmark.y * image_height
            for landmark in landmarks
        ]

        x_min = max(0, int(min(x_values)))
        y_min = max(0, int(min(y_values)))
        x_max = min(image_width - 1, int(max(x_values)))
        y_max = min(image_height - 1, int(max(y_values)))

        return {
            "x_min": x_min,
            "y_min": y_min,
            "x_max": x_max,
            "y_max": y_max,
            "width": x_max - x_min,
            "height": y_max - y_min
        }

    @staticmethod
    def _get_blendshapes(categories):
        """
        将 MediaPipe Blendshapes 转换为分析服务需要的格式。

        注意：
        MediaPipe 原始字段是 category_name，
        BlendshapeAnalysisService 要求的字段是 name。
        """

        result = []

        for category in categories:
            name = getattr(category, "category_name", None)
            score = getattr(category, "score", None)

            if name is None or score is None:
                continue

            result.append({
                "name": str(name),
                "score": float(score)
            })

        return result

    @staticmethod
    def _crop_face(image, bounding_box, margin=0.2):
        """裁剪人脸，并适当扩大边界。"""

        height, width = image.shape[:2]

        x_min = bounding_box["x_min"]
        y_min = bounding_box["y_min"]
        x_max = bounding_box["x_max"]
        y_max = bounding_box["y_max"]

        face_width = x_max - x_min
        face_height = y_max - y_min

        margin_x = int(face_width * margin)
        margin_y = int(face_height * margin)

        x1 = max(0, x_min - margin_x)
        y1 = max(0, y_min - margin_y)
        x2 = min(width, x_max + margin_x)
        y2 = min(height, y_max + margin_y)

        if x2 <= x1 or y2 <= y1:
            return None

        face_image = image[y1:y2, x1:x2]

        if face_image.size == 0:
            return None

        return face_image

    def _get_timestamp(self):
        """生成严格递增的 VIDEO 时间戳。"""

        timestamp_ms = int(
            (time.perf_counter() - self.start_time) * 1000
        )

        timestamp_ms = max(
            timestamp_ms,
            self.last_timestamp_ms + 1
        )

        self.last_timestamp_ms = timestamp_ms

        return timestamp_ms

    def process_frame(self, frame):
        """
        分析一帧摄像头画面。

        参数：
            frame：OpenCV BGR 图像

        返回：
            success、face_count、faces、annotated_frame
        """

        if frame is None or not isinstance(frame, np.ndarray):
            raise ValueError("输入图像无效")

        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("输入图像必须是三通道 BGR 图像")

        self.frame_count += 1

        image_height, image_width = frame.shape[:2]

        # BGR 转 RGB
        rgb_image = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_image
        )

        # MediaPipe VIDEO 模式检测
        timestamp_ms = self._get_timestamp()

        detection_result = self.face_landmarker.detect_for_video(
            mp_image,
            timestamp_ms
        )

        annotated_frame = frame.copy()

        faces_result = []

        face_landmarks_list = detection_result.face_landmarks

        if not face_landmarks_list:
            self.emotion_cache.clear()

            return {
                "success": True,
                "face_count": 0,
                "faces": [],
                "annotated_frame": annotated_frame
            }

        blendshapes_list = (
            detection_result.face_blendshapes
            if detection_result.face_blendshapes
            else []
        )

        matrices_list = (
            detection_result.facial_transformation_matrixes
            if detection_result.facial_transformation_matrixes
            else []
        )

        for face_index, landmarks in enumerate(face_landmarks_list):

            face_id = face_index + 1

            bounding_box = self._get_bounding_box(
                landmarks,
                image_width,
                image_height
            )

            # ---------------- 人脸裁剪 ----------------

            face_image = self._crop_face(
                frame,
                bounding_box
            )

            # ---------------- 情绪识别 ----------------

            if (
                face_id not in self.emotion_cache
                or self.frame_count % self.emotion_interval == 0
            ):
                if face_image is not None:
                    try:
                        emotion_result = self.emotion_service.predict(
                            face_image
                        )

                        if emotion_result.get("success"):
                            self.emotion_cache[face_id] = emotion_result

                    except Exception as error:
                        print(
                            f"人脸 {face_id} 情绪识别失败：{error}"
                        )

            emotion_result = self.emotion_cache.get(
                face_id,
                None
            )

            # ---------------- Blendshapes 分析 ----------------

            blendshape_result = None
            blendshapes = []

            if face_index < len(blendshapes_list):

                raw_categories = blendshapes_list[face_index]

                blendshapes = self._get_blendshapes(
                    raw_categories
                )

                # 只有存在有效数据时才进行分析
                if blendshapes:
                    try:
                        blendshape_result = (
                            self.blendshape_service.analyze(
                                blendshapes
                            )
                        )

                    except Exception as error:
                        print(
                            f"人脸 {face_id} Blendshapes 分析失败：{error}"
                        )

            # ---------------- 头部姿态分析 ----------------

            pose_result = None

            if face_index < len(matrices_list):
                try:
                    matrix = np.asarray(
                        matrices_list[face_index],
                        dtype=np.float64
                    )

                    pose_result = self.pose_service.analyze(
                        matrix
                    )

                except Exception as error:
                    print(
                        f"人脸 {face_id} 姿态分析失败：{error}"
                    )

            # ---------------- 绘制人脸框 ----------------

            x1 = bounding_box["x_min"]
            y1 = bounding_box["y_min"]
            x2 = bounding_box["x_max"]
            y2 = bounding_box["y_max"]

            cv2.rectangle(
                annotated_frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # 绘制情绪标签
            if emotion_result:

                emotion = emotion_result.get(
                    "emotion",
                    "unknown"
                )

                emotion_cn = self.CLASS_NAMES_CN.get(
                    emotion,
                    emotion
                )

                confidence = emotion_result.get(
                    "confidence_percent",
                    0
                )

                label = f"{emotion_cn} {confidence:.1f}%"

                cv2.putText(
                    annotated_frame,
                    label,
                    (x1, max(25, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

            else:
                cv2.putText(
                    annotated_frame,
                    "Analyzing...",
                    (x1, max(25, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2
                )

            # 绘制关键点
            for landmark_index in range(
                0,
                len(landmarks),
                8
            ):
                landmark = landmarks[landmark_index]

                px = int(landmark.x * image_width)
                py = int(landmark.y * image_height)

                if (
                    0 <= px < image_width
                    and 0 <= py < image_height
                ):
                    cv2.circle(
                        annotated_frame,
                        (px, py),
                        1,
                        (255, 180, 0),
                        -1
                    )

            faces_result.append({
                "face_id": face_id,
                "bounding_box": bounding_box,
                "emotion": emotion_result,
                "head_pose": pose_result,
                "blendshapes": blendshape_result,
                "landmark_count": len(landmarks)
            })

        # ---------------- FPS 信息 ----------------

        fps = self.frame_count / max(
            time.perf_counter() - self.start_time,
            0.001
        )

        cv2.putText(
            annotated_frame,
            f"FPS: {fps:.1f}",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.putText(
            annotated_frame,
            f"Faces: {len(faces_result)}",
            (15, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        return {
            "success": True,
            "face_count": len(faces_result),
            "faces": faces_result,
            "annotated_frame": annotated_frame
        }

    def close(self):
        """释放模型资源。"""

        if getattr(self, "face_landmarker", None) is not None:
            self.face_landmarker.close()
            self.face_landmarker = None

        if getattr(self, "emotion_service", None) is not None:
            self.emotion_service.close()
            self.emotion_service = None

        print("实时分析服务资源已释放")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
