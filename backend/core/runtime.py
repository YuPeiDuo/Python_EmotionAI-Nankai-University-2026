# backend/core/runtime.py

import os
import threading
from collections import Counter
from datetime import datetime

from backend.services.image_analysis_service import ImageAnalysisService
from backend.services.realtime_service import RealtimeAnalysisService


class EmotionAIRuntime:
    """EmotionAI 后端运行时资源管理。"""

    def __init__(self):
        self.project_root = os.path.dirname(
            os.path.dirname(
                os.path.dirname(os.path.abspath(__file__))
            )
        )

        self.output_dir = os.path.join(
            self.project_root,
            "outputs"
        )

        os.makedirs(self.output_dir, exist_ok=True)

        self.image_service = None
        self.realtime_service = None

        self.realtime_lock = None
        self.statistics_lock = threading.Lock()

        self.emotion_counter = Counter()
        self.total_frames = 0
        self.total_faces = 0

        self.start_time = datetime.now()

    def initialize_image_service(self):
        """初始化单张图片分析服务。"""

        if self.image_service is not None:
            return

        self.image_service = ImageAnalysisService()

        print("单张图片分析服务初始化成功")

    def initialize_realtime_service(self):
        """初始化实时分析服务。"""

        if self.realtime_service is not None:
            return

        import asyncio

        self.realtime_service = RealtimeAnalysisService(
            num_faces=5,
            emotion_interval=3
        )

        self.realtime_lock = asyncio.Lock()

        print("实时分析服务初始化成功")

    def record_realtime_result(self, result):
        """记录一帧实时分析结果。"""

        with self.statistics_lock:

            self.total_frames += 1

            for face in result.get("faces", []):

                emotion_result = face.get("emotion")

                if not emotion_result:
                    continue

                if not emotion_result.get("success"):
                    continue

                emotion = emotion_result.get("emotion")

                if emotion:
                    self.emotion_counter[emotion] += 1
                    self.total_faces += 1

    def get_statistics(self):
        """获取当前情绪统计数据。"""

        with self.statistics_lock:

            counter = dict(self.emotion_counter)

            total_predictions = sum(counter.values())

            emotion_names = {
                "angry": "愤怒",
                "disgust": "厌恶",
                "fear": "恐惧",
                "happy": "开心",
                "neutral": "中性",
                "sad": "悲伤",
                "surprise": "惊讶"
            }

            emotions = []

            for emotion, count in sorted(
                counter.items(),
                key=lambda item: item[1],
                reverse=True
            ):

                percentage = (
                    count / total_predictions * 100
                    if total_predictions > 0
                    else 0
                )

                emotions.append({
                    "emotion": emotion,
                    "emotion_cn": emotion_names.get(
                        emotion,
                        emotion
                    ),
                    "count": count,
                    "percentage": round(percentage, 2)
                })

            elapsed_time = (
                datetime.now() - self.start_time
            ).total_seconds()

            return {
                "success": True,
                "total_frames": self.total_frames,
                "total_faces": self.total_faces,
                "total_predictions": total_predictions,
                "elapsed_seconds": round(elapsed_time, 2),
                "emotions": emotions
            }

    def reset_statistics(self):
        """重置统计数据。"""

        with self.statistics_lock:
            self.emotion_counter.clear()
            self.total_frames = 0
            self.total_faces = 0
            self.start_time = datetime.now()

    def close(self):
        """释放所有模型资源。"""

        if self.image_service is not None:
            try:
                self.image_service.close()
            except Exception as error:
                print(f"关闭图片分析服务失败：{error}")

            self.image_service = None

        if self.realtime_service is not None:
            try:
                self.realtime_service.close()
            except Exception as error:
                print(f"关闭实时分析服务失败：{error}")

            self.realtime_service = None

        print("EmotionAI 后端资源释放完成")


runtime = EmotionAIRuntime()