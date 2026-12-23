import cv2
import torch
import numpy as np

from pathlib import Path
from torchvision import transforms

from training.model import EmotionCNN


class EmotionService:
    """EmotionAI V3 七分类情绪识别服务。"""

    CLASS_NAMES = [
        "angry",
        "disgust",
        "fear",
        "happy",
        "neutral",
        "sad",
        "surprise"
    ]

    CLASS_NAMES_CN = {
        "angry": "愤怒",
        "disgust": "厌恶",
        "fear": "恐惧",
        "happy": "开心",
        "neutral": "中性",
        "sad": "悲伤",
        "surprise": "惊讶"
    }

    IMAGE_SIZE = 48

    def __init__(self, model_path=None, device=None):
        self.project_root = Path(__file__).resolve().parents[2]

        if model_path is None:
            model_path = (
                self.project_root
                / "models"
                / "emotion_model_v3.pth"
            )

        self.model_path = Path(model_path)

        if device is None:
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            self.device = torch.device(device)

        if self.device.type == "cpu":
            torch.set_num_threads(4)

        self.model = None
        self.checkpoint = None

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((self.IMAGE_SIZE, self.IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

        self.load_model()

    def load_model(self):
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"情绪模型文件不存在：{self.model_path}"
            )

        print("\n正在加载 EmotionAI V3 情绪模型...")

        self.model = EmotionCNN(
            num_classes=len(self.CLASS_NAMES)
        )

        self.checkpoint = torch.load(
            self.model_path,
            map_location=self.device,
            weights_only=True
        )

        if "model_state_dict" not in self.checkpoint:
            raise KeyError("模型文件缺少 model_state_dict")

        checkpoint_classes = self.checkpoint.get("class_names")

        if checkpoint_classes is not None:
            if list(checkpoint_classes) != self.CLASS_NAMES:
                raise ValueError(
                    "模型类别顺序与当前服务定义不一致！"
                )

        self.model.load_state_dict(
            self.checkpoint["model_state_dict"]
        )

        self.model.to(self.device)
        self.model.eval()

        print("EmotionAI V3 模型加载成功！")
        print(f"模型路径：{self.model_path}")
        print(f"运行设备：{self.device}")
        print(f"情绪类别数量：{len(self.CLASS_NAMES)}")

        if "best_epoch" in self.checkpoint:
            print(
                f"模型最佳 Epoch："
                f"{self.checkpoint['best_epoch']}"
            )

        # 当前 checkpoint 中这两个值已经是百分数数值，
        # 例如 61.9861 表示 61.9861%，不能再次乘以 100。
        if "best_val_accuracy" in self.checkpoint:
            print(
                "最佳验证集准确率："
                f"{float(self.checkpoint['best_val_accuracy']):.2f}%"
            )

        if "best_val_macro_f1" in self.checkpoint:
            print(
                "最佳验证集 Macro F1："
                f"{float(self.checkpoint['best_val_macro_f1']):.2f}%"
            )

    def preprocess(self, face_image):
        if face_image is None:
            raise ValueError("输入的人脸图像为空")

        if not isinstance(face_image, np.ndarray):
            raise TypeError("输入图像必须是 numpy.ndarray")

        if face_image.size == 0:
            raise ValueError("输入图像尺寸为空")

        if face_image.ndim not in (2, 3):
            raise ValueError(
                f"不支持的图像维度：{face_image.shape}"
            )

        if face_image.ndim == 3:
            channels = face_image.shape[2]

            if channels == 3:
                face_image = cv2.cvtColor(
                    face_image,
                    cv2.COLOR_BGR2RGB
                )
            elif channels == 4:
                face_image = cv2.cvtColor(
                    face_image,
                    cv2.COLOR_BGRA2RGB
                )
            elif channels == 1:
                face_image = face_image[:, :, 0]
            else:
                raise ValueError(
                    f"不支持的图像通道数：{channels}"
                )

        if face_image.dtype != np.uint8:
            face_image = np.clip(
                face_image, 0, 255
            ).astype(np.uint8)

        image_tensor = self.transform(face_image)
        image_tensor = image_tensor.unsqueeze(0)
        image_tensor = image_tensor.to(self.device)

        return image_tensor

    def predict(self, face_image):
        if self.model is None:
            raise RuntimeError("情绪模型尚未加载")

        input_tensor = self.preprocess(face_image)

        with torch.inference_mode():
            logits = self.model(input_tensor)
            probabilities = torch.softmax(logits, dim=1)

        probabilities = probabilities[0].cpu().numpy()

        predicted_index = int(np.argmax(probabilities))
        predicted_emotion = self.CLASS_NAMES[predicted_index]
        predicted_emotion_cn = self.CLASS_NAMES_CN[
            predicted_emotion
        ]

        confidence = float(probabilities[predicted_index])

        emotion_probabilities = {
            emotion: round(float(probabilities[index]), 6)
            for index, emotion in enumerate(self.CLASS_NAMES)
        }

        sorted_emotions = sorted(
            emotion_probabilities.items(),
            key=lambda item: item[1],
            reverse=True
        )

        return {
            "success": True,
            "model": "EmotionAI-CNN-V3",
            "emotion": predicted_emotion,
            "emotion_cn": predicted_emotion_cn,
            "confidence": round(confidence, 6),
            "confidence_percent": round(confidence * 100, 2),
            "probabilities": emotion_probabilities,
            "top3": [
                {
                    "emotion": emotion,
                    "emotion_cn": self.CLASS_NAMES_CN[emotion],
                    "probability": probability,
                    "probability_percent": round(
                        probability * 100, 2
                    )
                }
                for emotion, probability in sorted_emotions[:3]
            ]
        }

    def close(self):
        if self.model is not None:
            del self.model
            self.model = None

        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        print("EmotionAI 情绪识别服务已关闭。")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()