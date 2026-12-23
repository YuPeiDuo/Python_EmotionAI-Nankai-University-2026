import sys
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import torch
import torchvision
import fastapi
import uvicorn

print("=" * 45)
print("EmotionAI 后端环境检查")
print("=" * 45)

print("Python:", sys.version)
print("OpenCV:", cv2.__version__)
print("MediaPipe:", mp.__version__)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("PyTorch:", torch.__version__)
print("TorchVision:", torchvision.__version__)
print("FastAPI:", fastapi.__version__)
print("Uvicorn:", uvicorn.__version__)

print("\nCUDA 是否可用:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

print("\n所有依赖导入成功！")