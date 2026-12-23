# backend/core/paths.py

import shutil
import tempfile
from pathlib import Path

import cv2


def ascii_safe_model_path(model_path):
    """MediaPipe C++ 无法打开含中文的路径，必要时复制到纯英文临时目录。"""

    path = Path(model_path)

    if str(path).isascii():
        return str(path)

    cache_dir = Path(tempfile.gettempdir()) / "emotionai_models"
    cache_dir.mkdir(parents=True, exist_ok=True)

    target = cache_dir / path.name

    if (
        not target.exists()
        or target.stat().st_size != path.stat().st_size
        or target.stat().st_mtime < path.stat().st_mtime
    ):
        shutil.copy2(path, target)

    return str(target)


def write_image(path, image):
    """写入图片，兼容 OpenCV 无法直接保存中文路径的问题。"""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if str(path).isascii():
        return bool(cv2.imwrite(str(path), image))

    success, encoded = cv2.imencode(path.suffix or ".jpg", image)

    if not success:
        return False

    path.write_bytes(encoded.tobytes())
    return True
