# backend/api/image.py

import cv2
import numpy as np

from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse

from backend.core.runtime import runtime


router = APIRouter(
    prefix="/api/analyze",
    tags=["图片分析"]
)

MAX_IMAGE_SIZE = 10 * 1024 * 1024


@router.post("/image")
async def analyze_image(
    file: UploadFile = File(...)
):
    """
    上传一张图片，返回完整的人脸分析结果。

    支持：
    - 人脸检测
    - 七分类情绪识别
    - 头部姿态分析
    - Blendshapes 分析
    """

    if runtime.image_service is None:
        raise HTTPException(
            status_code=503,
            detail="图片分析服务尚未初始化"
        )

    contents = await file.read()

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="上传的图片为空"
        )

    if len(contents) > MAX_IMAGE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="图片大小不能超过 10 MB"
        )

    image_array = np.frombuffer(
        contents,
        dtype=np.uint8
    )

    image = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise HTTPException(
            status_code=400,
            detail="无法读取图片，请上传有效的图片文件"
        )

    try:
        result = await run_in_threadpool(
            runtime.image_service.analyze,
            image,
            runtime.output_dir
        )

        return JSONResponse(
            content=jsonable_encoder(result)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"图片分析失败：{str(error)}"
        )