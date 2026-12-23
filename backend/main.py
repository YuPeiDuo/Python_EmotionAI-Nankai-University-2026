# backend/main.py

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.core.runtime import runtime
from backend.api.image import router as image_router
from backend.api.realtime import router as realtime_router
from backend.api.statistics import router as statistics_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """管理后端启动和关闭过程。"""

    print("=" * 55)
    print("EmotionAI 后端正在启动")
    print("=" * 55)

    # 初始化图片分析服务
    try:
        runtime.initialize_image_service()
    except Exception as error:
        print(f"图片分析服务初始化失败：{error}")

    # 初始化实时分析服务
    try:
        runtime.initialize_realtime_service()
    except Exception as error:
        print(f"实时分析服务初始化失败：{error}")

    print("=" * 55)
    print("EmotionAI 后端启动流程完成")
    print("=" * 55)

    yield

    print("\nEmotionAI 后端正在关闭...")

    runtime.close()

    print("EmotionAI 后端已关闭")


app = FastAPI(
    title="EmotionAI 人脸表情识别系统",
    description=(
        "基于 MediaPipe 和 FER2013 CNN 的"
        "人脸检测、情绪识别、头部姿态和面部动作分析系统"
    ),
    version="1.0.0",
    lifespan=lifespan
)


# 跨域配置，方便后续 Vue 前端调用
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# 注册路由
app.include_router(image_router)
app.include_router(realtime_router)
app.include_router(statistics_router)


@app.get("/", tags=["系统"])
async def root():
    """后端首页。"""

    return {
        "success": True,
        "name": "EmotionAI",
        "version": "1.0.0",
        "message": "EmotionAI 后端运行正常"
    }


@app.get("/api/health", tags=["系统"])
async def health_check():
    """检查各分析服务的运行状态。"""

    image_ready = runtime.image_service is not None

    realtime_ready = (
        runtime.realtime_service is not None
    )

    return {
        "success": image_ready or realtime_ready,
        "service": "EmotionAI",
        "status": (
            "running"
            if image_ready or realtime_ready
            else "unavailable"
        ),
        "modules": {
            "image_analysis": (
                "ready" if image_ready else "unavailable"
            ),
            "realtime_analysis": (
                "ready" if realtime_ready else "unavailable"
            )
        }
    }