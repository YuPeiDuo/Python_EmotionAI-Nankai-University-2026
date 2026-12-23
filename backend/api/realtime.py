# backend/api/realtime.py

import cv2
import numpy as np

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool

from backend.core.runtime import runtime


router = APIRouter(
    tags=["实时分析"]
)


@router.websocket("/ws/realtime")
async def realtime_analysis(websocket: WebSocket):
    """
    实时人脸情绪分析 WebSocket。

    客户端：
        发送 JPEG 二进制图像帧。

    服务端：
        先发送 JSON 分析结果，
        再发送标注后的 JPEG 二进制图像。
    """

    await websocket.accept()

    print("新的实时分析客户端已连接")

    try:

        if (
            runtime.realtime_service is None
            or runtime.realtime_lock is None
        ):
            await websocket.send_json({
                "success": False,
                "message": "实时分析服务尚未初始化"
            })

            await websocket.close(code=1011)
            return

        while True:

            # 接收 JPEG 二进制数据
            image_bytes = await websocket.receive_bytes()

            if not image_bytes:
                await websocket.send_json({
                    "success": False,
                    "message": "接收到空图像"
                })
                continue

            # 解码图片
            image_array = np.frombuffer(
                image_bytes,
                dtype=np.uint8
            )

            frame = cv2.imdecode(
                image_array,
                cv2.IMREAD_COLOR
            )

            if frame is None:
                await websocket.send_json({
                    "success": False,
                    "message": "图像解码失败"
                })
                continue

            # 共享实时模型，避免多个连接同时操作模型
            async with runtime.realtime_lock:

                result = await run_in_threadpool(
                    runtime.realtime_service.process_frame,
                    frame
                )

            # 更新情绪统计
            runtime.record_realtime_result(result)

            annotated_frame = result.get(
                "annotated_frame"
            )

            # 编码标注后的图像
            success, encoded_image = cv2.imencode(
                ".jpg",
                annotated_frame
            )

            # 返回 JSON 分析结果
            response_data = {
                "success": result.get("success", False),
                "face_count": result.get("face_count", 0),
                "faces": result.get("faces", []),
                "statistics": runtime.get_statistics()
            }

            await websocket.send_json(response_data)

            # 返回标注后的 JPEG 图像
            if success:
                await websocket.send_bytes(
                    encoded_image.tobytes()
                )

    except WebSocketDisconnect:
        print("实时分析客户端已断开")

    except Exception as error:
        print(f"WebSocket 实时分析错误：{error}")

        try:
            await websocket.send_json({
                "success": False,
                "message": str(error)
            })

            await websocket.close(code=1011)

        except Exception:
            pass