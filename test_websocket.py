
# test_websocket.py

import asyncio
import json
import cv2
import time
import sys

try:
    import websockets
except ImportError:
    print("缺少 websockets 库，请先执行：")
    print("pip install websockets")
    sys.exit(1)


# ================= 配置区域 =================

WEBSOCKET_URL = "ws://127.0.0.1:8000/ws/realtime"

CAMERA_ID = 0

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

JPEG_QUALITY = 80

# ============================================


async def main():

    print("=" * 55)
    print("EmotionAI WebSocket 实时接口测试")
    print("=" * 55)

    camera = cv2.VideoCapture(CAMERA_ID)

    if not camera.isOpened():
        print("错误：无法打开摄像头！")
        return

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        CAMERA_WIDTH
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        CAMERA_HEIGHT
    )

    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    total_frames = 0
    start_time = time.perf_counter()

    last_print_time = start_time

    try:
        print("\n正在连接 FastAPI WebSocket...")

        async with websockets.connect(
            WEBSOCKET_URL,
            max_size=10 * 1024 * 1024
        ) as websocket:

            print("WebSocket 连接成功！")
            print("正在发送摄像头图像...")
            print("按 Q 键退出。")

            while True:

                ret, frame = camera.read()

                if not ret:
                    print("摄像头读取失败！")
                    break

                # 镜像显示
                frame = cv2.flip(frame, 1)

                # JPEG 编码
                encode_success, encoded_frame = cv2.imencode(
                    ".jpg",
                    frame,
                    [
                        cv2.IMWRITE_JPEG_QUALITY,
                        JPEG_QUALITY
                    ]
                )

                if not encode_success:
                    print("图像编码失败！")
                    continue

                # 发送 JPEG 二进制数据
                await websocket.send(
                    encoded_frame.tobytes()
                )

                # 接收 JSON 分析结果
                json_response = await websocket.recv()

                if not isinstance(json_response, str):
                    print("错误：后端没有按约定返回 JSON！")
                    break

                result = json.loads(json_response)

                if not result.get("success"):
                    print(
                        "后端分析失败：",
                        result.get("message")
                    )
                    continue

                # 接收标注后的 JPEG 图片
                image_response = await websocket.recv()

                if not isinstance(image_response, bytes):
                    print("错误：后端没有返回图片二进制数据！")
                    break

                # 解码后端返回的图片
                image_array = cv2.imdecode(
                    __import__("numpy").frombuffer(
                        image_response,
                        dtype=__import__("numpy").uint8
                    ),
                    cv2.IMREAD_COLOR
                )

                if image_array is None:
                    print("返回图片解码失败！")
                    continue

                total_frames += 1

                # 显示后端返回的实时分析结果
                cv2.imshow(
                    "EmotionAI - WebSocket Realtime",
                    image_array
                )

                # 每隔约 3 秒输出一次统计
                current_time = time.perf_counter()

                if current_time - last_print_time >= 3:

                    statistics = result.get(
                        "statistics",
                        {}
                    )

                    print("\n---------- WebSocket 运行状态 ----------")

                    print(
                        f"已处理帧数：{total_frames}"
                    )

                    print(
                        f"当前人脸数量：{result.get('face_count', 0)}"
                    )

                    print(
                        f"累计预测次数："
                        f"{statistics.get('total_predictions', 0)}"
                    )

                    for face in result.get("faces", []):

                        emotion_result = face.get("emotion")

                        if emotion_result:
                            print(
                                f"人脸 {face.get('face_id')}："
                                f"{emotion_result.get('emotion_cn')} "
                                f"{emotion_result.get('confidence_percent')}%"
                            )

                    print("-----------------------------------------")

                    last_print_time = current_time

                # Q 键退出
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q") or key == ord("Q"):
                    break

                await asyncio.sleep(0)

    except ConnectionRefusedError:
        print("\n无法连接服务器！")
        print("请先启动 FastAPI：")
        print(
            "python -m uvicorn backend.main:app "
            "--host 127.0.0.1 --port 8000"
        )

    except KeyboardInterrupt:
        print("\n用户手动中断程序。")

    except Exception as error:
        print(f"\nWebSocket 测试发生错误：{error}")

    finally:

        elapsed_time = time.perf_counter() - start_time

        camera.release()
        cv2.destroyAllWindows()

        print("\n" + "=" * 55)
        print("WebSocket 测试结束")
        print("=" * 55)

        print(f"成功处理帧数：{total_frames}")
        print(f"运行时间：{elapsed_time:.2f} 秒")

        if elapsed_time > 0:
            print(
                f"平均处理 FPS："
                f"{total_frames / elapsed_time:.2f}"
            )


if __name__ == "__main__":
    asyncio.run(main())
