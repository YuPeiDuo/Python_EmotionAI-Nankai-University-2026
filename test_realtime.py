# test_realtime.py

import os
import cv2
import csv
import time
from collections import Counter
from datetime import datetime

from backend.services.realtime_service import (
    RealtimeAnalysisService
)


# ================= 配置区域 =================

CAMERA_ID = 0

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# 每隔几帧执行一次情绪识别
EMOTION_INTERVAL = 3

OUTPUT_DIR = r"D:\EmotionAI\outputs"

# ============================================


def save_statistics(emotion_counter, total_frames, elapsed_time):
    """保存本次实时识别统计结果。"""

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    csv_path = os.path.join(
        OUTPUT_DIR,
        f"realtime_statistics_{timestamp}.csv"
    )

    total_faces = sum(emotion_counter.values())

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.writer(file)

        writer.writerow(["情绪类别", "出现次数", "占比"])

        for emotion, count in emotion_counter.most_common():
            ratio = (
                count / total_faces * 100
                if total_faces > 0
                else 0
            )

            writer.writerow([
                emotion,
                count,
                f"{ratio:.2f}%"
            ])

        writer.writerow([])
        writer.writerow(["总处理帧数", total_frames])
        writer.writerow(["运行时间（秒）", f"{elapsed_time:.2f}"])

    print(f"\n统计结果已保存：{csv_path}")


def main():

    print("=" * 55)
    print("EmotionAI 实时摄像头表情识别系统")
    print("=" * 55)

    print(f"摄像头编号：{CAMERA_ID}")
    print(f"分辨率：{CAMERA_WIDTH} × {CAMERA_HEIGHT}")
    print(f"情绪识别间隔：每 {EMOTION_INTERVAL} 帧一次")

    # 打开摄像头
    camera = cv2.VideoCapture(CAMERA_ID)

    if not camera.isOpened():
        print("\n错误：无法打开摄像头！")
        print("请检查摄像头是否连接，或尝试修改 CAMERA_ID。")
        return

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        CAMERA_WIDTH
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        CAMERA_HEIGHT
    )

    # 初始化分析服务
    service = None

    emotion_counter = Counter()

    total_frames = 0

    start_time = time.perf_counter()

    print("\n正在初始化实时分析服务...")

    try:
        service = RealtimeAnalysisService(
            num_faces=5,
            emotion_interval=EMOTION_INTERVAL
        )

        print("\n摄像头启动成功！")
        print("请面对摄像头进行表情测试。")
        print("按 Q 键退出程序。")
        print("-" * 55)

        while True:

            ret, frame = camera.read()

            if not ret:
                print("摄像头读取失败！")
                break

            # 镜像显示，使用起来更自然
            frame = cv2.flip(frame, 1)

            # 执行实时分析
            result = service.process_frame(frame)

            annotated_frame = result["annotated_frame"]

            total_frames += 1

            # 统计每次有效的情绪预测
            for face in result["faces"]:

                emotion_result = face.get("emotion")

                if emotion_result and emotion_result.get("success"):

                    emotion = emotion_result.get("emotion")

                    if emotion:
                        emotion_counter[emotion] += 1

            # 显示统计信息
            elapsed_time = time.perf_counter() - start_time

            fps = total_frames / max(elapsed_time, 0.001)

            cv2.putText(
                annotated_frame,
                f"Total Frames: {total_frames}",
                (15, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 0),
                2
            )

            cv2.putText(
                annotated_frame,
                f"Time: {elapsed_time:.1f}s",
                (15, 115),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 0),
                2
            )

            # 显示画面
            cv2.imshow(
                "EmotionAI - Real-time Emotion Recognition",
                annotated_frame
            )

            # Q 键退出
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == ord("Q"):
                break

    except KeyboardInterrupt:
        print("\n用户手动中断程序。")

    except Exception as error:
        print(f"\n程序运行发生错误：{error}")
        raise

    finally:

        elapsed_time = time.perf_counter() - start_time

        camera.release()
        cv2.destroyAllWindows()

        if service is not None:
            service.close()

        print("\n" + "=" * 55)
        print("EmotionAI 实时识别结束")
        print("=" * 55)

        print(f"总处理帧数：{total_frames}")
        print(f"运行时间：{elapsed_time:.2f} 秒")

        if elapsed_time > 0:
            print(
                f"平均 FPS：{total_frames / elapsed_time:.2f}"
            )

        print("\n情绪统计：")

        if emotion_counter:
            for emotion, count in emotion_counter.most_common():
                print(f"{emotion}: {count} 次")

            save_statistics(
                emotion_counter,
                total_frames,
                elapsed_time
            )

        else:
            print("本次运行没有获得有效的情绪识别结果。")


if __name__ == "__main__":
    main()