# backend/api/statistics.py

import csv
import io

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from backend.core.runtime import runtime


router = APIRouter(
    prefix="/api/statistics",
    tags=["情绪统计"]
)


@router.get("")
async def get_statistics():
    """获取实时情绪统计数据。"""

    return runtime.get_statistics()


@router.get("/export")
async def export_statistics():
    """导出当前情绪统计 CSV。"""

    statistics = runtime.get_statistics()

    output = io.StringIO()

    writer = csv.writer(output)

    writer.writerow([
        "情绪类别",
        "英文类别",
        "预测次数",
        "占比"
    ])

    for item in statistics["emotions"]:
        writer.writerow([
            item["emotion_cn"],
            item["emotion"],
            item["count"],
            f'{item["percentage"]}%'
        ])

    writer.writerow([])
    writer.writerow([
        "总处理帧数",
        statistics["total_frames"]
    ])

    writer.writerow([
        "总预测次数",
        statistics["total_predictions"]
    ])

    writer.writerow([
        "运行时间（秒）",
        statistics["elapsed_seconds"]
    ])

    csv_content = output.getvalue().encode("utf-8-sig")

    return StreamingResponse(
        io.BytesIO(csv_content),
        media_type="text/csv",
        headers={
            "Content-Disposition":
                'attachment; filename="emotion_statistics.csv"'
        }
    )