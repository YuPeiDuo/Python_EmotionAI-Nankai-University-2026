
from typing import Any


class BlendshapeAnalysisService:
    """
    MediaPipe Blendshapes 面部动作分析服务。

    输入：
        FaceAnalysisService 返回的 52 个 Blendshapes。

    输出：
        1. 全部 Blendshapes 分数
        2. 分数最高的面部动作
        3. 微笑、皱眉、张嘴、闭眼等动作指标
        4. 达到阈值的动作列表

    注意：
        Blendshapes 反映面部动作程度，不直接等同于真实情绪。
    """

    # 需要重点分析的面部动作
    ACTION_GROUPS = {
        "smile": [
            "mouthSmileLeft",
            "mouthSmileRight"
        ],
        "frown": [
            "mouthFrownLeft",
            "mouthFrownRight"
        ],
        "brow_down": [
            "browDownLeft",
            "browDownRight"
        ],
        "brow_inner_up": [
            "browInnerUp"
        ],
        "jaw_open": [
            "jawOpen"
        ],
        "eye_blink": [
            "eyeBlinkLeft",
            "eyeBlinkRight"
        ],
        "eye_wide": [
            "eyeWideLeft",
            "eyeWideRight"
        ],
        "mouth_pucker": [
            "mouthPucker"
        ],
        "mouth_press": [
            "mouthPressLeft",
            "mouthPressRight"
        ],
        "cheek_squint": [
            "cheekSquintLeft",
            "cheekSquintRight"
        ]
    }

    ACTION_NAMES = {
        "smile": "嘴角上扬",
        "frown": "嘴角下垂",
        "brow_down": "皱眉",
        "brow_inner_up": "眉毛内侧上扬",
        "jaw_open": "张嘴",
        "eye_blink": "闭眼",
        "eye_wide": "眼睛睁大",
        "mouth_pucker": "嘴唇嘟起",
        "mouth_press": "嘴唇紧闭",
        "cheek_squint": "脸颊收紧"
    }

    def __init__(self, action_threshold: float = 0.5):
        if not 0.0 <= action_threshold <= 1.0:
            raise ValueError("动作判断阈值必须在 0 到 1 之间")

        self.action_threshold = action_threshold

    @staticmethod
    def _calculate_group_score(
        scores: dict[str, float],
        names: list[str]
    ) -> float:
        """
        计算一组面部动作的平均分数。
        如果某个动作不存在，则按 0 分处理。
        """

        values = [
            scores.get(name, 0.0)
            for name in names
        ]

        if not values:
            return 0.0

        return sum(values) / len(values)

    def analyze(
        self,
        blendshapes: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """
        分析 MediaPipe 输出的 Blendshapes。
        """

        if not isinstance(blendshapes, list):
            raise ValueError("Blendshapes 输入必须是列表")

        if not blendshapes:
            raise ValueError("Blendshapes 数据为空")

        # 整理所有 Blendshapes 分数
        scores = {}

        for item in blendshapes:
            if not isinstance(item, dict):
                continue

            name = item.get("name")
            score = item.get("score")

            if name is None or score is None:
                continue

            score = float(score)

            if not 0.0 <= score <= 1.0:
                raise ValueError(
                    f"Blendshape {name} 的分数超出范围：{score}"
                )

            scores[str(name)] = score

        if not scores:
            raise ValueError("没有有效的 Blendshapes 数据")

        # 按分数从高到低排序
        sorted_scores = sorted(
            [
                {
                    "name": name,
                    "score": round(score, 4)
                }
                for name, score in scores.items()
            ],
            key=lambda item: item["score"],
            reverse=True
        )

        # 计算重点面部动作指标
        action_scores = {}

        for action, names in self.ACTION_GROUPS.items():
            action_scores[action] = round(
                self._calculate_group_score(scores, names),
                4
            )

        # 筛选达到阈值的面部动作
        detected_actions = []

        for action, score in action_scores.items():
            if score >= self.action_threshold:
                detected_actions.append({
                    "action": action,
                    "name": self.ACTION_NAMES[action],
                    "score": score
                })

        # 按动作分数排序
        detected_actions.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        return {
            "success": True,
            "blendshape_count": len(scores),
            "action_threshold": self.action_threshold,
            "top_blendshapes": sorted_scores[:10],
            "action_scores": action_scores,
            "detected_actions": detected_actions,
            "all_blendshapes": sorted_scores
        }
