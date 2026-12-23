
import numpy as np
from scipy.spatial.transform import Rotation


class HeadPoseService:
    """
    头部姿态估计服务。

    输入：MediaPipe Face Landmarker 输出的 4x4
          facial transformation matrix

    输出：Pitch、Yaw、Roll 三个旋转角度。
    """

    @staticmethod
    def analyze(transformation_matrix):
        if transformation_matrix is None:
            raise ValueError("面部变换矩阵不存在")

        matrix = np.asarray(
            transformation_matrix,
            dtype=np.float64
        )

        if matrix.shape != (4, 4):
            raise ValueError(
                f"变换矩阵必须是 4x4，当前形状为 {matrix.shape}"
            )

        if not np.all(np.isfinite(matrix)):
            raise ValueError("变换矩阵包含无效数值")

        # 提取左上角的 3x3 旋转与缩放矩阵
        rotation_matrix = matrix[:3, :3]

        # 使用 SVD 去除可能存在的缩放和数值误差
        u, _, vt = np.linalg.svd(rotation_matrix)

        rotation_matrix = u @ vt

        # 确保得到的是合法旋转矩阵
        if np.linalg.det(rotation_matrix) < 0:
            u[:, -1] *= -1
            rotation_matrix = u @ vt

        # 转换为 XYZ 欧拉角，单位为度
        angles = Rotation.from_matrix(
            rotation_matrix
        ).as_euler("xyz", degrees=True)

        pitch = float(angles[0])
        yaw = float(angles[1])
        roll = float(angles[2])

        return {
            "pitch": round(pitch, 2),
            "yaw": round(yaw, 2),
            "roll": round(roll, 2)
        }
