# EmotionAI 后端使用与接口对接文档

> 本文档面向 EmotionAI 项目前端开发同学，介绍 Python
> 后端的启动方式、HTTP API、WebSocket
> 通信协议、返回数据结构及前端对接注意事项。

## 1. 项目简介

EmotionAI 是一个基于 MediaPipe 与 FER2013 CNN
情绪分类模型的人脸表情分析系统。后端负责接收图片或实时视频帧，完成人脸检测与分析，并向前端返回结构化结果。

目前后端主要提供以下能力：

-   人脸检测及边界框提取
-   人脸关键点数量信息
-   FER2013 七分类情绪识别
-   头部姿态分析（Pitch、Yaw、Roll）
-   Blendshapes 面部动作参数分析
-   实时摄像头帧分析及标注画面返回
-   实时情绪统计与 CSV 导出

情绪类别共七种：

  英文类别     中文名称
  ------------ ----------
  `angry`      愤怒
  `disgust`    厌恶
  `fear`       恐惧
  `happy`      开心
  `neutral`    中性
  `sad`        悲伤
  `surprise`   惊讶

当前正式使用的情绪模型为 EmotionAI V3，运行设备为 CPU。

## 2. 技术栈与运行环境

-   Python 3.10
-   FastAPI
-   Uvicorn
-   OpenCV
-   MediaPipe
-   NumPy
-   PyTorch
-   SciPy

项目开发环境使用 Conda，环境名称为 `python_homework`。

## 3. 项目目录说明

``` text
EmotionAI/
├── models/
│   ├── face_landmarker.task
│   └── emotion_model_v3.pth
├── backend/
│   ├── core/
│   │   └── runtime.py
│   ├── api/
│   │   ├── image.py
│   │   ├── realtime.py
│   │   └── statistics.py
│   ├── services/
│   │   ├── face_service.py
│   │   ├── pose_service.py
│   │   ├── blendshape_service.py
│   │   ├── emotion_service.py
│   │   ├── image_analysis_service.py
│   │   └── realtime_service.py
│   └── main.py
├── outputs/
├── test_websocket.py
└── README.md
```

说明：

-   `models/`：存放 MediaPipe 人脸关键点模型和 EmotionAI V3 情绪模型。
-   `backend/api/`：定义供前端调用的 HTTP 与 WebSocket 接口。
-   `backend/services/`：封装人脸、情绪、姿态、Blendshapes
    和综合分析逻辑。
-   `backend/core/runtime.py`：管理服务实例、模型资源及实时统计数据。
-   `outputs/`：保存图片分析产生的 JSON、标注图片和人脸裁剪图片。

请确保两个模型文件存在：

``` text
models/face_landmarker.task
models/emotion_model_v3.pth
```

## 4. 安装与启动

### 4.1 激活环境

在 Windows CMD 中执行：

``` cmd
conda activate python_homework
```

### 4.2 进入项目目录

``` cmd
cd /d D:\EmotionAI
```

注意：Windows CMD 从其他盘符切换到 D 盘时，建议使用 `cd /d`。

### 4.3 安装依赖

如果项目环境尚未安装依赖，可在已激活的 Conda 环境中安装后端所需库：

``` cmd
pip install fastapi uvicorn websockets python-multipart opencv-python numpy mediapipe torch torchvision scipy pandas
```

> 说明：WebSocket 实时分析需要 `websockets`（或安装 `uvicorn[standard]`）；情绪模型依赖 `torchvision`。

如果环境中已经安装了相应依赖，不需要重复安装。项目当前开发和测试使用
Python 3.10、CPU 版 PyTorch。

### 4.4 启动后端

在项目根目录 `D:\EmotionAI` 下执行：

``` cmd
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

启动成功后，终端会显示 Uvicorn 正在监听：

``` text
http://127.0.0.1:8000
```

请保持该终端运行。关闭后端时，在该终端按 `Ctrl + C`。

### 4.5 常用地址

  用途               地址
  ------------------ ------------------------------------
  后端首页           http://127.0.0.1:8000/
  Swagger 接口文档   http://127.0.0.1:8000/docs
  OpenAPI Schema     http://127.0.0.1:8000/openapi.json
  健康检查           http://127.0.0.1:8000/api/health

## 5. API 接口总览

  接口                       方法/类型   功能
  -------------------------- ----------- ----------------------
  `/`                        GET         后端首页
  `/api/health`              GET         检查服务初始化状态
  `/api/analyze/image`       POST        上传单张图片并分析
  `/ws/realtime`             WebSocket   实时摄像头帧分析
  `/api/statistics`          GET         获取实时情绪统计
  `/api/statistics/export`   GET         导出当前统计数据 CSV

HTTP API 基础地址：

``` text
http://127.0.0.1:8000
```

WebSocket 地址：

``` text
ws://127.0.0.1:8000/ws/realtime
```

## 6. HTTP 接口说明

### 6.1 后端首页

**请求**

``` http
GET /
```

**成功返回示例**

``` json
{
  "success": true,
  "name": "EmotionAI",
  "version": "1.0.0",
  "message": "EmotionAI 后端运行正常"
}
```

### 6.2 健康检查

**请求**

``` http
GET /api/health
```

**返回示例**

``` json
{
  "success": true,
  "service": "EmotionAI",
  "status": "running",
  "modules": {
    "image_analysis": "ready",
    "realtime_analysis": "ready"
  }
}
```

字段说明：

  字段                          含义
  ----------------------------- --------------------------
  `success`                     至少一个分析服务已初始化
  `service`                     服务名称
  `status`                      后端整体状态
  `modules.image_analysis`      图片分析服务状态
  `modules.realtime_analysis`   实时分析服务状态

模块状态可能为 `ready` 或
`unavailable`。前端可以在进入功能页面前调用该接口，判断对应功能是否可用。

### 6.3 图片分析

**请求**

``` http
POST /api/analyze/image
Content-Type: multipart/form-data
```

请求参数：

  参数名   类型   必填   说明
  -------- ------ ------ ------------------
  `file`   File   是     待分析的图片文件

图片大小限制为 10 MB。请求体使用 `multipart/form-data`，字段名称必须为
`file`。

**成功返回结构**

``` json
{
  "success": true,
  "image_width": 1280,
  "image_height": 720,
  "face_count": 1,
  "model": "EmotionAI-CNN-V3",
  "faces": [
    {
      "face_id": 0,
      "bounding_box": {
        "x_min": 300,
        "y_min": 100,
        "x_max": 600,
        "y_max": 450,
        "width": 300,
        "height": 350
      },
      "crop_info": {
        "x_min": 240,
        "y_min": 30,
        "x_max": 660,
        "y_max": 520,
        "width": 420,
        "height": 490
      },
      "crop_image_size": {
        "width": 420,
        "height": 490
      },
      "landmark_count": 478,
      "emotion": {
        "success": true,
        "model": "EmotionAI-CNN-V3",
        "emotion": "happy",
        "emotion_cn": "开心",
        "confidence": 0.9,
        "confidence_percent": 90.0,
        "probabilities": {},
        "top3": []
      },
      "head_pose": {
        "success": true,
        "pitch": 1.2,
        "yaw": -2.3,
        "roll": 0.5
      },
      "blendshape_analysis": {
        "success": true,
        "blendshape_count": 52,
        "top10": [],
        "group_scores": {},
        "detected_actions": [],
        "all_blendshapes": []
      }
    }
  ],
  "output_files": {
    "annotated_image": "D:/EmotionAI/outputs/annotated_result.jpg",
    "face_images": [
      "D:/EmotionAI/outputs/face_1.jpg"
    ],
    "json": "D:/EmotionAI/outputs/full_analysis.json"
  }
}
```

> 上述数值仅用于说明字段结构，不代表固定识别结果。`probabilities`、`top3`、`top10`、`group_scores`、`detected_actions`
> 和 `all_blendshapes`
> 的具体内容由模型和实际输入决定。请以实际响应为准。

图片分析返回字段：

  字段             类型      说明
  ---------------- --------- --------------------------------------------
  `success`        Boolean   分析是否成功
  `image_width`    Number    原图宽度
  `image_height`   Number    原图高度
  `face_count`     Number    检测到的人脸数量
  `model`          String    使用的情绪模型
  `faces`          Array     人脸分析结果列表
  `output_files`   Object    后端保存的文件路径（分析成功且保存输出时）

`faces[]` 中的字段：

  字段                    说明
  ----------------------- --------------------------
  `face_id`               人脸编号，从 0 开始
  `bounding_box`          人脸边界框坐标及宽高
  `crop_info`             扩展后的人脸裁剪区域
  `crop_image_size`       裁剪图片宽高
  `landmark_count`        人脸关键点数量
  `emotion`               七分类情绪预测结果
  `head_pose`             头部姿态分析结果
  `blendshape_analysis`   Blendshapes 动作分析结果

`bounding_box` 坐标以原始图片左上角为坐标原点，单位为像素。

**注意：** `output_files`
中是后端服务器本地文件路径，不是可直接在浏览器访问的
URL。目前后端没有提供标注图片或裁剪图片的静态文件访问/下载接口。若前端需要展示标注图片，需要另行增加图片访问接口，或调整图片分析接口使其返回图片数据/可访问
URL。

**常见错误状态码**

  状态码   含义
  -------- --------------------------------------
  400      上传内容为空、图片格式无效或无法解码
  413      图片超过 10 MB
  503      图片分析服务尚未初始化
  500      图片分析过程中发生异常

### 6.4 获取实时统计

**请求**

``` http
GET /api/statistics
```

**返回示例**

``` json
{
  "success": true,
  "total_frames": 500,
  "total_faces": 420,
  "total_predictions": 420,
  "elapsed_seconds": 35.6,
  "emotions": [
    {
      "emotion": "neutral",
      "emotion_cn": "中性",
      "count": 180,
      "percentage": 42.86
    },
    {
      "emotion": "sad",
      "emotion_cn": "悲伤",
      "count": 120,
      "percentage": 28.57
    }
  ]
}
```

字段说明：

  字段                  说明
  --------------------- ----------------------------------------
  `success`             请求是否成功
  `total_frames`        后端累计处理的实时帧数
  `total_faces`         当前实现中，累计成功情绪预测的人脸次数
  `total_predictions`   累计情绪预测次数
  `elapsed_seconds`     当前统计周期运行时间，单位秒
  `emotions`            按预测次数从高到低排列的情绪统计

`emotions[]` 字段：

  字段           说明
  -------------- ------------------------------
  `emotion`      英文情绪类别
  `emotion_cn`   中文情绪类别
  `count`        该类别累计预测次数
  `percentage`   该类别占全部预测次数的百分比

注意：

-   统计数据在后端进程运行期间累计。
-   当前统计来源是 WebSocket 实时分析，不包含单张图片分析。
-   实时服务每隔若干帧执行一次情绪预测，并在其他帧复用缓存结果；统计只在成功预测结果存在时累计。
-   同一张人脸在不同帧中会重复计数，因此统计次数不等于独立人员数量。
-   当前代码中的 `total_faces` 与 `total_predictions`
    实际上都会随成功情绪预测次数增加，不能将 `total_faces`
    理解为独立人脸总数。

### 6.5 导出 CSV

**请求**

``` http
GET /api/statistics/export
```

该接口返回 CSV 文件，响应头包含附件文件名：

``` text
emotion_statistics.csv
```

CSV 使用 UTF-8 with BOM 编码（`utf-8-sig`），适合使用 Excel 打开。

CSV
内容包括情绪类别、英文类别、预测次数、占比，以及总处理帧数、总预测次数和运行时间。

前端可通过浏览器访问该地址触发下载，或使用 HTTP 客户端获取 Blob
后保存文件。

## 7. WebSocket 实时分析接口

### 7.1 连接地址

``` text
ws://127.0.0.1:8000/ws/realtime
```

部署到其他主机时，将 `127.0.0.1` 替换为后端服务器地址。若网站通过 HTTPS
部署，通常需要使用 `wss://`，并确保服务器配置了 TLS。

### 7.2 通信方式

当前 WebSocket 使用二进制 JPEG
帧作为客户端输入。服务端对每一张成功解码并处理的图像，按顺序发送：

1.  一条 JSON 文本消息：分析数据和统计信息。
2.  一条二进制消息：标注后的 JPEG 图片。

通信流程：

``` text
Vue 前端                              Python 后端
   |                                      |
   |----------- 建立 WebSocket ---------->|
   |                                      |
   |----------- JPEG 二进制帧 ----------->|
   |                                      |
   |<---------- JSON 分析结果 ------------|
   |                                      |
   |<---------- JPEG 标注图片 ------------|
   |                                      |
   |----------- 下一帧 JPEG -------------->|
   |                                      |
```

### 7.3 客户端发送数据

客户端每次发送一帧 JPEG 编码后的图像二进制数据：

``` javascript
const canvas = document.createElement("canvas");
const context = canvas.getContext("2d");

canvas.width = video.videoWidth;
canvas.height = video.videoHeight;

context.drawImage(video, 0, 0, canvas.width, canvas.height);

const blob = await new Promise((resolve) => {
  canvas.toBlob(resolve, "image/jpeg", 0.8);
});

if (blob && websocket.readyState === WebSocket.OPEN) {
  websocket.send(blob);
}
```

其中 `video` 是已经成功获取摄像头画面的 HTMLVideoElement，`websocket`
是已建立连接的 WebSocket 对象。

### 7.4 服务端 JSON 返回结构

``` json
{
  "success": true,
  "face_count": 1,
  "faces": [
    {
      "face_id": 1,
      "bounding_box": {
        "x_min": 300,
        "y_min": 100,
        "x_max": 600,
        "y_max": 450,
        "width": 300,
        "height": 350
      },
      "emotion": {
        "success": true,
        "model": "EmotionAI-CNN-V3",
        "emotion": "neutral",
        "emotion_cn": "中性",
        "confidence": 0.8,
        "confidence_percent": 80.0,
        "probabilities": {},
        "top3": []
      },
      "head_pose": {
        "pitch": 1.2,
        "yaw": -2.3,
        "roll": 0.5
      },
      "blendshapes": {
        "success": true,
        "blendshape_count": 52,
        "top10": [],
        "group_scores": {},
        "detected_actions": [],
        "all_blendshapes": []
      },
      "landmark_count": 478
    }
  ],
  "statistics": {
    "success": true,
    "total_frames": 500,
    "total_faces": 420,
    "total_predictions": 420,
    "elapsed_seconds": 35.6,
    "emotions": []
  }
}
```

> 示例中的具体数值和数组内容仅用于说明结构。实时分析的 `emotion`
> 可能暂时为
> `null`，例如刚检测到人脸、尚未获得第一次情绪预测结果时。`head_pose` 或
> `blendshapes` 在对应分析数据不可用时也可能为 `null`。

实时 `faces[]` 字段：

  字段               说明
  ------------------ ---------------------------------
  `face_id`          人脸编号，从 1 开始
  `bounding_box`     人脸边界框
  `emotion`          情绪识别结果，可能为 `null`
  `head_pose`        头部姿态结果，可能为 `null`
  `blendshapes`      面部动作分析结果，可能为 `null`
  `landmark_count`   当前人脸关键点数量

注意：图片分析和实时分析的人脸编号起始值不同；图片分析使用
`blendshape_analysis`，实时分析使用
`blendshapes`。前端应分别按照对应接口处理字段。

### 7.5 浏览器接收消息示例

浏览器 WebSocket 的 `message`
事件会按照消息到达顺序触发。由于服务端正常情况下先发
JSON、再发图片，前端可以根据 `event.data` 的类型区分：

``` javascript
websocket.binaryType = "blob";

websocket.onmessage = (event) => {
  if (typeof event.data === "string") {
    // JSON 文本消息：分析结果
    const result = JSON.parse(event.data);

    console.log("人脸数量：", result.face_count);
    console.log("人脸分析结果：", result.faces);
    console.log("统计数据：", result.statistics);
  } else {
    // Blob 二进制消息：标注后的 JPEG 图片
    const imageUrl = URL.createObjectURL(event.data);

    // 将 imageUrl 设置给 img 元素的 src。
    // 替换旧图片前，记得释放旧 URL，避免内存持续增长。
    annotatedImageElement.src = imageUrl;
  }
};
```

实际项目中建议维护上一张图片的 Object URL，并在替换图片时调用
`URL.revokeObjectURL(oldUrl)`。

**重要通信注意事项：**

-   正常处理一帧时，服务端发送 JSON 后发送 JPEG 二进制图片。
-   如果客户端发送空数据或无法解码的图像，服务端只返回错误
    JSON，不返回图片。
-   如果服务端发生异常，也可能只返回错误 JSON 并关闭连接。
-   因此不能无条件假定每一条 JSON 后面一定有一张图片。前端应检查
    `success`，并设计异常消息处理。
-   当前服务端共享一个实时分析实例，并通过锁串行处理多个客户端的帧；多个客户端同时连接时，处理请求会排队。
-   建议前端限制帧发送频率，避免在前一帧尚未处理完成时无限制发送新帧。

### 7.6 连接与断开事件

``` javascript
websocket.onopen = () => {
  console.log("EmotionAI 实时分析连接成功");
};

websocket.onerror = (error) => {
  console.error("WebSocket 连接错误", error);
};

websocket.onclose = (event) => {
  console.log("WebSocket 已断开", event.code, event.reason);
};
```

前端离开实时分析页面时，应停止摄像头帧采集，关闭
WebSocket，并释放摄像头媒体轨道：

``` javascript
websocket.close();

stream.getTracks().forEach((track) => {
  track.stop();
});
```

## 8. Vue 前端对接示例

### 8.1 使用 Axios 上传图片

安装 Axios：

``` bash
npm install axios
```

示例：

``` javascript
import axios from "axios";

const API_BASE_URL = "http://127.0.0.1:8000";

export async function analyzeImage(file) {
  const formData = new FormData();
  formData.append("file", file);

  const response = await axios.post(
    `${API_BASE_URL}/api/analyze/image`,
    formData
  );

  return response.data;
}
```

调用：

``` javascript
const result = await analyzeImage(selectedFile);

if (result.success) {
  console.log("检测到人脸：", result.face_count);
  console.log("分析结果：", result.faces);
}
```

浏览器会自动为 `FormData` 设置正确的 `multipart/form-data` 请求头及
boundary，通常不需要手动设置 `Content-Type`。

### 8.2 获取统计数据

``` javascript
import axios from "axios";

const API_BASE_URL = "http://127.0.0.1:8000";

export async function getStatistics() {
  const response = await axios.get(
    `${API_BASE_URL}/api/statistics`
  );

  return response.data;
}
```

### 8.3 导出统计 CSV

``` javascript
const url = "http://127.0.0.1:8000/api/statistics/export";

const link = document.createElement("a");
link.href = url;
link.download = "emotion_statistics.csv";
link.click();
```

### 8.4 WebSocket 连接

``` javascript
const websocket = new WebSocket(
  "ws://127.0.0.1:8000/ws/realtime"
);

websocket.binaryType = "blob";
```

连接成功后，前端可以从摄像头获取视频帧，将帧编码为 JPEG Blob，再调用
`websocket.send(blob)` 发送。接收消息时，按照上一节的消息类型区分 JSON
与图片。

## 9. 跨域配置

当前 FastAPI 已允许以下前端开发地址跨域访问：

``` text
http://localhost:5173
http://127.0.0.1:5173
```

如果 Vue 开发服务器使用其他端口或地址，需要在 `backend/main.py` 的
`CORSMiddleware` 配置中添加对应 origin。

注意：CORS 是浏览器 HTTP 跨域访问控制机制；WebSocket
的连接还需要服务器和部署环境允许相应的 WebSocket 握手与转发。

## 10. 错误处理建议

前端建议统一处理以下情况：

  情况                                 建议处理
  ------------------------------------ --------------------------------------
  后端无法连接                         提示检查 Python 后端是否启动
  健康检查模块为 `unavailable`         提示对应分析模块未初始化
  图片接口返回 400                     提示检查图片是否有效
  图片接口返回 413                     提示图片大小不能超过 10 MB
  图片接口返回 503                     提示图片分析服务暂不可用
  WebSocket 连接关闭                   停止发送帧，并提示用户或尝试重新连接
  实时结果中 `emotion` 为 `null`       显示"分析中"或暂不展示情绪
  实时结果中 `head_pose` 为 `null`     暂不展示头部姿态
  实时结果中 `blendshapes` 为 `null`   暂不展示面部动作数据

## 11. 当前实现说明与注意事项

1.  当前情绪模型为 EmotionAI
    V3，七分类输出为愤怒、厌恶、恐惧、开心、中性、悲伤、惊讶。
2.  实时分析使用 MediaPipe VIDEO
    模式，情绪识别结果按帧间隔更新，其他帧可能复用缓存结果。
3.  当前后端使用 CPU 运行情绪模型。
4.  图片分析保存的结果文件位于后端项目的 `outputs/` 目录。
5.  `output_files` 返回的是服务器本地路径，当前没有对应的静态图片访问
    API。
6.  当前提供统计查询和 CSV 导出接口，尚未提供统计重置 HTTP 接口。
7.  当前没有提供视频文件上传分析接口。
8.  当前统计数据保存在后端进程内存中，后端进程重启后会重新开始累计。
9.  当前没有提供用户身份认证机制，不建议直接将开发环境服务暴露到公网。

## 12. 已完成的后端测试

当前已完成并实际运行验证的内容：

-   EmotionAI V3 模型加载成功，CPU 推理正常。
-   MediaPipe 人脸检测及实时 VIDEO 模式初始化成功。
-   单张图片分析接口请求成功，返回完整分析结果。
-   WebSocket 摄像头实时连接成功。
-   WebSocket 能够持续接收摄像头 JPEG 帧并返回分析 JSON 与标注图片。
-   实时分析能够检测人脸并返回情绪、头部姿态及 Blendshapes 相关结果。
-   健康检查接口返回 HTTP 200。
-   Swagger 文档和 OpenAPI Schema 可以正常访问。

## 13. 开发联调顺序建议

建议前后端按照以下顺序联调：

1.  启动 Python 后端，访问 `/api/health` 确认模块状态。
2.  前端调用 `/api/analyze/image`，完成图片上传和分析结果展示。
3.  前端连接 `/ws/realtime`，完成摄像头授权、JPEG 帧发送和 JSON 接收。
4.  根据 WebSocket 返回的二进制 JPEG 显示后端标注画面。
5.  调用 `/api/statistics` 展示实时统计。
6.  调用 `/api/statistics/export` 实现 CSV 下载。

如需查看接口的实时定义，也可以在后端启动后访问：

``` text
http://127.0.0.1:8000/docs
```

------------------------------------------------------------------------

**文档说明：** 本 README 根据当前 EmotionAI
后端代码整理。接口字段和行为以实际运行版本为准；如后端接口发生变化，应同步更新本文档。

## 14. Vue 前端（ui 目录）

前端位于项目根目录的 `ui/`，使用 Vue 3 + Vite + Vue Router + Axios 实现，已对接本文档中的全部后端能力。

页面与功能：

  页面        路径           功能
  ----------- -------------- ----------------------------------------------------------------
  系统概览    `/`            展示后端健康检查状态与功能入口
  图片分析    `/image`       上传图片，展示情绪概率、头部姿态、Blendshapes 与 Canvas 人脸框标注
  实时分析    `/realtime`    调用摄像头，通过 WebSocket 发送 JPEG 帧并展示后端标注画面与实时统计
  统计分析    `/statistics`  展示实时情绪统计、占比图表，并支持导出 CSV

启动方式（另开一个终端，先确保后端已启动）：

``` cmd
cd /d D:\试验田\EmotionAI\EmotionAI\ui
npm install
npm run dev
```

访问地址：`http://127.0.0.1:5173`。前端默认请求 `http://127.0.0.1:8000`，
与后端 CORS 白名单中的 `http://127.0.0.1:5173` 保持一致。

生产构建：

``` cmd
npm run build
```
