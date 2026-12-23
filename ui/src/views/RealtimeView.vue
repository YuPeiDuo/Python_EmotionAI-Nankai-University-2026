<template>
  <div>
    <div class="page-header">
      <div>
        <div class="page-title">实时分析</div>
        <div class="page-desc">
          授权摄像头后，前端会持续向后端 WebSocket 发送 JPEG 帧，并展示后端返回的标注画面、
          当前人脸情绪、头部姿态、面部动作与实时统计。
        </div>
      </div>
    </div>

    <div v-if="error" class="alert alert-danger">{{ error }}</div>
    <div v-if="warning" class="alert alert-warning">{{ warning }}</div>

    <div class="realtime-grid">
      <div class="card card-pad">
        <div class="section-title-row">
          <div>
            <div class="card-title">摄像头画面</div>
            <div class="card-subtitle">画面中的人脸框与标签由后端标注后返回</div>
          </div>
          <span class="badge" :class="statusBadgeClass">{{ statusText }}</span>
        </div>

        <div class="camera-stage">
          <video ref="videoRef" muted playsinline autoplay :class="{ 'video-visible': running }"></video>
          <img v-if="annotatedSrc" class="annotated" :src="annotatedSrc" alt="后端标注画面" />
          <div v-if="!running && !annotatedSrc" class="camera-placeholder">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
              <path d="M23 7l-7 5 7 5V7z" />
              <rect x="1" y="5" width="15" height="14" rx="2" />
            </svg>
            <div>摄像头未开启</div>
            <div>点击下方“开始实时分析”并允许浏览器访问摄像头</div>
          </div>
        </div>

        <div class="camera-toolbar">
          <button v-if="!running" class="btn btn-primary" @click="connecting ? stop() : start()">
            <span v-if="connecting" class="spinner"></span>
            {{ connecting ? '取消连接' : '开始实时分析' }}
          </button>
          <button v-else class="btn btn-danger" @click="stop()">停止实时分析</button>

          <span class="ws-status">
            <span class="dot" :class="wsStatus === 'connected' ? 'online' : wsStatus === 'connecting' ? '' : 'offline'"></span>
            WebSocket：{{ wsStatusLabel }}
          </span>
        </div>

        <div v-if="running" class="detail-list">
          <div><span>当前人脸数</span>{{ faces.length }}</div>
          <div><span>已接收标注帧</span>{{ receivedFrames }}</div>
          <div><span>发送间隔</span>约 100 ms / 帧</div>
          <div><span>情绪更新策略</span>后端按帧间隔缓存更新</div>
        </div>
      </div>

      <div class="stack">
        <div class="card card-pad">
          <div class="section-title-row" style="margin-bottom: 12px">
            <div>
              <div class="card-title">实时人脸结果</div>
              <div class="card-subtitle">来自 WebSocket JSON 消息</div>
            </div>
            <span class="badge badge-muted">{{ faces.length }} 张人脸</span>
          </div>

          <div v-if="!running && !latestResult" class="empty-state" style="padding: 22px 12px">
            开启实时分析后，这里将显示每张人脸的情绪、姿态与动作信息。
          </div>

          <div v-else-if="!faces.length" class="empty-state" style="padding: 22px 12px">
            当前画面中未检测到人脸。
          </div>

          <div v-for="face in faces" :key="face.face_id" class="realtime-face">
            <div class="realtime-face-head">
              <span class="face-id">FACE {{ face.face_id }}</span>
              <span class="badge badge-muted">{{ face.landmark_count }} 个关键点</span>
            </div>

            <div v-if="face.emotion" class="mini-emotion">
              <span
                class="dot"
                :style="{ background: emotionMeta(face.emotion.emotion).color, width: '10px', height: '10px' }"
              ></span>
              <span class="name">{{ face.emotion.emotion_cn }}</span>
              <span class="badge badge-muted">{{ face.emotion.emotion }}</span>
              <span class="conf">{{ face.emotion.confidence_percent?.toFixed(1) }}%</span>
            </div>
            <div v-else class="mini-emotion">
              <span class="badge badge-warning">分析中</span>
              <span style="font-size: 12px; color: var(--text-muted)">尚未获得情绪预测结果</span>
            </div>

            <div v-if="face.head_pose" class="mini-pose">
              <span>Pitch <b>{{ face.head_pose.pitch?.toFixed?.(1) ?? face.head_pose.pitch }}°</b></span>
              <span>Yaw <b>{{ face.head_pose.yaw?.toFixed?.(1) ?? face.head_pose.yaw }}°</b></span>
              <span>Roll <b>{{ face.head_pose.roll?.toFixed?.(1) ?? face.head_pose.roll }}°</b></span>
            </div>

            <div v-if="face.blendshapes?.success" style="margin-top: 10px">
              <div v-if="face.blendshapes.detected_actions?.length" class="chip-list">
                <span
                  v-for="action in face.blendshapes.detected_actions.slice(0, 4)"
                  :key="action.action"
                  class="chip"
                >
                  {{ action.name || ACTION_NAMES[action.action] || action.action }}
                  {{ (action.score * 100).toFixed(0) }}%
                </span>
              </div>
              <div v-else style="font-size: 12px; color: var(--text-muted)">未检测到明显面部动作</div>
            </div>

            <div v-if="face.bounding_box" class="mini-pose" style="color: var(--text-muted)">
              <span>人脸框 {{ face.bounding_box.width }} × {{ face.bounding_box.height }} px</span>
            </div>
          </div>
        </div>

        <div class="card card-pad">
          <div class="section-title-row" style="margin-bottom: 12px">
            <div>
              <div class="card-title">实时情绪统计</div>
              <div class="card-subtitle">后端进程内累计 · 仅统计实时分析</div>
            </div>
            <div class="file-actions">
              <button class="btn btn-ghost btn-sm" :disabled="exporting" @click="downloadCsv">
                {{ exporting ? '导出中...' : '导出 CSV' }}
              </button>
              <router-link class="btn btn-ghost btn-sm" to="/statistics">查看统计</router-link>
            </div>
          </div>

          <div class="stats-mini-grid">
            <div class="stats-mini-item">
              <div class="num">{{ stats?.total_frames ?? 0 }}</div>
              <div class="lab">处理帧数</div>
            </div>
            <div class="stats-mini-item">
              <div class="num">{{ stats?.total_predictions ?? 0 }}</div>
              <div class="lab">预测次数</div>
            </div>
            <div class="stats-mini-item">
              <div class="num">{{ formatDuration(stats?.elapsed_seconds) }}</div>
              <div class="lab">运行时间</div>
            </div>
          </div>

          <div v-if="stats?.emotions?.length">
            <div v-for="item in stats.emotions" :key="item.emotion" class="bar-row">
              <span class="bar-label">
                <span class="legend-swatch" :style="{ background: emotionMeta(item.emotion).color }"></span>
                {{ item.emotion_cn }}
              </span>
              <span class="bar-track">
                <span
                  class="bar-fill"
                  :style="{ width: Math.max(item.percentage, 2) + '%', background: emotionMeta(item.emotion).color }"
                ></span>
              </span>
              <span class="bar-value">{{ item.percentage }}%</span>
            </div>
          </div>
          <div v-else class="empty-state" style="padding: 14px 8px">
            暂无统计数据。开始实时分析后，后端会累计每次成功的情绪预测。
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { computed, nextTick, onBeforeUnmount, onMounted, ref } from 'vue'
import {
  WS_URL,
  exportStatistics,
  extractErrorMessage,
  emotionMeta,
  getStatistics,
  ACTION_NAMES
} from '../api'
import { checkHealth } from '../health'

const videoRef = ref(null)
const running = ref(false)
const connecting = ref(false)
const wsStatus = ref('idle')
const error = ref('')
const warning = ref('')
const latestResult = ref(null)
const stats = ref(null)
const annotatedSrc = ref('')
const receivedFrames = ref(0)
const exporting = ref(false)

const faces = computed(() => latestResult.value?.faces || [])

const statusText = computed(() => {
  if (running.value && wsStatus.value === 'connected') return '分析中'
  if (connecting.value) return '连接中'
  if (running.value) return '准备中'
  return '未开始'
})

const statusBadgeClass = computed(() => {
  if (running.value && wsStatus.value === 'connected') return 'badge-success'
  if (connecting.value || running.value) return 'badge-warning'
  return 'badge-muted'
})

const wsStatusLabel = computed(() => {
  if (wsStatus.value === 'connected') return '已连接'
  if (wsStatus.value === 'connecting') return '连接中'
  if (wsStatus.value === 'disconnected') return '已断开'
  return '未连接'
})

let stream = null
let socket = null
let sendTimer = null
let awaitingReply = false
let replyTimer = null
let pollingTimer = null
let captureCanvas = null
let startSeq = 0

function formatDuration(seconds) {
  const total = Math.max(0, Math.round(Number(seconds || 0)))
  if (total < 60) return `${total}s`
  const minutes = Math.floor(total / 60)
  const rest = total % 60
  if (minutes < 60) return `${minutes}m${rest}s`
  return `${Math.floor(minutes / 60)}h${minutes % 60}m`
}

function setAnnotatedUrl(blob) {
  const url = URL.createObjectURL(blob)
  const old = annotatedSrc.value
  annotatedSrc.value = url
  if (old) URL.revokeObjectURL(old)
}

function clearReplyTimer() {
  if (replyTimer) {
    clearTimeout(replyTimer)
    replyTimer = null
  }
}

function sendFrame() {
  if (!running.value || awaitingReply) return
  if (!socket || socket.readyState !== WebSocket.OPEN) return

  const video = videoRef.value
  if (!video || video.readyState < 2 || !video.videoWidth) return

  if (!captureCanvas) captureCanvas = document.createElement('canvas')
  const maxWidth = 640
  const scale = Math.min(1, maxWidth / video.videoWidth)
  const width = Math.round(video.videoWidth * scale)
  const height = Math.round(video.videoHeight * scale)

  captureCanvas.width = width
  captureCanvas.height = height
  const context = captureCanvas.getContext('2d')
  context.drawImage(video, 0, 0, width, height)

  captureCanvas.toBlob(
    (blob) => {
      if (!blob || !running.value) return
      if (!socket || socket.readyState !== WebSocket.OPEN) return

      awaitingReply = true
      try {
        socket.send(blob)
      } catch (err) {
        awaitingReply = false
        return
      }

      clearReplyTimer()
      replyTimer = setTimeout(() => {
        awaitingReply = false
      }, 10000)
    },
    'image/jpeg',
    0.8
  )
}

function handleMessage(event) {
  if (typeof event.data === 'string') {
    let data
    try {
      data = JSON.parse(event.data)
    } catch (err) {
      return
    }

    if (data.success === false) {
      warning.value = data.message || '后端返回了错误结果'
      awaitingReply = false
      clearReplyTimer()
      return
    }

    latestResult.value = data
    if (data.statistics) stats.value = data.statistics
    return
  }

  setAnnotatedUrl(event.data)
  receivedFrames.value += 1
  awaitingReply = false
  clearReplyTimer()
}

function connectSocket() {
  wsStatus.value = 'connecting'

  const ws = new WebSocket(WS_URL)
  ws.binaryType = 'blob'
  socket = ws

  ws.onopen = () => {
    if (socket !== ws) return
    wsStatus.value = 'connected'
    connecting.value = false
    running.value = true
    warning.value = ''

    if (sendTimer) clearInterval(sendTimer)
    sendTimer = setInterval(sendFrame, 100)
  }

  ws.onmessage = (event) => {
    if (socket !== ws) return
    handleMessage(event)
  }

  ws.onerror = () => {
    if (socket !== ws) return
    error.value = 'WebSocket 连接出错，请确认后端服务已启动且端口为 8000'
  }

  ws.onclose = (event) => {
    if (socket !== ws) return
    wsStatus.value = 'disconnected'
    connecting.value = false

    if (running.value) {
      const reason = event.reason ? `：${event.reason}` : ''
      warning.value = `实时分析连接已断开（code ${event.code}${reason}），请重新开始分析`
    }
    cleanup()
  }
}

function cleanup() {
  running.value = false
  connecting.value = false
  awaitingReply = false
  clearReplyTimer()

  if (sendTimer) {
    clearInterval(sendTimer)
    sendTimer = null
  }

  if (socket) {
    const ws = socket
    socket = null
    ws.onopen = null
    ws.onmessage = null
    ws.onerror = null
    ws.onclose = null
    if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) {
      ws.close()
    }
  }

  if (stream) {
    stream.getTracks().forEach((track) => track.stop())
    stream = null
  }

  if (videoRef.value) {
    videoRef.value.srcObject = null
  }

  if (annotatedSrc.value) {
    URL.revokeObjectURL(annotatedSrc.value)
    annotatedSrc.value = ''
  }
}

async function start() {
  if (running.value || connecting.value) return
  error.value = ''
  warning.value = ''
  receivedFrames.value = 0

  if (!navigator.mediaDevices?.getUserMedia) {
    error.value = '当前浏览器环境不支持摄像头访问，请使用 localhost / 127.0.0.1 并通过现代浏览器访问'
    return
  }

  const seq = ++startSeq
  connecting.value = true

  let startupTimer = null
  let timedOut = false

  try {
    const health = await checkHealth()
    if (seq !== startSeq) return

    if (!health || health.modules?.realtime_analysis !== 'ready') {
      error.value = '后端实时分析服务尚未初始化，请稍后重试'
      connecting.value = false
      return
    }

    const mediaPromise = navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
      audio: false
    })

    mediaPromise
      .then((lateStream) => {
        if (timedOut || seq !== startSeq) {
          lateStream.getTracks().forEach((track) => track.stop())
        }
      })
      .catch(() => {})

    const media = await Promise.race([
      mediaPromise,
      new Promise((_, reject) => {
        startupTimer = setTimeout(() => {
          timedOut = true
          const timeoutError = new Error('摄像头启动超时')
          timeoutError.name = 'TimeoutError'
          reject(timeoutError)
        }, 15000)
      })
    ])

    if (startupTimer) {
      clearTimeout(startupTimer)
      startupTimer = null
    }

    if (seq !== startSeq) {
      media.getTracks().forEach((track) => track.stop())
      return
    }

    stream = media

    await nextTick()
    if (seq !== startSeq) return
    const video = videoRef.value
    if (!video) {
      cleanup()
      return
    }

    video.srcObject = media
    await video.play().catch(() => {})

    if (seq !== startSeq) return
    connectSocket()
  } catch (err) {
    if (startupTimer) {
      clearTimeout(startupTimer)
      startupTimer = null
    }
    if (seq !== startSeq) return

    connecting.value = false
    running.value = false

    if (err?.name === 'NotAllowedError' || err?.name === 'SecurityError') {
      error.value = '摄像头权限被拒绝，请在浏览器地址栏允许访问摄像头后重试'
    } else if (err?.name === 'NotFoundError' || err?.name === 'OverconstrainedError') {
      error.value = '未检测到可用摄像头设备'
    } else if (err?.name === 'NotReadableError') {
      error.value = '摄像头正被其他程序占用，无法读取画面'
    } else if (err?.name === 'TimeoutError') {
      error.value = '摄像头启动超时：请检查摄像头是否可用，并确认已允许浏览器访问摄像头'
    } else {
      error.value = `无法启动摄像头或连接实时分析：${err?.message || err}`
    }
    cleanup()
  }
}

function stop(manual = true) {
  startSeq += 1
  const wasRunning = running.value || connecting.value
  cleanup()
  wsStatus.value = 'idle'
  if (manual && wasRunning) {
    warning.value = ''
    error.value = ''
  }
}

async function downloadCsv() {
  exporting.value = true
  error.value = ''
  try {
    await exportStatistics()
  } catch (err) {
    error.value = `导出 CSV 失败：${extractErrorMessage(err)}`
  } finally {
    exporting.value = false
  }
}

async function refreshStats() {
  if (running.value) return
  try {
    stats.value = await getStatistics()
  } catch (err) {
    // 未连接后端时由全局健康检查提示，这里静默
  }
}

onMounted(() => {
  refreshStats()
  pollingTimer = setInterval(refreshStats, 3000)
})

onBeforeUnmount(() => {
  if (pollingTimer) clearInterval(pollingTimer)
  cleanup()
})
</script>
