<template>
  <div>
    <div class="page-header">
      <div>
        <div class="page-title">图片分析</div>
        <div class="page-desc">
          上传一张包含人脸的图片，后端将完成人脸检测、七分类情绪识别、头部姿态估计与
          Blendshapes 面部动作分析。
        </div>
      </div>
    </div>

    <div v-if="error" class="alert alert-danger">{{ error }}</div>

    <div class="split-grid">
      <div class="card card-pad">
        <div class="section-title-row">
          <div>
            <div class="card-title">待分析图片</div>
            <div class="card-subtitle">支持 JPG / PNG / WebP，单张不超过 10 MB</div>
          </div>
          <span v-if="file" class="badge badge-muted">{{ formatSize(file.size) }}</span>
        </div>

        <input
          ref="fileInput"
          type="file"
          accept="image/*"
          style="display: none"
          @change="onFileChange"
        />

        <div
          v-if="!previewUrl"
          class="dropzone"
          :class="{ dragging: isDragging }"
          @click="fileInput?.click()"
          @dragover.prevent="isDragging = true"
          @dragleave.prevent="isDragging = false"
          @drop.prevent="onDrop"
        >
          <div class="dropzone-icon">
            <svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
              <polyline points="17 8 12 3 7 8" />
              <line x1="12" y1="3" x2="12" y2="15" />
            </svg>
          </div>
          <div class="dropzone-title">点击选择图片，或将图片拖拽到此处</div>
          <div class="dropzone-hint">也可以直接使用项目根目录下的 test.jpg 进行测试</div>
        </div>

        <div v-else>
          <div class="preview-stage">
            <div class="preview-inner">
              <img :src="previewUrl" alt="待分析图片" @load="onImageLoad" />
              <canvas ref="canvasRef"></canvas>
            </div>
          </div>

          <div class="preview-meta">
            <span class="mono">{{ file?.name }}</span>
            <span v-if="result">
              {{ result.image_width }} × {{ result.image_height }} px · 检测到 {{ result.face_count }} 张人脸
            </span>
            <span v-else-if="naturalSize.width">
              {{ naturalSize.width }} × {{ naturalSize.height }} px
            </span>
          </div>

          <div class="camera-toolbar">
            <button class="btn btn-primary" :disabled="loading" @click="runAnalyze">
              <span v-if="loading" class="spinner"></span>
              {{ loading ? (progress > 0 && progress < 100 ? `上传中 ${progress}%` : '分析中...') : '开始分析' }}
            </button>
            <button class="btn btn-ghost" :disabled="loading" @click="fileInput?.click()">更换图片</button>
            <button class="btn btn-ghost" :disabled="loading" @click="reset">清空</button>
          </div>
        </div>
      </div>

      <div class="stack">
        <div v-if="loading" class="card card-pad empty-state">
          <span class="spinner dark" style="display: inline-block; vertical-align: middle; margin-right: 8px"></span>
          正在分析图片，请稍候...
        </div>

        <div v-else-if="result && result.faces.length === 0" class="card card-pad">
          <div class="card-title">分析结果</div>
          <div class="empty-state">
            图片尺寸 {{ result.image_width }} × {{ result.image_height }} px，未检测到人脸。<br />
            请尝试更换清晰、正面、光线充足的人脸图片。
          </div>
        </div>

        <template v-else-if="result && selectedFace">
          <div class="card card-pad">
            <div class="section-title-row">
              <div>
                <div class="card-title">分析结果</div>
                <div class="card-subtitle">模型 {{ result.model }}</div>
              </div>
              <span class="badge badge-success">检测到 {{ result.face_count }} 张人脸</span>
            </div>

            <div class="face-tabs">
              <button
                v-for="face in result.faces"
                :key="face.face_id"
                class="face-tab"
                :class="{ active: selectedFaceId === face.face_id }"
                @click="selectedFaceId = face.face_id"
              >
                <span
                  class="dot"
                  :style="{ background: emotionMeta(face.emotion?.emotion).color }"
                ></span>
                人脸 {{ face.face_id + 1 }} · {{ face.emotion?.emotion_cn || '未知' }}
              </button>
            </div>

            <div class="emotion-hero">
              <div
                class="emotion-dot"
                :style="{ background: emotionMeta(selectedFace.emotion?.emotion).color }"
              >
                {{ (selectedFace.emotion?.emotion_cn || '?').slice(0, 1) }}
              </div>
              <div>
                <div class="emotion-name">{{ selectedFace.emotion?.emotion_cn || '未知' }}</div>
                <div class="emotion-en">{{ selectedFace.emotion?.emotion }} · {{ selectedFace.emotion?.model }}</div>
              </div>
              <div class="emotion-conf">
                <strong>{{ selectedFace.emotion?.confidence_percent?.toFixed(2) }}%</strong>
                <span>置信度</span>
              </div>
            </div>

            <div class="card-subtitle" style="margin-bottom: 8px">七分类概率分布</div>
            <div
              v-for="item in sortedProbabilities"
              :key="item.key"
              class="bar-row"
            >
              <span class="bar-label">
                <span class="legend-swatch" :style="{ background: item.color }"></span>
                {{ item.cn }}
              </span>
              <span class="bar-track">
                <span
                  class="bar-fill"
                  :style="{ width: Math.max(item.percent, item.value > 0 ? 2 : 0) + '%', background: item.color }"
                ></span>
              </span>
              <span class="bar-value">{{ (item.value * 100).toFixed(1) }}%</span>
            </div>

            <div class="detail-list">
              <div><span>关键点数量</span>{{ selectedFace.landmark_count }}</div>
              <div><span>人脸框</span>{{ selectedFace.bounding_box.width }} × {{ selectedFace.bounding_box.height }} px</div>
              <div><span>裁剪尺寸</span>{{ selectedFace.crop_image_size.width }} × {{ selectedFace.crop_image_size.height }} px</div>
              <div><span>人脸编号</span>#{{ selectedFace.face_id }}</div>
            </div>
          </div>

          <div class="card card-pad">
            <div class="section-title-row" style="margin-bottom: 10px">
              <div>
                <div class="card-title">头部姿态</div>
                <div class="card-subtitle">Pitch（俯仰）/ Yaw（偏航）/ Roll（翻滚）</div>
              </div>
              <span
                class="badge"
                :class="selectedFace.head_pose?.success ? 'badge-success' : 'badge-muted'"
              >
                {{ selectedFace.head_pose?.success ? '已获取' : '不可用' }}
              </span>
            </div>

            <div v-if="selectedFace.head_pose?.success" class="pose-grid">
              <div class="pose-item">
                <div class="pose-value">{{ formatAngle(selectedFace.head_pose.pitch) }}°</div>
                <div class="pose-label">Pitch 俯仰</div>
              </div>
              <div class="pose-item">
                <div class="pose-value">{{ formatAngle(selectedFace.head_pose.yaw) }}°</div>
                <div class="pose-label">Yaw 偏航</div>
              </div>
              <div class="pose-item">
                <div class="pose-value">{{ formatAngle(selectedFace.head_pose.roll) }}°</div>
                <div class="pose-label">Roll 翻滚</div>
              </div>
            </div>
            <div v-else class="empty-state" style="padding: 14px">
              {{ selectedFace.head_pose?.message || '未获取到头部姿态数据' }}
            </div>
          </div>

          <div class="card card-pad">
            <div class="section-title-row" style="margin-bottom: 10px">
              <div>
                <div class="card-title">面部动作（Blendshapes）</div>
                <div class="card-subtitle">
                  <template v-if="blendshapes?.success">
                    {{ blendshapes.blendshape_count }} 个动作参数 · 检测阈值 {{ blendshapes.action_threshold }}
                  </template>
                  <template v-else>面部动作分析结果</template>
                </div>
              </div>
              <span
                class="badge"
                :class="blendshapes?.success ? 'badge-success' : 'badge-muted'"
              >
                {{ blendshapes?.success ? `${blendshapes.detected_actions?.length || 0} 项动作` : '不可用' }}
              </span>
            </div>

            <template v-if="blendshapes?.success">
              <div v-if="blendshapes.detected_actions?.length" class="chip-list" style="margin-bottom: 14px">
                <span
                  v-for="action in blendshapes.detected_actions"
                  :key="action.action"
                  class="chip"
                >
                  {{ action.name || ACTION_NAMES[action.action] || action.action }}
                  {{ (action.score * 100).toFixed(0) }}%
                </span>
              </div>
              <div v-else class="alert alert-info" style="margin-bottom: 14px">
                当前未检测到超过阈值的明显面部动作。
              </div>

              <div class="card-subtitle" style="margin-bottom: 6px">重点动作指标</div>
              <div
                v-for="item in actionScores"
                :key="item.key"
                class="bar-row"
              >
                <span class="bar-label">{{ item.cn }}</span>
                <span class="bar-track">
                  <span
                    class="bar-fill"
                    :style="{ width: Math.max(item.score * 100, item.score > 0 ? 2 : 0) + '%', background: '#6d6dff' }"
                  ></span>
                </span>
                <span class="bar-value">{{ (item.score * 100).toFixed(0) }}%</span>
              </div>

              <details class="blend-details">
                <summary>查看分数最高的 10 个 Blendshape 原始参数</summary>
                <div class="blend-list">
                  <div
                    v-for="item in blendshapes.top_blendshapes"
                    :key="item.name"
                    class="bar-row"
                  >
                    <span class="bar-label mono" style="font-size: 11px">{{ item.name }}</span>
                    <span class="bar-track">
                      <span
                        class="bar-fill"
                        :style="{ width: Math.max(item.score * 100, item.score > 0 ? 2 : 0) + '%', background: '#a78bfa' }"
                      ></span>
                    </span>
                    <span class="bar-value">{{ (item.score * 100).toFixed(1) }}%</span>
                  </div>
                </div>
              </details>
            </template>
            <div v-else class="empty-state" style="padding: 14px">
              {{ blendshapes?.message || '未获取到 Blendshapes 数据' }}
            </div>
          </div>
        </template>

        <div v-else class="card card-pad">
          <div class="card-title">分析结果</div>
          <div class="empty-state" style="line-height: 1.9">
            选择图片并点击“开始分析”后，这里将展示：<br />
            情绪识别结果与七分类概率、头部姿态角度、面部动作指标。
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { computed, nextTick, onBeforeUnmount, ref, watch } from 'vue'
import { analyzeImage, extractErrorMessage, EMOTIONS, emotionMeta, ACTION_NAMES } from '../api'

const MAX_SIZE = 10 * 1024 * 1024

const fileInput = ref(null)
const canvasRef = ref(null)
const previewUrl = ref('')
const file = ref(null)
const naturalSize = ref({ width: 0, height: 0 })
const result = ref(null)
const selectedFaceId = ref(null)
const loading = ref(false)
const progress = ref(0)
const error = ref('')
const isDragging = ref(false)

const selectedFace = computed(() => {
  if (!result.value) return null
  return result.value.faces.find((face) => face.face_id === selectedFaceId.value) || result.value.faces[0] || null
})

const blendshapes = computed(() => selectedFace.value?.blendshape_analysis || null)

const sortedProbabilities = computed(() => {
  const probabilities = selectedFace.value?.emotion?.probabilities || {}
  return EMOTIONS.map((emotion) => {
    const value = Number(probabilities[emotion.key] || 0)
    return {
      key: emotion.key,
      cn: emotion.cn,
      color: emotion.color,
      value,
      percent: value * 100
    }
  }).sort((a, b) => b.value - a.value)
})

const actionScores = computed(() => {
  const scores = blendshapes.value?.action_scores || {}
  return Object.entries(scores)
    .map(([key, score]) => ({
      key,
      cn: ACTION_NAMES[key] || key,
      score: Number(score || 0)
    }))
    .sort((a, b) => b.score - a.score)
})

function formatSize(bytes) {
  if (!bytes && bytes !== 0) return ''
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / 1024 / 1024).toFixed(2)} MB`
}

function formatAngle(value) {
  if (value === null || value === undefined) return '--'
  return Number(value).toFixed(1)
}

function validateAndSetFile(target) {
  error.value = ''
  if (!target) return
  if (!target.type.startsWith('image/')) {
    error.value = '请选择图片文件（JPG / PNG / WebP 等）'
    return
  }
  if (target.size > MAX_SIZE) {
    error.value = '图片大小不能超过 10 MB'
    return
  }
  resetResult()
  if (previewUrl.value) URL.revokeObjectURL(previewUrl.value)
  file.value = target
  previewUrl.value = URL.createObjectURL(target)
}

function onFileChange(event) {
  validateAndSetFile(event.target.files?.[0])
  event.target.value = ''
}

function onDrop(event) {
  isDragging.value = false
  validateAndSetFile(event.dataTransfer?.files?.[0])
}

function resetResult() {
  result.value = null
  selectedFaceId.value = null
  loading.value = false
  progress.value = 0
  clearCanvas()
}

function reset() {
  resetResult()
  error.value = ''
  if (previewUrl.value) URL.revokeObjectURL(previewUrl.value)
  previewUrl.value = ''
  file.value = null
  naturalSize.value = { width: 0, height: 0 }
}

function onImageLoad(event) {
  naturalSize.value = {
    width: event.target.naturalWidth,
    height: event.target.naturalHeight
  }
  nextTick(drawOverlay)
}

function clearCanvas() {
  const canvas = canvasRef.value
  if (!canvas) return
  const ctx = canvas.getContext('2d')
  ctx?.clearRect(0, 0, canvas.width, canvas.height)
}

function drawOverlay() {
  const canvas = canvasRef.value
  const data = result.value
  if (!canvas || !data) return

  canvas.width = data.image_width || naturalSize.value.width || 1
  canvas.height = data.image_height || naturalSize.value.height || 1
  const ctx = canvas.getContext('2d')
  ctx.clearRect(0, 0, canvas.width, canvas.height)

  const scale = Math.max(canvas.width / 640, canvas.height / 640)
  const fontSize = Math.max(12 * scale, canvas.width * 0.022)

  data.faces.forEach((face) => {
    const box = face.bounding_box
    const active = face.face_id === selectedFaceId.value
    const color = active ? '#a78bfa' : '#34d399'

    ctx.lineWidth = Math.max(2 * scale, canvas.width * 0.004)
    ctx.strokeStyle = color
    ctx.strokeRect(box.x_min, box.y_min, box.width, box.height)

    const meta = emotionMeta(face.emotion?.emotion)
    const label = `Face ${face.face_id + 1} · ${face.emotion?.emotion_cn || '未知'} ${Number(face.emotion?.confidence_percent || 0).toFixed(1)}%`

    ctx.font = `600 ${fontSize}px "Microsoft YaHei", sans-serif`
    const textWidth = ctx.measureText(label).width
    const padding = fontSize * 0.45
    const labelHeight = fontSize * 1.55
    const labelY = Math.max(0, box.y_min - labelHeight - 4 * scale)

    ctx.fillStyle = active ? 'rgba(91, 91, 246, 0.92)' : 'rgba(15, 23, 42, 0.82)'
    ctx.fillRect(box.x_min, labelY, textWidth + padding * 2, labelHeight)

    ctx.fillStyle = '#fff'
    ctx.textBaseline = 'middle'
    ctx.fillText(label, box.x_min + padding, labelY + labelHeight / 2)

    if (active) {
      ctx.fillStyle = meta.color
      ctx.beginPath()
      ctx.arc(box.x_min + padding * 0.6, labelY + labelHeight / 2, fontSize * 0.18, 0, Math.PI * 2)
      ctx.fill()
    }
  })
}

async function runAnalyze() {
  if (!file.value || loading.value) return
  error.value = ''
  loading.value = true
  progress.value = 0
  result.value = null
  selectedFaceId.value = null
  clearCanvas()

  try {
    const data = await analyzeImage(file.value, (event) => {
      if (event.total) {
        progress.value = Math.round((event.loaded / event.total) * 100)
      }
    })

    if (!data.success) {
      error.value = '图片分析未成功，请检查图片内容'
      return
    }

    result.value = data
    selectedFaceId.value = data.faces[0]?.face_id ?? null
    await nextTick()
    drawOverlay()
  } catch (err) {
    error.value = extractErrorMessage(err, '图片分析失败，请确认后端服务已启动')
  } finally {
    loading.value = false
    progress.value = 0
  }
}

watch(selectedFaceId, () => {
  nextTick(drawOverlay)
})

onBeforeUnmount(() => {
  if (previewUrl.value) URL.revokeObjectURL(previewUrl.value)
})
</script>
