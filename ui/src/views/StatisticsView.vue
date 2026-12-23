<template>
  <div>
    <div class="page-header">
      <div>
        <div class="page-title">统计分析</div>
        <div class="page-desc">
          查看后端累计的实时情绪统计：处理帧数、预测次数、运行时间与七类情绪占比，并支持导出 CSV。
        </div>
      </div>
      <div class="file-actions">
        <label class="switch">
          <input v-model="autoRefresh" type="checkbox" />
          自动刷新（3 秒）
        </label>
        <button class="btn btn-ghost" :disabled="loading" @click="refresh()">
          <span v-if="loading" class="spinner dark"></span>
          刷新
        </button>
        <button class="btn btn-primary" :disabled="exporting" @click="downloadCsv">
          <span v-if="exporting" class="spinner"></span>
          {{ exporting ? '导出中...' : '导出 CSV' }}
        </button>
      </div>
    </div>

    <div v-if="error" class="alert alert-danger">{{ error }}</div>

    <div class="alert alert-info">
      统计数据来自 WebSocket 实时分析，同一张人脸在不同帧中会重复计数；单张图片分析不计入统计；
      数据保存在后端进程内存中，后端重启后会重新累计。
    </div>

    <div class="metric-grid" style="margin-bottom: 18px">
      <div class="card metric-card">
        <div class="metric-label">总处理帧数</div>
        <div class="metric-value">{{ stats?.total_frames ?? 0 }}<small>帧</small></div>
      </div>
      <div class="card metric-card">
        <div class="metric-label">累计情绪预测次数</div>
        <div class="metric-value">{{ stats?.total_predictions ?? 0 }}<small>次</small></div>
      </div>
      <div class="card metric-card">
        <div class="metric-label">累计结果数（total_faces）</div>
        <div class="metric-value">{{ stats?.total_faces ?? 0 }}<small>次</small></div>
      </div>
      <div class="card metric-card">
        <div class="metric-label">统计周期运行时间</div>
        <div class="metric-value" style="font-size: 22px">{{ durationText }}</div>
      </div>
    </div>

    <div class="split-grid">
      <div class="card card-pad">
        <div class="section-title-row">
          <div>
            <div class="card-title">情绪分布</div>
            <div class="card-subtitle">按预测次数占比</div>
          </div>
          <span class="badge badge-muted">{{ stats?.emotions?.length || 0 }} 类已出现</span>
        </div>

        <div class="donut-wrap">
          <div class="donut" :style="{ background: donutBackground }">
            <div class="donut-hole">
              <div>
                <strong>{{ stats?.total_predictions ?? 0 }}</strong>
                <span style="display: block">次预测</span>
              </div>
            </div>
          </div>
          <div class="legend">
            <div v-for="item in legendItems" :key="item.key" class="legend-item">
              <span class="legend-swatch" :style="{ background: item.color }"></span>
              <span>{{ item.cn }}</span>
              <span style="color: var(--text-muted)">{{ item.key }}</span>
              <span class="legend-count">{{ item.count }} 次 · {{ item.percentage }}%</span>
            </div>
          </div>
        </div>
      </div>

      <div class="card card-pad">
        <div class="section-title-row">
          <div>
            <div class="card-title">情绪排行</div>
            <div class="card-subtitle">至少出现过一次的预测类别</div>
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
        <div v-else class="empty-state">
          暂无统计数据。请先到“实时分析”页面开启摄像头分析，或点击右上角刷新。
        </div>
      </div>
    </div>

    <div class="card card-pad" style="margin-top: 18px">
      <div class="section-title-row">
        <div>
          <div class="card-title">明细数据</div>
          <div class="card-subtitle">GET /api/statistics</div>
        </div>
        <span class="badge badge-muted" v-if="updatedAt">更新于 {{ updatedAt }}</span>
      </div>

      <div style="overflow-x: auto">
        <table class="table">
          <thead>
            <tr>
              <th>情绪类别</th>
              <th>英文类别</th>
              <th>预测次数</th>
              <th>占比</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="item in tableRows" :key="item.key">
              <td>
                <span class="legend-swatch" :style="{ background: item.color, display: 'inline-block', marginRight: '8px' }"></span>
                {{ item.cn }}
              </td>
              <td class="mono">{{ item.key }}</td>
              <td class="num">{{ item.count }}</td>
              <td class="num">{{ item.percentage }}%</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>
</template>

<script setup>
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { EMOTIONS, emotionMeta, exportStatistics, extractErrorMessage, getStatistics } from '../api'

const stats = ref(null)
const loading = ref(false)
const exporting = ref(false)
const error = ref('')
const autoRefresh = ref(true)
const updatedAt = ref('')

let timer = null

const legendItems = computed(() => {
  const map = new Map((stats.value?.emotions || []).map((item) => [item.emotion, item]))
  return EMOTIONS.map((emotion) => {
    const found = map.get(emotion.key)
    return {
      key: emotion.key,
      cn: emotion.cn,
      color: emotion.color,
      count: found?.count ?? 0,
      percentage: found?.percentage ?? 0
    }
  })
})

const tableRows = computed(() => {
  const map = new Map((stats.value?.emotions || []).map((item) => [item.emotion, item]))
  return EMOTIONS.map((emotion) => {
    const found = map.get(emotion.key)
    return {
      key: emotion.key,
      cn: emotion.cn,
      color: emotion.color,
      count: found?.count ?? 0,
      percentage: found?.percentage ?? 0
    }
  }).sort((a, b) => b.count - a.count || EMOTIONS.findIndex((e) => e.key === a.key) - EMOTIONS.findIndex((e) => e.key === b.key))
})

const donutBackground = computed(() => {
  const total = stats.value?.total_predictions || 0
  if (!total) return '#eef1f7'

  let cursor = 0
  const stops = []
  for (const item of stats.value.emotions || []) {
    const start = (cursor / total) * 100
    cursor += item.count
    const end = (cursor / total) * 100
    stops.push(`${emotionMeta(item.emotion).color} ${start.toFixed(2)}% ${end.toFixed(2)}%`)
  }
  return `conic-gradient(${stops.join(', ')})`
})

const durationText = computed(() => {
  const seconds = Number(stats.value?.elapsed_seconds || 0)
  if (seconds < 60) return `${seconds.toFixed(1)} 秒`
  const minutes = Math.floor(seconds / 60)
  const rest = Math.round(seconds % 60)
  if (minutes < 60) return `${minutes} 分 ${rest} 秒`
  return `${Math.floor(minutes / 60)} 时 ${minutes % 60} 分`
})

async function refresh(silent = false) {
  if (!silent) loading.value = true
  try {
    stats.value = await getStatistics()
    error.value = ''
    updatedAt.value = new Date().toLocaleTimeString('zh-CN', { hour12: false })
  } catch (err) {
    if (!silent) error.value = extractErrorMessage(err, '获取统计数据失败，请确认后端服务已启动')
  } finally {
    loading.value = false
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

function startTimer() {
  stopTimer()
  if (autoRefresh.value) {
    timer = setInterval(() => refresh(true), 3000)
  }
}

function stopTimer() {
  if (timer) {
    clearInterval(timer)
    timer = null
  }
}

watch(autoRefresh, () => {
  startTimer()
})

onMounted(() => {
  refresh()
  startTimer()
})

onBeforeUnmount(stopTimer)
</script>
