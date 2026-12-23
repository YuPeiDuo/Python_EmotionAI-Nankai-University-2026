<template>
  <div>
    <section class="hero">
      <div class="hero-kicker">EmotionAI · MediaPipe + FER2013 CNN V3</div>
      <h1>人脸表情识别与实时情绪分析</h1>
      <p>
        上传图片或开启摄像头，即可完成人脸检测、七分类情绪识别、头部姿态估计与
        Blendshapes 面部动作分析，并查看实时情绪统计。
      </p>
      <div class="hero-actions">
        <router-link class="btn btn-light" to="/image">开始图片分析</router-link>
        <router-link class="btn" to="/realtime">开启实时分析</router-link>
        <router-link class="btn" to="/statistics">查看统计</router-link>
      </div>
    </section>

    <div v-if="!healthState.reachable && healthState.checkedAt" class="alert alert-danger">
      {{ healthState.error || '后端服务不可用，请检查是否已启动 uvicorn。' }}
    </div>

    <div class="feature-grid">
      <router-link class="card feature-card" to="/image">
        <div class="feature-icon">
          <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <rect x="3" y="3" width="18" height="18" rx="2" />
            <circle cx="8.5" cy="8.5" r="1.5" />
            <path d="M21 15l-5-5L5 21" />
          </svg>
        </div>
        <div class="feature-title">图片分析</div>
        <div class="feature-desc">
          上传 jpg / png 图片，返回人脸框、情绪概率分布、头部姿态角度与面部动作指标。
        </div>
        <div class="feature-link">进入图片分析 →</div>
      </router-link>

      <router-link class="card feature-card" to="/realtime">
        <div class="feature-icon">
          <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <path d="M23 7l-7 5 7 5V7z" />
            <rect x="1" y="5" width="15" height="14" rx="2" />
          </svg>
        </div>
        <div class="feature-title">实时分析</div>
        <div class="feature-desc">
          通过 WebSocket 持续发送摄像头画面帧，实时查看后端标注画面、当前情绪与统计数据。
        </div>
        <div class="feature-link">进入实时分析 →</div>
      </router-link>

      <router-link class="card feature-card" to="/statistics">
        <div class="feature-icon">
          <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <path d="M3 3v18h18" />
            <rect x="7" y="12" width="3" height="6" />
            <rect x="12" y="8" width="3" height="10" />
            <rect x="17" y="5" width="3" height="13" />
          </svg>
        </div>
        <div class="feature-title">统计分析</div>
        <div class="feature-desc">
          查看实时分析累计的情绪分布、处理帧数与运行时间，并导出 UTF-8 CSV 统计文件。
        </div>
        <div class="feature-link">进入统计分析 →</div>
      </router-link>
    </div>

    <div class="card card-pad">
      <div class="section-title-row">
        <div>
          <div class="card-title">后端服务状态</div>
          <div class="card-subtitle">GET /api/health · 每 15 秒自动检测</div>
        </div>
        <button class="btn btn-ghost btn-sm" :disabled="healthState.loading" @click="refresh">
          <span v-if="healthState.loading" class="spinner dark"></span>
          重新检测
        </button>
      </div>

      <div v-if="healthState.data" class="module-grid">
        <div class="module-item">
          <span>图片分析服务</span>
          <span
            class="badge"
            :class="healthState.data.modules?.image_analysis === 'ready' ? 'badge-success' : 'badge-danger'"
          >
            {{ healthState.data.modules?.image_analysis === 'ready' ? '可用' : '不可用' }}
          </span>
        </div>
        <div class="module-item">
          <span>实时分析服务</span>
          <span
            class="badge"
            :class="healthState.data.modules?.realtime_analysis === 'ready' ? 'badge-success' : 'badge-danger'"
          >
            {{ healthState.data.modules?.realtime_analysis === 'ready' ? '可用' : '不可用' }}
          </span>
        </div>
        <div class="module-item">
          <span>服务状态</span>
          <span class="badge" :class="healthState.data.status === 'running' ? 'badge-success' : 'badge-danger'">
            {{ healthState.data.status === 'running' ? 'running' : 'unavailable' }}
          </span>
        </div>
        <div class="module-item">
          <span>情绪模型</span>
          <span class="badge badge-muted">EmotionAI-CNN-V3 · CPU</span>
        </div>
      </div>
      <div v-else class="empty-state">
        {{ healthState.loading ? '正在检测后端服务...' : '尚未获取到后端状态' }}
      </div>
    </div>
  </div>
</template>

<script setup>
import { healthState, checkHealth } from '../health'

function refresh() {
  checkHealth()
}
</script>
