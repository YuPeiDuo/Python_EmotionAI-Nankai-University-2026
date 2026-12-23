<template>
  <div class="app-shell">
    <aside class="sidebar">
      <div class="brand">
        <div class="brand-logo">
          <svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <circle cx="12" cy="12" r="9" />
            <path d="M8 14s1.5 2 4 2 4-2 4-2" />
            <line x1="9" y1="9" x2="9.01" y2="9" />
            <line x1="15" y1="9" x2="15.01" y2="9" />
          </svg>
        </div>
        <div>
          <div class="brand-name">EmotionAI</div>
          <div class="brand-sub">人脸表情识别系统</div>
        </div>
      </div>

      <div class="nav-group-title">功能导航</div>
      <router-link class="nav-link" to="/" exact-active-class="router-link-active">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <rect x="3" y="3" width="7" height="9" rx="1" />
          <rect x="14" y="3" width="7" height="5" rx="1" />
          <rect x="14" y="12" width="7" height="9" rx="1" />
          <rect x="3" y="16" width="7" height="5" rx="1" />
        </svg>
        系统概览
      </router-link>
      <router-link class="nav-link" to="/image">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <rect x="3" y="3" width="18" height="18" rx="2" />
          <circle cx="8.5" cy="8.5" r="1.5" />
          <path d="M21 15l-5-5L5 21" />
        </svg>
        图片分析
      </router-link>
      <router-link class="nav-link" to="/realtime">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M23 7l-7 5 7 5V7z" />
          <rect x="1" y="5" width="15" height="14" rx="2" />
        </svg>
        实时分析
      </router-link>
      <router-link class="nav-link" to="/statistics">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M3 3v18h18" />
          <rect x="7" y="12" width="3" height="6" />
          <rect x="12" y="8" width="3" height="10" />
          <rect x="17" y="5" width="3" height="13" />
        </svg>
        统计分析
      </router-link>

      <div class="sidebar-footer">
        <div class="backend-pill">
          <span class="dot" :class="healthState.reachable ? 'online' : 'offline'"></span>
          <span v-if="healthState.loading && !healthState.checkedAt">正在检测后端...</span>
          <span v-else-if="healthState.reachable">后端在线 · 127.0.0.1:8000</span>
          <span v-else>后端离线</span>
        </div>
      </div>
    </aside>

    <main class="main">
      <router-view />
    </main>
  </div>
</template>

<script setup>
import { onMounted, onBeforeUnmount } from 'vue'
import { healthState, startHealthPolling, stopHealthPolling } from './health'

onMounted(() => {
  startHealthPolling(15000)
})

onBeforeUnmount(() => {
  stopHealthPolling()
})
</script>
