import { createRouter, createWebHistory } from 'vue-router'

import DashboardView from './views/DashboardView.vue'
import ImageView from './views/ImageView.vue'
import RealtimeView from './views/RealtimeView.vue'
import StatisticsView from './views/StatisticsView.vue'

const routes = [
  { path: '/', name: 'dashboard', component: DashboardView, meta: { title: '系统概览' } },
  { path: '/image', name: 'image', component: ImageView, meta: { title: '图片分析' } },
  { path: '/realtime', name: 'realtime', component: RealtimeView, meta: { title: '实时分析' } },
  { path: '/statistics', name: 'statistics', component: StatisticsView, meta: { title: '统计分析' } }
]

const router = createRouter({
  history: createWebHistory(),
  routes
})

router.afterEach((to) => {
  document.title = `${to.meta.title || 'EmotionAI'} · EmotionAI`
})

export default router
