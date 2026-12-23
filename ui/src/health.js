import { reactive } from 'vue'
import { getHealth } from './api'

export const healthState = reactive({
  loading: false,
  reachable: false,
  data: null,
  error: '',
  checkedAt: null
})

let timer = null

export async function checkHealth() {
  healthState.loading = true
  try {
    const data = await getHealth()
    healthState.data = data
    healthState.reachable = true
    healthState.error = ''
  } catch (error) {
    healthState.reachable = false
    healthState.data = null
    healthState.error = '无法连接到后端服务，请确认后端已在 8000 端口启动'
  } finally {
    healthState.loading = false
    healthState.checkedAt = new Date()
  }
  return healthState.data
}

export function startHealthPolling(interval = 15000) {
  stopHealthPolling()
  checkHealth()
  timer = setInterval(checkHealth, interval)
}

export function stopHealthPolling() {
  if (timer) {
    clearInterval(timer)
    timer = null
  }
}
