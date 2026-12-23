import axios from 'axios'

export const API_BASE_URL = 'http://127.0.0.1:8000'
export const WS_URL = 'ws://127.0.0.1:8000/ws/realtime'

const http = axios.create({
  baseURL: API_BASE_URL,
  timeout: 120000
})

export function getHealth() {
  return http.get('/api/health').then((res) => res.data)
}

export function analyzeImage(file, onUploadProgress) {
  const formData = new FormData()
  formData.append('file', file)

  return http
    .post('/api/analyze/image', formData, { onUploadProgress })
    .then((res) => res.data)
}

export function getStatistics() {
  return http.get('/api/statistics').then((res) => res.data)
}

export function exportStatistics() {
  return http
    .get('/api/statistics/export', { responseType: 'blob' })
    .then((res) => {
      const url = URL.createObjectURL(res.data)
      const link = document.createElement('a')
      link.href = url
      link.download = 'emotion_statistics.csv'
      document.body.appendChild(link)
      link.click()
      link.remove()
      URL.revokeObjectURL(url)
    })
}

export function extractErrorMessage(error, fallback = '请求失败，请稍后重试') {
  if (error?.response) {
    const detail = error.response.data?.detail
    if (typeof detail === 'string') return detail
    if (Array.isArray(detail) && detail[0]?.msg) return detail[0].msg
    if (error.response.status === 413) return '图片大小不能超过 10 MB'
    if (error.response.status === 503) return '分析服务尚未初始化'
    if (error.response.status === 400) return '图片无效或无法解码'
    if (error.response.status === 500) return '后端分析过程中发生异常'
  }
  if (error?.code === 'ECONNABORTED') return '请求超时，请稍后重试'
  return fallback
}

export const EMOTIONS = [
  { key: 'angry', cn: '愤怒', color: '#e5484d' },
  { key: 'disgust', cn: '厌恶', color: '#8e6c3a' },
  { key: 'fear', cn: '恐惧', color: '#7c5cff' },
  { key: 'happy', cn: '开心', color: '#f5a524' },
  { key: 'neutral', cn: '中性', color: '#6b7a90' },
  { key: 'sad', cn: '悲伤', color: '#3b82f6' },
  { key: 'surprise', cn: '惊讶', color: '#14b8a6' }
]

export function emotionMeta(key) {
  return EMOTIONS.find((item) => item.key === key) || { key, cn: key || '未知', color: '#94a3b8' }
}

export const ACTION_NAMES = {
  smile: '嘴角上扬',
  frown: '嘴角下垂',
  brow_down: '皱眉',
  brow_inner_up: '眉毛内侧上扬',
  jaw_open: '张嘴',
  eye_blink: '闭眼',
  eye_wide: '眼睛睁大',
  mouth_pucker: '嘴唇嘟起',
  mouth_press: '嘴唇紧闭',
  cheek_squint: '脸颊收紧'
}
