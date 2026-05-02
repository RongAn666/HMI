import React, { useEffect, useMemo, useRef, useState } from 'react'
import {
  BarChart,
  Bar,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  XAxis,
  YAxis,
  Tooltip,
  Cell,
  ReferenceLine,
} from 'recharts'
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Database,
  Gauge,
  Lock,
  LogOut,
  RadioTower,
  RefreshCcw,
  Settings,
  ShieldCheck,
  Signal,
  Zap,
} from 'lucide-react'

const LABELS = [
  '正常',
  '内圈 0.007',
  '滚动体 0.007',
  '外圈 0.007',
  '内圈 0.014',
  '滚动体 0.014',
  '外圈 0.014',
  '内圈 0.021',
  '滚动体 0.021',
  '外圈 0.021',
]

const DEFAULT_WS_URL = import.meta.env.VITE_WS_URL || 'ws://localhost:8000/ws'
const HISTORY_KEY = 'bearing-real-telemetry-history-v1'
const URL_KEY = 'bearing-real-ws-url-v1'
const MAX_HISTORY = 500

function safeNumber(value, fallback = 0) {
  const n = Number(value)
  return Number.isFinite(n) ? n : fallback
}

function formatTime(timestampMs) {
  if (!timestampMs) return '--'
  const d = new Date(timestampMs)
  return d.toLocaleTimeString('zh-CN', { hour12: false })
}

function downsample(array, maxPoints = 260) {
  if (!Array.isArray(array)) return []
  if (array.length <= maxPoints) return array
  const step = Math.ceil(array.length / maxPoints)
  const result = []
  for (let i = 0; i < array.length; i += step) result.push(array[i])
  return result
}

function normalizeAttention(attention, targetLength) {
  const list = Array.isArray(attention) ? attention.map((v) => safeNumber(v, 0)) : []
  if (!targetLength) return []
  if (list.length === targetLength) return list
  if (list.length === 0) return Array(targetLength).fill(0)
  const result = []
  for (let i = 0; i < targetLength; i += 1) {
    const idx = Math.min(list.length - 1, Math.floor((i / Math.max(1, targetLength - 1)) * (list.length - 1)))
    result.push(list[idx])
  }
  return result
}

function getAttentionThreshold(values) {
  if (!values.length) return Infinity
  const sorted = [...values].sort((a, b) => a - b)
  const idx = Math.max(0, Math.floor(sorted.length * 0.94))
  return sorted[idx]
}


function hydrateHistoryItem(item) {
  if (!item || typeof item !== 'object') return normalizeBackendPayload({})
  if ('system' in item || 'signals' in item || 'diagnosis' in item || 'xai_features' in item) {
    return normalizeBackendPayload(item)
  }
  return {
    raw: item.raw || null,
    timestampMs: safeNumber(item.timestampMs, Date.now()),
    inferenceMs: safeNumber(item.inferenceMs, 0),
    dataWindow: Array.isArray(item.dataWindow) ? item.dataWindow : [0, 0],
    timeWave: Array.isArray(item.timeWave) ? item.timeWave.map((v) => safeNumber(v, 0)) : [],
    freqX: Array.isArray(item.freqX) ? item.freqX.map((v) => safeNumber(v, 0)) : [],
    freqY: Array.isArray(item.freqY) ? item.freqY.map((v) => safeNumber(v, 0)) : [],
    statusCode: safeNumber(item.statusCode, -1),
    statusText: item.statusText || '历史记录',
    confidence: safeNumber(item.confidence, 0),
    allProbs: Array.isArray(item.allProbs) ? item.allProbs.map((v) => safeNumber(v, 0)) : [],
    fusionRatio: safeNumber(item.fusionRatio, 0.5),
    timeAttention: Array.isArray(item.timeAttention) ? item.timeAttention.map((v) => safeNumber(v, 0)) : [],
    freqAttention: Array.isArray(item.freqAttention) ? item.freqAttention.map((v) => safeNumber(v, 0)) : [],
    latentVector: Array.isArray(item.latentVector) ? item.latentVector.map((v) => safeNumber(v, 0)) : [],
    rms: safeNumber(item.rms, 0),
    kurtosis: safeNumber(item.kurtosis, 0),
    tsnePoints: normalizeTsnePoints(item.tsnePoints),
  }
}

function normalizeBackendPayload(raw) {
  const payload = raw || {}
  const system = payload.system || {}
  const signals = payload.signals || {}
  const diagnosis = payload.diagnosis || {}
  const xai = payload.xai_features || {}
  const health = payload.health_indicators || {}

  return {
    raw: payload,
    timestampMs: safeNumber(system.timestamp_ms, Date.now()),
    inferenceMs: safeNumber(system.inference_time_ms, 0),
    dataWindow: Array.isArray(system.data_window) ? system.data_window : [0, 0],
    timeWave: Array.isArray(signals.time_wave) ? signals.time_wave.map((v) => safeNumber(v, 0)) : [],
    freqX: Array.isArray(signals.freq_x) ? signals.freq_x.map((v) => safeNumber(v, 0)) : [],
    freqY: Array.isArray(signals.freq_y) ? signals.freq_y.map((v) => safeNumber(v, 0)) : [],
    statusCode: safeNumber(diagnosis.status_code, -1),
    statusText: diagnosis.status_text || '等待诊断',
    confidence: safeNumber(diagnosis.confidence, 0),
    allProbs: Array.isArray(diagnosis.all_probs) ? diagnosis.all_probs.map((v) => safeNumber(v, 0)) : [],
    fusionRatio: safeNumber(xai.fusion_ratio, 0.5),
    timeAttention: Array.isArray(xai.time_attention) ? xai.time_attention.map((v) => safeNumber(v, 0)) : [],
    freqAttention: Array.isArray(xai.freq_attention) ? xai.freq_attention.map((v) => safeNumber(v, 0)) : [],
    latentVector: Array.isArray(xai.latent_vector) ? xai.latent_vector.map((v) => safeNumber(v, 0)) : [],
    rms: safeNumber(health.rms, 0),
    kurtosis: safeNumber(health.kurtosis, 0),
    tsnePoints: normalizeTsnePoints(payload.visualization?.tsne_points),
  }
}

function normalizeTsnePoints(points) {
  if (!Array.isArray(points)) return []
  return points
    .map((p, index) => {
      if (Array.isArray(p)) {
        return { x: safeNumber(p[0], 0), y: safeNumber(p[1], 0), label: p[2] ?? index }
      }
      return {
        x: safeNumber(p.x ?? p.tsne_x ?? p[0], 0),
        y: safeNumber(p.y ?? p.tsne_y ?? p[1], 0),
        label: p.label ?? p.status_code ?? p.class ?? index,
        statusText: p.status_text || p.name || '',
      }
    })
    .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y))
}

function useRealtimeTelemetry() {
  const [wsUrl, setWsUrlState] = useState(() => localStorage.getItem(URL_KEY) || DEFAULT_WS_URL)
  const [latest, setLatest] = useState(null)
  const [history, setHistory] = useState(() => {
    try {
      const saved = JSON.parse(localStorage.getItem(HISTORY_KEY) || '[]')
      return Array.isArray(saved) ? saved.map(hydrateHistoryItem).slice(-MAX_HISTORY) : []
    } catch {
      return []
    }
  })
  const [status, setStatus] = useState('connecting')
  const [error, setError] = useState('')
  const [messageCount, setMessageCount] = useState(0)
  const reconnectTimer = useRef(null)
  const wsRef = useRef(null)

  const setWsUrl = (url) => {
    localStorage.setItem(URL_KEY, url)
    setWsUrlState(url)
  }

  useEffect(() => {
    let stopped = false

    function connect() {
      if (stopped) return
      setStatus('connecting')
      setError('')

      try {
        const ws = new WebSocket(wsUrl)
        wsRef.current = ws

        ws.onopen = () => {
          setStatus('connected')
          setError('')
        }

        ws.onmessage = (event) => {
          try {
            const parsed = JSON.parse(event.data)
            const normalized = normalizeBackendPayload(parsed)
            setLatest(normalized)
            setMessageCount((n) => n + 1)
            setHistory((prev) => {
              const next = [...prev, normalized].slice(-MAX_HISTORY)
              const compact = next.map((item) => ({
                timestampMs: item.timestampMs,
                inferenceMs: item.inferenceMs,
                dataWindow: item.dataWindow,
                statusCode: item.statusCode,
                statusText: item.statusText,
                confidence: item.confidence,
                fusionRatio: item.fusionRatio,
                rms: item.rms,
                kurtosis: item.kurtosis,
                latentVector: item.latentVector,
                tsnePoints: item.tsnePoints,
              }))
              localStorage.setItem(HISTORY_KEY, JSON.stringify(compact))
              return next
            })
          } catch (e) {
            setError(`收到的数据不是合法 JSON：${e.message}`)
          }
        }

        ws.onerror = () => {
          setStatus('error')
          setError(`无法连接后端：${wsUrl}`)
        }

        ws.onclose = () => {
          if (stopped) return
          setStatus('disconnected')
          reconnectTimer.current = setTimeout(connect, 2500)
        }
      } catch (e) {
        setStatus('error')
        setError(e.message)
        reconnectTimer.current = setTimeout(connect, 2500)
      }
    }

    connect()

    return () => {
      stopped = true
      if (reconnectTimer.current) clearTimeout(reconnectTimer.current)
      if (wsRef.current) wsRef.current.close()
    }
  }, [wsUrl])

  const reconnect = () => {
    if (wsRef.current) wsRef.current.close()
    setStatus('connecting')
  }

  const clearHistory = () => {
    localStorage.removeItem(HISTORY_KEY)
    setHistory([])
  }

  const importHistory = (items) => {
    if (!Array.isArray(items)) return
    const normalized = items.map((item) => hydrateHistoryItem(item.raw || item)).slice(-MAX_HISTORY)
    setHistory(normalized)
    localStorage.setItem(HISTORY_KEY, JSON.stringify(normalized))
    if (normalized.length) setLatest(normalized[normalized.length - 1])
  }

  return {
    wsUrl,
    setWsUrl,
    latest,
    history,
    status,
    error,
    messageCount,
    reconnect,
    clearHistory,
    importHistory,
  }
}

function Login({ onLogin }) {
  const [username, setUsername] = useState('admin')
  const [password, setPassword] = useState('123456')
  const [error, setError] = useState('')

  const submit = (event) => {
    event.preventDefault()
    if (username.trim() && password.trim()) {
      localStorage.setItem('bearing-ui-login', '1')
      onLogin()
      return
    }
    setError('请输入账号和密码')
  }

  return (
    <main className="login-shell">
      <section className="login-card">
        <div className="brand-mark"><Zap size={30} /></div>
        <p className="eyebrow">Industrial AI Diagnosis Console</p>
        <h1>轴承故障智能诊断系统</h1>
        <p className="muted">实时接收后端 WebSocket 数据；无演示数据、无随机诊断。</p>
        <form onSubmit={submit} className="login-form">
          <label>
            用户名
            <input value={username} onChange={(e) => setUsername(e.target.value)} placeholder="admin" />
          </label>
          <label>
            密码
            <input type="password" value={password} onChange={(e) => setPassword(e.target.value)} placeholder="123456" />
          </label>
          {error && <div className="inline-error">{error}</div>}
          <button type="submit" className="primary-button"><Lock size={16} />进入系统</button>
        </form>
      </section>
    </main>
  )
}

function App() {
  const [loggedIn, setLoggedIn] = useState(() => localStorage.getItem('bearing-ui-login') === '1')
  const [page, setPage] = useState('dashboard')
  const telemetry = useRealtimeTelemetry()

  if (!loggedIn) return <Login onLogin={() => setLoggedIn(true)} />

  const logout = () => {
    localStorage.removeItem('bearing-ui-login')
    setLoggedIn(false)
  }

  return (
    <main className="app-shell">
      <Sidebar page={page} setPage={setPage} logout={logout} />
      <section className="main-panel">
        <TopBar telemetry={telemetry} />
        {page === 'dashboard' ? <Dashboard telemetry={telemetry} /> : <DataManagement telemetry={telemetry} />}
      </section>
    </main>
  )
}

function Sidebar({ page, setPage, logout }) {
  return (
    <aside className="sidebar">
      <div className="side-logo">
        <div className="logo-box"><Activity size={24} /></div>
        <div>
          <strong>FaultGuard</strong>
          <span>Edge Monitor</span>
        </div>
      </div>
      <nav className="side-nav">
        <button className={page === 'dashboard' ? 'active' : ''} onClick={() => setPage('dashboard')}><BarChart3 size={18} />实时诊断</button>
        <button className={page === 'data' ? 'active' : ''} onClick={() => setPage('data')}><Database size={18} />数据管理</button>
      </nav>
      <div className="side-footer">
        <button onClick={logout}><LogOut size={16} />退出登录</button>
      </div>
    </aside>
  )
}

function TopBar({ telemetry }) {
  const [urlInput, setUrlInput] = useState(telemetry.wsUrl)

  useEffect(() => setUrlInput(telemetry.wsUrl), [telemetry.wsUrl])

  const saveUrl = () => {
    const next = urlInput.trim()
    if (next) telemetry.setWsUrl(next)
  }

  return (
    <header className="topbar">
      <div>
        <p className="eyebrow">Realtime Bearing Telemetry</p>
        <h2>真实后端数据接入控制台</h2>
      </div>
      <div className="connection-box">
        <StatusPill status={telemetry.status} />
        <div className="ws-editor">
          <input value={urlInput} onChange={(e) => setUrlInput(e.target.value)} />
          <button onClick={saveUrl}><Settings size={15} />保存</button>
          <button onClick={telemetry.reconnect}><RefreshCcw size={15} />重连</button>
        </div>
      </div>
    </header>
  )
}

function StatusPill({ status }) {
  const text = {
    connected: '已连接',
    connecting: '连接中',
    disconnected: '断开重连',
    error: '连接异常',
  }[status] || status

  return <span className={`status-pill ${status}`}><RadioTower size={15} />{text}</span>
}

function Dashboard({ telemetry }) {
  const { latest, history, error, messageCount } = telemetry

  return (
    <section className="dashboard">
      {error && <div className="warning-banner"><AlertTriangle size={17} />{error}。前端不会切换到演示数据，请检查后端和 MQTT 数据源。</div>}
      {!latest && <EmptyState />}
      {latest && (
        <>
          <MetricGrid latest={latest} messageCount={messageCount} history={history} />
          <div className="grid grid-2">
            <Panel title="实时时域波形与冲击高亮" icon={<Signal size={18} />}>
              <TimeWaveChart latest={latest} />
            </Panel>
            <Panel title="实时频域谱图与频域关注位置" icon={<Activity size={18} />}>
              <FrequencyChart latest={latest} />
            </Panel>
          </div>
          <div className="grid grid-2">
            <Panel title="10 类故障概率分布" icon={<BarChart3 size={18} />}>
              <ProbabilityChart latest={latest} />
            </Panel>
            <Panel title="诊断结论与改善意见" icon={<ShieldCheck size={18} />}>
              <DiagnosisAdvice latest={latest} />
            </Panel>
          </div>
          <div className="grid grid-2">
            <Panel title="fusion_ratio 时/频域偏向" icon={<Gauge size={18} />}>
              <FusionRatio latest={latest} />
            </Panel>
            <Panel title="诊断结果 t-SNE / 特征分布图" icon={<Zap size={18} />}>
              <TsneChart latest={latest} history={history} />
            </Panel>
          </div>
        </>
      )}
    </section>
  )
}

function EmptyState() {
  return (
    <div className="empty-state">
      <RadioTower size={42} />
      <h3>等待后端真实数据</h3>
      <p>请先启动 MQTT Broker、真实模型后端，然后让采集程序向 sensor/bearing/vibration 发布振动数据。</p>
      <code>默认前端连接：ws://localhost:8000/ws</code>
    </div>
  )
}

function Panel({ title, icon, children }) {
  return (
    <article className="panel">
      <div className="panel-title"><span>{icon}</span><h3>{title}</h3></div>
      {children}
    </article>
  )
}

function MetricGrid({ latest, messageCount, history }) {
  const isFault = latest.statusCode > 0
  const confidencePct = (latest.confidence * 100).toFixed(2)
  return (
    <div className="metric-grid">
      <MetricCard label="当前诊断" value={latest.statusText} sub={`类别 ${latest.statusCode}`} danger={isFault} />
      <MetricCard label="置信度" value={`${confidencePct}%`} sub="模型 softmax 最大概率" />
      <MetricCard label="诊断延迟" value={`${latest.inferenceMs.toFixed(2)} ms`} sub="后端模型推理耗时" />
      <MetricCard label="接收帧数" value={messageCount} sub={`历史缓存 ${history.length} 条`} />
      <MetricCard label="RMS" value={latest.rms.toFixed(4)} sub="振动有效值" />
      <MetricCard label="Kurtosis" value={latest.kurtosis.toFixed(4)} sub="峭度冲击指标" />
    </div>
  )
}

function MetricCard({ label, value, sub, danger }) {
  return (
    <div className={`metric-card ${danger ? 'danger' : ''}`}>
      <span>{label}</span>
      <strong>{value}</strong>
      <small>{sub}</small>
    </div>
  )
}

function TimeWaveChart({ latest }) {
  const data = useMemo(() => {
    const wave = latest.timeWave
    const att = normalizeAttention(latest.timeAttention, wave.length)
    const threshold = getAttentionThreshold(att)
    const merged = wave.map((v, i) => ({
      index: i,
      value: v,
      attention: att[i] || 0,
      impact: att[i] >= threshold ? v : null,
    }))
    return downsample(merged, 320)
  }, [latest])

  const impactPoints = data.filter((d) => d.impact !== null)

  return (
    <div className="chart-box">
      <ResponsiveContainer width="100%" height={310}>
        <LineChart data={data} margin={{ top: 16, right: 18, bottom: 8, left: 0 }}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis dataKey="index" tick={{ fontSize: 11 }} />
          <YAxis tick={{ fontSize: 11 }} width={52} />
          <Tooltip formatter={(v, n) => [Number(v).toFixed(5), n === 'value' ? '振动值' : 'attention']} />
          <ReferenceLine y={0} strokeDasharray="4 4" />
          <Line type="monotone" dataKey="value" dot={false} strokeWidth={1.6} name="时域振动" />
          <Scatter data={impactPoints} dataKey="impact" name="疑似冲击点" />
        </LineChart>
      </ResponsiveContainer>
      <p className="chart-note">高亮点来自后端 time_attention 的高权重位置，用于定位故障发生时的瞬间冲击。</p>
    </div>
  )
}

function FrequencyChart({ latest }) {
  const data = useMemo(() => {
    const fx = latest.freqX
    const fy = latest.freqY
    const att = normalizeAttention(latest.freqAttention, fy.length)
    const threshold = getAttentionThreshold(att)
    const merged = fy.map((amp, i) => ({
      freq: fx[i] ?? i,
      amp,
      attention: att[i] || 0,
      focus: att[i] >= threshold ? amp : null,
    }))
    return downsample(merged, 320)
  }, [latest])

  const focusPoints = data.filter((d) => d.focus !== null)

  return (
    <div className="chart-box">
      <ResponsiveContainer width="100%" height={310}>
        <LineChart data={data} margin={{ top: 16, right: 18, bottom: 8, left: 0 }}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis dataKey="freq" tick={{ fontSize: 11 }} />
          <YAxis tick={{ fontSize: 11 }} width={56} />
          <Tooltip formatter={(v, n) => [Number(v).toFixed(5), n === 'amp' ? '幅值' : 'attention']} />
          <Line type="monotone" dataKey="amp" dot={false} strokeWidth={1.5} name="频谱幅值" />
          <Scatter data={focusPoints} dataKey="focus" name="频域关注点" />
        </LineChart>
      </ResponsiveContainer>
      <p className="chart-note">频域高亮点来自后端 freq_attention，用于查看模型关注的特征频带。</p>
    </div>
  )
}

function ProbabilityChart({ latest }) {
  const data = useMemo(() => {
    const probs = latest.allProbs.length ? latest.allProbs : Array(10).fill(0)
    return LABELS.map((name, index) => ({
      name,
      value: safeNumber(probs[index], 0) * 100,
      active: index === latest.statusCode,
    }))
  }, [latest])

  return (
    <div className="chart-box">
      <ResponsiveContainer width="100%" height={330}>
        <BarChart data={data} margin={{ top: 12, right: 14, bottom: 58, left: 0 }}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis dataKey="name" interval={0} angle={-28} textAnchor="end" tick={{ fontSize: 11 }} />
          <YAxis unit="%" tick={{ fontSize: 11 }} width={46} />
          <Tooltip formatter={(v) => [`${Number(v).toFixed(2)}%`, '概率']} />
          <Bar dataKey="value" radius={[8, 8, 0, 0]}>
            {data.map((entry, index) => <Cell key={index} className={entry.active ? 'bar-active' : 'bar-normal'} />)}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}

function DiagnosisAdvice({ latest }) {
  const advice = getAdvice(latest.statusCode, latest.confidence, latest.kurtosis)
  return (
    <div className="diagnosis-card">
      <div className={`diagnosis-badge ${latest.statusCode > 0 ? 'fault' : 'normal'}`}>
        {latest.statusCode > 0 ? <AlertTriangle size={20} /> : <ShieldCheck size={20} />}
        <div>
          <span>当前结论</span>
          <strong>{latest.statusText}</strong>
        </div>
      </div>
      <div className="advice-list">
        {advice.map((item, i) => (
          <div key={i} className="advice-item">
            <span>{String(i + 1).padStart(2, '0')}</span>
            <p>{item}</p>
          </div>
        ))}
      </div>
      <div className="window-info">
        <span>数据窗口：{latest.dataWindow?.[0] ?? '--'} ~ {latest.dataWindow?.[1] ?? '--'}</span>
        <span>更新时间：{formatTime(latest.timestampMs)}</span>
      </div>
    </div>
  )
}

function getAdvice(statusCode, confidence, kurtosis) {
  if (statusCode === 0) {
    return [
      '当前状态为正常，保持现有润滑、载荷和转速工况。',
      '建议继续在线监测 RMS、峭度和频谱峰值趋势，保留历史记录用于趋势评估。',
      '若后续置信度持续下降或峭度明显升高，应安排复检。',
    ]
  }

  const location = statusCode % 3 === 1 ? '内圈' : statusCode % 3 === 2 ? '滚动体' : '外圈'
  const severity = statusCode >= 7 ? '重度' : statusCode >= 4 ? '中度' : '轻度'
  const urgent = confidence > 0.8 || kurtosis > 5

  return [
    `模型判断为${location} ${severity}故障，建议优先检查该部位是否存在点蚀、剥落、裂纹或异常磨损。`,
    urgent ? '置信度或冲击指标较高，建议尽快停机点检，避免故障扩展。' : '建议安排计划性检修，并持续观察未来几个窗口的诊断一致性。',
    '检查润滑状态、轴承游隙、安装同轴度、负载波动与密封污染情况。',
    '保存当前窗口数据和频谱图，作为维修前后对比依据。',
  ]
}

function FusionRatio({ latest }) {
  const ratio = Math.max(0, Math.min(1, latest.fusionRatio))
  const timePct = ratio * 100
  const freqPct = (1 - ratio) * 100
  return (
    <div className="fusion-wrap">
      <div className="fusion-label-row">
        <span>频域偏向 {(freqPct).toFixed(1)}%</span>
        <strong>fusion_ratio = {ratio.toFixed(4)}</strong>
        <span>时域偏向 {(timePct).toFixed(1)}%</span>
      </div>
      <div className="fusion-axis">
        <div className="fusion-left" style={{ width: `${freqPct}%` }} />
        <div className="fusion-midline" />
        <div className="fusion-right" style={{ width: `${timePct}%` }} />
      </div>
      <div className="fusion-explain">
        <p>fusion_ratio 越接近 1，说明系统诊断更依赖时域冲击特征。</p>
        <p>fusion_ratio 越接近 0，说明系统诊断更依赖频域谱线特征。</p>
      </div>
    </div>
  )
}

function TsneChart({ latest, history }) {
  const points = useMemo(() => {
    if (latest.tsnePoints?.length) return latest.tsnePoints.map((p) => ({ ...p, current: false }))
    return buildFeatureProjection(history)
  }, [latest, history])

  const lastPoint = points.length ? [points[points.length - 1]] : []
  const hasBackendTsne = latest.tsnePoints?.length > 0

  return (
    <div className="chart-box">
      <ResponsiveContainer width="100%" height={300}>
        <ScatterChart margin={{ top: 16, right: 20, bottom: 14, left: 0 }}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis type="number" dataKey="x" name="x" tick={{ fontSize: 11 }} />
          <YAxis type="number" dataKey="y" name="y" tick={{ fontSize: 11 }} />
          <Tooltip cursor={{ strokeDasharray: '3 3' }} formatter={(v) => Number(v).toFixed(4)} />
          <Scatter data={points} name="历史特征点" />
          <Scatter data={lastPoint} name="当前窗口" />
        </ScatterChart>
      </ResponsiveContainer>
      <p className="chart-note">
        {hasBackendTsne
          ? '当前显示后端 visualization.tsne_points 返回的 t-SNE 点。'
          : '后端未返回 visualization.tsne_points，当前基于真实 latent_vector 历史生成二维特征投影；若需要严格 t-SNE，请在后端累计 latent_vector 后输出 visualization.tsne_points。'}
      </p>
    </div>
  )
}

function buildFeatureProjection(history) {
  const vectors = history.filter((item) => Array.isArray(item.latentVector) && item.latentVector.length)
  if (!vectors.length) return []
  return vectors.map((item, index) => {
    const v = item.latentVector
    const x = safeNumber(v[0], 0) + 0.35 * safeNumber(v[2], 0) - 0.2 * safeNumber(v[4], 0)
    const y = safeNumber(v[1], 0) - 0.25 * safeNumber(v[3], 0) + 0.15 * safeNumber(v[5], 0)
    return {
      x,
      y,
      label: item.statusCode,
      statusText: item.statusText,
      time: item.timestampMs,
      current: index === vectors.length - 1,
    }
  })
}

function DataManagement({ telemetry }) {
  const [filter, setFilter] = useState('all')
  const fileInput = useRef(null)

  const rows = useMemo(() => {
    return telemetry.history
      .filter((item) => filter === 'all' || String(item.statusCode) === filter)
      .slice()
      .reverse()
  }, [telemetry.history, filter])

  const exportJson = () => {
    const blob = new Blob([JSON.stringify(telemetry.history.map((i) => i.raw || i), null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `bearing-history-${Date.now()}.json`
    a.click()
    URL.revokeObjectURL(url)
  }

  const onImport = (event) => {
    const file = event.target.files?.[0]
    if (!file) return
    const reader = new FileReader()
    reader.onload = () => {
      try {
        const parsed = JSON.parse(reader.result)
        telemetry.importHistory(parsed)
      } catch (e) {
        alert(`导入失败：${e.message}`)
      }
    }
    reader.readAsText(file)
  }

  return (
    <section className="data-page">
      <Panel title="历史诊断数据管理" icon={<Database size={18} />}>
        <div className="data-toolbar">
          <select value={filter} onChange={(e) => setFilter(e.target.value)}>
            <option value="all">全部类别</option>
            {LABELS.map((label, index) => <option key={index} value={index}>{index} - {label}</option>)}
          </select>
          <button onClick={exportJson}>导出 JSON</button>
          <button onClick={() => fileInput.current?.click()}>导入 JSON</button>
          <button className="danger-btn" onClick={telemetry.clearHistory}>清空历史</button>
          <input ref={fileInput} type="file" accept="application/json" hidden onChange={onImport} />
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>时间</th>
                <th>窗口</th>
                <th>诊断结果</th>
                <th>置信度</th>
                <th>延迟</th>
                <th>fusion_ratio</th>
                <th>RMS</th>
                <th>Kurtosis</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((item, i) => (
                <tr key={`${item.timestampMs}-${i}`}>
                  <td>{formatTime(item.timestampMs)}</td>
                  <td>{item.dataWindow?.[0] ?? '--'}~{item.dataWindow?.[1] ?? '--'}</td>
                  <td>{item.statusText}</td>
                  <td>{(item.confidence * 100).toFixed(2)}%</td>
                  <td>{item.inferenceMs.toFixed(2)} ms</td>
                  <td>{item.fusionRatio.toFixed(4)}</td>
                  <td>{item.rms.toFixed(4)}</td>
                  <td>{item.kurtosis.toFixed(4)}</td>
                </tr>
              ))}
              {!rows.length && (
                <tr><td colSpan="8" className="empty-row">暂无历史数据</td></tr>
              )}
            </tbody>
          </table>
        </div>
      </Panel>
    </section>
  )
}

export default App
