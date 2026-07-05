import axios from 'axios'

const axiosInstance = axios.create({
  baseURL: '/api/v1',
  timeout: 30_000,
  headers: {
    'Content-Type': 'application/json',
  },
})

// Request interceptor
axiosInstance.interceptors.request.use(
  (config) => config,
  (error) => Promise.reject(error)
)

// Response interceptor
axiosInstance.interceptors.response.use(
  (response) => response,
  (error) => {
    if (error.response) {
      console.error('API Error:', error.response.status, error.response.data)
    } else if (error.request) {
      console.error('Network Error:', error.message)
    }
    return Promise.reject(error)
  }
)

export interface TradeParams {
  limit?: number
  offset?: number
  ticker?: string
  side?: string
  status?: string
}

export interface PerformanceParams {
  period?: string
}

export interface BacktestParams {
  start_date: string
  end_date: string
  initial_capital: number
  universe: string[]
  rebalance_frequency: string
  walk_forward?: boolean
}

export const api = {
  // Portfolio
  getPortfolio: () => axiosInstance.get('/portfolio'),

  // Scores / Research
  getScores: () => axiosInstance.get('/scores'),
  getTheses: () => axiosInstance.get('/research'),
  getThesis: (ticker: string) => axiosInstance.get(`/research/${ticker}`),

  // Trades
  getTrades: (params?: TradeParams) => axiosInstance.get('/trades', { params }),
  getPendingTrades: () => axiosInstance.get('/trades/pending'),
  approveTrade: (id: string) => axiosInstance.post(`/trades/${id}/approve`),
  rejectTrade: (id: string, reason: string) =>
    axiosInstance.post(`/trades/${id}/reject`, { reason }),

  // Performance
  getPerformance: (period?: string) =>
    axiosInstance.get('/performance', { params: { period } }),
  getDailyReturns: () => axiosInstance.get('/performance/daily'),

  // Risk
  getRiskMetrics: () => axiosInstance.get('/risk'),

  // System
  getSystemStatus: () => axiosInstance.get('/system/status'),
  runCycle: () => axiosInstance.post('/system/run-cycle'),
  haltSystem: () => axiosInstance.post('/system/halt'),

  // Backtest
  runBacktest: (params: BacktestParams) => axiosInstance.post('/backtest/run', params),
  getBacktests: () => axiosInstance.get('/backtest'),

  // Watchlist
  getWatchlist: () => axiosInstance.get('/watchlist'),
  addToWatchlist: (ticker: string) => axiosInstance.post('/watchlist', { ticker }),
  removeFromWatchlist: (ticker: string) => axiosInstance.delete(`/watchlist/${ticker}`),
}

export default axiosInstance
