import { useState } from 'react'
import { useMutation } from '@tanstack/react-query'
import { api, BacktestParams } from '../api/client'
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend,
  ResponsiveContainer,
} from 'recharts'
import { format, parseISO } from 'date-fns'
import { clsx } from 'clsx'
import { Play, Loader2, CheckCircle, AlertCircle } from 'lucide-react'

interface BacktestMetrics {
  total_return: number
  cagr: number
  sharpe: number
  sortino: number
  max_drawdown: number
  beta: number
  alpha: number
  win_rate: number
  total_trades: number
  avg_hold_days: number
}

interface BacktestResult {
  id: string
  equity_curve: Array<{ date: string; apex: number; spy: number }>
  metrics: BacktestMetrics
  status: string
  message?: string
}

const FREQ_OPTIONS = ['daily', 'weekly', 'monthly', 'quarterly']

export default function Backtest() {
  const [form, setForm] = useState({
    start_date: '2020-01-01',
    end_date: new Date().toISOString().slice(0, 10),
    initial_capital: 100000,
    universe: 'AAPL, MSFT, GOOGL, AMZN, NVDA, META, TSLA, JPM, BRK.B, JNJ',
    rebalance_frequency: 'monthly',
    walk_forward: false,
  })

  const [result, setResult] = useState<BacktestResult | null>(null)

  const runMutation = useMutation({
    mutationFn: (params: BacktestParams) => api.runBacktest(params).then((r) => r.data),
    onSuccess: (data) => setResult(data),
  })

  function handleSubmit(e: React.FormEvent) {
    e.preventDefault()
    runMutation.mutate({
      ...form,
      universe: form.universe.split(',').map((s) => s.trim()).filter(Boolean),
    })
  }

  const fmtPct = (v?: number) => v !== undefined ? `${v >= 0 ? '+' : ''}${v.toFixed(2)}%` : '—'
  const fmtNum = (v?: number, d = 2) => v !== undefined ? v.toFixed(d) : '—'

  return (
    <div className="p-6 max-w-screen-2xl mx-auto">
      <div className="mb-6">
        <h1 className="text-2xl font-bold text-gray-900">Backtest</h1>
        <p className="text-sm text-gray-500 mt-0.5">Test the APEX strategy on historical data</p>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
        {/* Form */}
        <div className="xl:col-span-1">
          <div className="card p-5">
            <h2 className="font-semibold text-gray-900 mb-4">Configuration</h2>
            <form onSubmit={handleSubmit} className="space-y-4">
              <div>
                <label className="block text-xs font-semibold text-gray-600 uppercase tracking-wide mb-1.5">
                  Start Date
                </label>
                <input
                  type="date"
                  value={form.start_date}
                  onChange={(e) => setForm({ ...form, start_date: e.target.value })}
                  className="w-full border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-300"
                />
              </div>

              <div>
                <label className="block text-xs font-semibold text-gray-600 uppercase tracking-wide mb-1.5">
                  End Date
                </label>
                <input
                  type="date"
                  value={form.end_date}
                  onChange={(e) => setForm({ ...form, end_date: e.target.value })}
                  className="w-full border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-300"
                />
              </div>

              <div>
                <label className="block text-xs font-semibold text-gray-600 uppercase tracking-wide mb-1.5">
                  Initial Capital
                </label>
                <div className="relative">
                  <span className="absolute left-3 top-1/2 -translate-y-1/2 text-gray-400 text-sm">$</span>
                  <input
                    type="number"
                    value={form.initial_capital}
                    onChange={(e) => setForm({ ...form, initial_capital: Number(e.target.value) })}
                    className="w-full border border-gray-200 rounded-lg pl-7 pr-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-300"
                    min={1000}
                    step={1000}
                  />
                </div>
              </div>

              <div>
                <label className="block text-xs font-semibold text-gray-600 uppercase tracking-wide mb-1.5">
                  Universe (comma-separated tickers)
                </label>
                <textarea
                  value={form.universe}
                  onChange={(e) => setForm({ ...form, universe: e.target.value })}
                  className="w-full border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-300 resize-none h-24 font-mono"
                  placeholder="AAPL, MSFT, GOOGL..."
                />
              </div>

              <div>
                <label className="block text-xs font-semibold text-gray-600 uppercase tracking-wide mb-1.5">
                  Rebalance Frequency
                </label>
                <select
                  value={form.rebalance_frequency}
                  onChange={(e) => setForm({ ...form, rebalance_frequency: e.target.value })}
                  className="w-full border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-300 bg-white capitalize"
                >
                  {FREQ_OPTIONS.map(f => (
                    <option key={f} value={f} className="capitalize">{f.charAt(0).toUpperCase() + f.slice(1)}</option>
                  ))}
                </select>
              </div>

              <label className="flex items-center gap-3 cursor-pointer group">
                <input
                  type="checkbox"
                  checked={form.walk_forward}
                  onChange={(e) => setForm({ ...form, walk_forward: e.target.checked })}
                  className="w-4 h-4 rounded border-gray-300 text-blue-600 focus:ring-blue-300"
                />
                <div>
                  <div className="text-sm font-medium text-gray-700">Walk-Forward Validation</div>
                  <div className="text-xs text-gray-400">Prevents look-ahead bias</div>
                </div>
              </label>

              <button
                type="submit"
                disabled={runMutation.isPending}
                className="w-full btn-primary justify-center py-2.5"
              >
                {runMutation.isPending ? (
                  <>
                    <Loader2 size={16} className="animate-spin" />
                    Running Backtest...
                  </>
                ) : (
                  <>
                    <Play size={16} />
                    Run Backtest
                  </>
                )}
              </button>

              {runMutation.isError && (
                <div className="flex items-center gap-2 p-3 bg-red-50 rounded-lg text-red-600 text-sm">
                  <AlertCircle size={15} />
                  Failed to run backtest. Check API connection.
                </div>
              )}
            </form>
          </div>
        </div>

        {/* Results */}
        <div className="xl:col-span-2">
          {runMutation.isPending ? (
            <div className="card p-12 flex flex-col items-center justify-center gap-4">
              <Loader2 size={32} className="animate-spin text-blue-500" />
              <p className="text-gray-600 font-medium">Running backtest simulation...</p>
              <p className="text-sm text-gray-400">This may take a few moments</p>
            </div>
          ) : result ? (
            <div className="space-y-4">
              {/* Success indicator */}
              <div className="flex items-center gap-2 text-emerald-600 text-sm font-medium">
                <CheckCircle size={16} />
                Backtest completed
              </div>

              {/* Equity curve */}
              <div className="card p-5">
                <h2 className="font-semibold text-gray-900 mb-4">Equity Curve</h2>
                {result.equity_curve && result.equity_curve.length > 0 ? (
                  <ResponsiveContainer width="100%" height={260}>
                    <LineChart data={result.equity_curve} margin={{ top: 5, right: 10, left: 0, bottom: 5 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" />
                      <XAxis
                        dataKey="date"
                        tick={{ fontSize: 11, fill: '#9ca3af' }}
                        tickFormatter={(val) => { try { return format(parseISO(val), 'MMM yy') } catch { return val } }}
                        minTickGap={40}
                      />
                      <YAxis
                        tick={{ fontSize: 11, fill: '#9ca3af' }}
                        tickFormatter={(val) => `$${(val / 1000).toFixed(0)}k`}
                      />
                      <Tooltip
                        formatter={(val: number, name: string) => [
                          `$${val.toLocaleString('en-US', { minimumFractionDigits: 0 })}`,
                          name === 'apex' ? 'APEX' : 'SPY'
                        ]}
                        contentStyle={{ borderRadius: '8px', border: '1px solid #e5e7eb' }}
                      />
                      <Legend formatter={(val) => val === 'apex' ? 'APEX Strategy' : 'SPY Buy & Hold'} />
                      <Line type="monotone" dataKey="apex" stroke="#3b82f6" strokeWidth={2} dot={false} />
                      <Line type="monotone" dataKey="spy" stroke="#9ca3af" strokeWidth={1.5} strokeDasharray="4 4" dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                ) : (
                  <div className="h-52 flex items-center justify-center text-gray-400 text-sm">
                    No equity curve data in result
                  </div>
                )}
              </div>

              {/* Metrics table */}
              {result.metrics && (
                <div className="card overflow-hidden">
                  <div className="p-4 border-b border-gray-100">
                    <h2 className="font-semibold text-gray-900">Performance Metrics</h2>
                  </div>
                  <div className="grid grid-cols-2 sm:grid-cols-3 divide-x divide-y divide-gray-100">
                    {[
                      { label: 'Total Return', value: fmtPct(result.metrics.total_return), positive: result.metrics.total_return >= 0 },
                      { label: 'CAGR', value: fmtPct(result.metrics.cagr), positive: result.metrics.cagr >= 0 },
                      { label: 'Sharpe Ratio', value: fmtNum(result.metrics.sharpe), positive: result.metrics.sharpe >= 1 },
                      { label: 'Sortino Ratio', value: fmtNum(result.metrics.sortino), positive: result.metrics.sortino >= 1 },
                      { label: 'Max Drawdown', value: fmtPct(result.metrics.max_drawdown), positive: false },
                      { label: 'Beta', value: fmtNum(result.metrics.beta) },
                      { label: 'Alpha', value: fmtPct(result.metrics.alpha), positive: result.metrics.alpha >= 0 },
                      { label: 'Win Rate', value: result.metrics.win_rate !== undefined ? `${(result.metrics.win_rate * 100).toFixed(1)}%` : '—', positive: result.metrics.win_rate >= 0.5 },
                      { label: 'Total Trades', value: result.metrics.total_trades ?? '—' },
                    ].map(({ label, value, positive }) => (
                      <div key={label} className="p-4">
                        <div className="text-xs text-gray-500 font-medium uppercase tracking-wide">{label}</div>
                        <div className={clsx(
                          'text-xl font-bold mt-1',
                          positive === true ? 'text-emerald-600' : positive === false ? 'text-red-500' : 'text-gray-900'
                        )}>
                          {value}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          ) : (
            <div className="card p-12 flex flex-col items-center justify-center gap-3 text-center">
              <div className="w-14 h-14 bg-gray-100 rounded-full flex items-center justify-center">
                <Play size={24} className="text-gray-400 ml-1" />
              </div>
              <p className="text-gray-600 font-medium">Configure and run a backtest</p>
              <p className="text-sm text-gray-400 max-w-xs">
                Set your parameters on the left and click "Run Backtest" to simulate the APEX strategy on historical data.
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
