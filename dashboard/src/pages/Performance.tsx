import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { api } from '../api/client'
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend,
  ResponsiveContainer, ReferenceLine,
} from 'recharts'
import { format, parseISO } from 'date-fns'
import { clsx } from 'clsx'

const PERIOD_OPTIONS = [
  { value: '1m', label: '1M' },
  { value: '3m', label: '3M' },
  { value: '6m', label: '6M' },
  { value: '1y', label: '1Y' },
  { value: 'ytd', label: 'YTD' },
  { value: 'all', label: 'All' },
]

interface MetricCardProps {
  label: string
  value: string | number
  sub?: string
  positive?: boolean
}

function MetricCard({ label, value, sub, positive }: MetricCardProps) {
  return (
    <div className="card p-4">
      <div className="text-xs font-semibold text-gray-500 uppercase tracking-wider mb-1">{label}</div>
      <div className={clsx(
        'text-xl font-bold',
        positive === true ? 'text-emerald-600' : positive === false ? 'text-red-500' : 'text-gray-900'
      )}>
        {value}
      </div>
      {sub && <div className="text-xs text-gray-400 mt-0.5">{sub}</div>}
    </div>
  )
}

function MonthlyHeatmap({ data }: { data: Record<string, number> }) {
  if (!data || Object.keys(data).length === 0) {
    return (
      <div className="h-32 flex items-center justify-center text-gray-400 text-sm">
        No monthly return data available
      </div>
    )
  }

  // Group by year
  const months = Object.entries(data).sort(([a], [b]) => a.localeCompare(b))
  const years = [...new Set(months.map(([k]) => k.substring(0, 4)))]

  const monthNames = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

  const maxAbsRet = Math.max(...Object.values(data).map(Math.abs), 0.01)

  function cellColor(ret: number): string {
    const intensity = Math.min(Math.abs(ret) / maxAbsRet, 1)
    if (ret > 0) return `rgba(16, 185, 129, ${0.15 + intensity * 0.7})`
    if (ret < 0) return `rgba(239, 68, 68, ${0.15 + intensity * 0.7})`
    return 'rgba(156, 163, 175, 0.2)'
  }

  return (
    <div className="overflow-x-auto">
      <table className="min-w-full text-xs">
        <thead>
          <tr>
            <th className="w-12 py-2 text-gray-500 font-medium text-left pl-2">Year</th>
            {monthNames.map(m => (
              <th key={m} className="w-14 py-2 text-center text-gray-500 font-medium">{m}</th>
            ))}
            <th className="w-16 py-2 text-center text-gray-500 font-medium">YTD</th>
          </tr>
        </thead>
        <tbody>
          {years.map(year => {
            const ytd = months
              .filter(([k]) => k.startsWith(year))
              .reduce((acc, [, v]) => (1 + acc) * (1 + v / 100) - 1, 0) * 100

            return (
              <tr key={year}>
                <td className="py-1 pl-2 font-semibold text-gray-700">{year}</td>
                {monthNames.map((_, mi) => {
                  const key = `${year}-${String(mi + 1).padStart(2, '0')}`
                  const ret = data[key]
                  return (
                    <td key={mi} className="py-1 px-0.5">
                      <div
                        className="mx-auto w-12 h-9 rounded flex items-center justify-center font-mono text-[11px] font-medium"
                        style={{
                          backgroundColor: ret !== undefined ? cellColor(ret) : 'transparent',
                          color: ret !== undefined ? (Math.abs(ret) > maxAbsRet * 0.4 && ret !== 0 ? 'white' : '#374151') : '#d1d5db',
                        }}
                        title={ret !== undefined ? `${ret.toFixed(2)}%` : '—'}
                      >
                        {ret !== undefined ? `${ret >= 0 ? '+' : ''}${ret.toFixed(1)}` : '—'}
                      </div>
                    </td>
                  )
                })}
                <td className="py-1 px-0.5">
                  <div
                    className="mx-auto w-14 h-9 rounded flex items-center justify-center font-mono text-[11px] font-semibold border"
                    style={{
                      backgroundColor: cellColor(ytd),
                      borderColor: 'rgba(0,0,0,0.1)',
                      color: Math.abs(ytd) > maxAbsRet * 0.4 ? 'white' : '#374151',
                    }}
                  >
                    {ytd >= 0 ? '+' : ''}{ytd.toFixed(1)}
                  </div>
                </td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}

export default function Performance() {
  const [period, setPeriod] = useState('1y')

  const { data: perfData, isLoading } = useQuery({
    queryKey: ['performance', period],
    queryFn: () => api.getPerformance(period).then((r) => r.data),
    refetchInterval: 60_000,
  })

  const equityCurve = perfData?.equity_curve ?? []
  const metrics = perfData?.metrics ?? {}
  const monthlyReturns: Record<string, number> = perfData?.monthly_returns ?? {}

  const fmtPct = (v?: number) => v !== undefined ? `${v >= 0 ? '+' : ''}${v.toFixed(2)}%` : '—'
  const fmtNum = (v?: number, d = 2) => v !== undefined ? v.toFixed(d) : '—'

  return (
    <div className="p-6 max-w-screen-2xl mx-auto">
      <div className="flex items-center justify-between mb-6">
        <div>
          <h1 className="text-2xl font-bold text-gray-900">Performance</h1>
          <p className="text-sm text-gray-500 mt-0.5">Risk-adjusted returns vs benchmark</p>
        </div>
        <div className="flex gap-1 p-1 bg-gray-100 rounded-lg">
          {PERIOD_OPTIONS.map(({ value, label }) => (
            <button
              key={value}
              onClick={() => setPeriod(value)}
              className={clsx(
                'px-3 py-1.5 rounded text-sm font-medium transition-all',
                period === value ? 'bg-white text-gray-900 shadow-sm' : 'text-gray-500 hover:text-gray-700'
              )}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {/* Equity Curve */}
      <div className="card p-5 mb-4">
        <h2 className="font-semibold text-gray-900 mb-4">Equity Curve</h2>
        {isLoading ? (
          <div className="h-72 skeleton rounded-lg" />
        ) : equityCurve.length === 0 ? (
          <div className="h-72 flex items-center justify-center text-gray-400 text-sm">
            No equity curve data for this period
          </div>
        ) : (
          <ResponsiveContainer width="100%" height={280}>
            <LineChart data={equityCurve} margin={{ top: 5, right: 10, left: 0, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" />
              <XAxis
                dataKey="date"
                tick={{ fontSize: 11, fill: '#9ca3af' }}
                tickFormatter={(val) => {
                  try { return format(parseISO(val), 'MMM d') } catch { return val }
                }}
                minTickGap={40}
              />
              <YAxis
                tick={{ fontSize: 11, fill: '#9ca3af' }}
                tickFormatter={(val) => `${val.toFixed(0)}%`}
              />
              <ReferenceLine y={0} stroke="#e5e7eb" />
              <Tooltip
                formatter={(val: number, name: string) => [`${val.toFixed(2)}%`, name === 'apex' ? 'APEX' : 'SPY']}
                labelFormatter={(label) => { try { return format(parseISO(label), 'MMM d, yyyy') } catch { return label } }}
                contentStyle={{ borderRadius: '8px', border: '1px solid #e5e7eb' }}
              />
              <Legend formatter={(val) => val === 'apex' ? 'APEX' : 'SPY Benchmark'} />
              <Line type="monotone" dataKey="apex" stroke="#3b82f6" strokeWidth={2} dot={false} activeDot={{ r: 4 }} />
              <Line type="monotone" dataKey="spy" stroke="#9ca3af" strokeWidth={1.5} strokeDasharray="4 4" dot={false} />
            </LineChart>
          </ResponsiveContainer>
        )}
      </div>

      {/* Metrics Grid */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 mb-4">
        <MetricCard
          label="Total Return"
          value={fmtPct(metrics.total_return)}
          positive={metrics.total_return >= 0}
        />
        <MetricCard
          label="CAGR"
          value={fmtPct(metrics.cagr)}
          sub="Compound annual"
          positive={metrics.cagr >= 0}
        />
        <MetricCard
          label="Sharpe Ratio"
          value={fmtNum(metrics.sharpe)}
          sub="Risk-adjusted return"
          positive={metrics.sharpe >= 1}
        />
        <MetricCard
          label="Sortino Ratio"
          value={fmtNum(metrics.sortino)}
          sub="Downside-adjusted"
          positive={metrics.sortino >= 1}
        />
        <MetricCard
          label="Max Drawdown"
          value={fmtPct(metrics.max_drawdown)}
          positive={false}
        />
        <MetricCard
          label="Beta"
          value={fmtNum(metrics.beta)}
          sub="vs S&P 500"
        />
        <MetricCard
          label="Alpha (annual)"
          value={fmtPct(metrics.alpha)}
          positive={metrics.alpha >= 0}
        />
        <MetricCard
          label="Win Rate"
          value={metrics.win_rate !== undefined ? `${(metrics.win_rate * 100).toFixed(1)}%` : '—'}
          sub="Profitable trades"
          positive={metrics.win_rate >= 0.5}
        />
      </div>

      {/* Monthly Returns Heatmap */}
      <div className="card p-5">
        <h2 className="font-semibold text-gray-900 mb-4">Monthly Returns</h2>
        {isLoading ? (
          <div className="h-32 skeleton rounded-lg" />
        ) : (
          <MonthlyHeatmap data={monthlyReturns} />
        )}
      </div>
    </div>
  )
}
