import { useQuery } from '@tanstack/react-query'
import { api } from '../api/client'
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Cell,
  ResponsiveContainer,
} from 'recharts'
import { clsx } from 'clsx'
import { AlertTriangle, Shield, TrendingDown, Activity } from 'lucide-react'

interface GaugeCardProps {
  label: string
  value: number
  unit?: string
  max?: number
  thresholds?: [number, number] // [warn, danger]
  icon?: React.ReactNode
  description?: string
  invert?: boolean // lower is worse (drawdown)
}

function GaugeCard({ label, value, unit = '%', max = 100, thresholds = [5, 15], icon, description, invert = false }: GaugeCardProps) {
  const pct = Math.min(Math.abs(value) / max * 100, 100)
  const absVal = Math.abs(value)

  const severity = invert
    ? (absVal >= thresholds[1] ? 'danger' : absVal >= thresholds[0] ? 'warn' : 'safe')
    : (value >= thresholds[1] ? 'danger' : value >= thresholds[0] ? 'warn' : 'safe')

  const colors = {
    safe: { bar: 'bg-emerald-500', text: 'text-emerald-600', bg: 'bg-emerald-50' },
    warn: { bar: 'bg-amber-400', text: 'text-amber-600', bg: 'bg-amber-50' },
    danger: { bar: 'bg-red-500', text: 'text-red-600', bg: 'bg-red-50' },
  }[severity]

  return (
    <div className={clsx('card p-5', colors.bg)}>
      <div className="flex items-start justify-between mb-3">
        <div>
          <p className="text-xs font-semibold text-gray-500 uppercase tracking-wider">{label}</p>
          <p className={clsx('text-3xl font-bold mt-1', colors.text)}>
            {value.toFixed(2)}{unit}
          </p>
          {description && <p className="text-xs text-gray-500 mt-0.5">{description}</p>}
        </div>
        <div className={clsx('w-10 h-10 rounded-lg flex items-center justify-center', colors.text, 'bg-white/60')}>
          {icon}
        </div>
      </div>

      {/* Gauge bar */}
      <div className="mt-3">
        <div className="w-full bg-white/60 rounded-full h-2.5">
          <div
            className={clsx('h-2.5 rounded-full transition-all duration-700', colors.bar)}
            style={{ width: `${pct}%` }}
          />
        </div>
        <div className="flex justify-between text-xs text-gray-400 mt-1">
          <span>0{unit}</span>
          <span>{max}{unit}</span>
        </div>
      </div>
    </div>
  )
}

function StressTestTable({ tests }: { tests: Array<{ scenario: string; loss_pct: number }> }) {
  if (!tests || tests.length === 0) {
    return <div className="py-8 text-center text-gray-400 text-sm">No stress test data available</div>
  }

  return (
    <table className="w-full">
      <thead className="bg-gray-50 border-b border-gray-200">
        <tr>
          <th className="table-th">Scenario</th>
          <th className="table-th text-right">Estimated Loss</th>
          <th className="table-th text-right">Severity</th>
        </tr>
      </thead>
      <tbody className="divide-y divide-gray-50">
        {tests.map((t) => (
          <tr key={t.scenario} className="table-tr">
            <td className="table-td text-gray-900 font-medium">{t.scenario}</td>
            <td className={clsx(
              'table-td text-right font-mono font-semibold',
              Math.abs(t.loss_pct) > 20 ? 'text-red-600' : Math.abs(t.loss_pct) > 10 ? 'text-amber-600' : 'text-gray-700'
            )}>
              -{Math.abs(t.loss_pct).toFixed(2)}%
            </td>
            <td className="table-td text-right">
              <span className={clsx(
                'badge',
                Math.abs(t.loss_pct) > 20 ? 'badge-red' : Math.abs(t.loss_pct) > 10 ? 'badge-yellow' : 'badge-green'
              )}>
                {Math.abs(t.loss_pct) > 20 ? 'High' : Math.abs(t.loss_pct) > 10 ? 'Medium' : 'Low'}
              </span>
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

export default function Risk() {
  const { data: riskData, isLoading } = useQuery({
    queryKey: ['risk'],
    queryFn: () => api.getRiskMetrics().then((r) => r.data),
    refetchInterval: 60_000,
  })

  const { data: portfolioData } = useQuery({
    queryKey: ['portfolio'],
    queryFn: () => api.getPortfolio().then((r) => r.data),
    refetchInterval: 30_000,
  })

  const metrics = riskData ?? {}
  const positions: Array<{ ticker: string; weight_pct: number; sector?: string }> =
    portfolioData?.positions ?? []

  const top10 = [...positions]
    .sort((a, b) => b.weight_pct - a.weight_pct)
    .slice(0, 10)

  const sectorData: Array<{ name: string; value: number }> = portfolioData?.sector_allocation ?? []

  const stressTests: Array<{ scenario: string; loss_pct: number }> = metrics.stress_tests ?? []

  if (isLoading) {
    return (
      <div className="p-6">
        <h1 className="text-2xl font-bold text-gray-900 mb-6">Risk Management</h1>
        <div className="grid grid-cols-2 xl:grid-cols-4 gap-4 mb-6">
          {[1, 2, 3, 4].map(i => <div key={i} className="skeleton h-36 rounded-xl" />)}
        </div>
        <div className="skeleton h-64 rounded-xl" />
      </div>
    )
  }

  return (
    <div className="p-6 max-w-screen-2xl mx-auto">
      <div className="mb-6">
        <h1 className="text-2xl font-bold text-gray-900">Risk Management</h1>
        <p className="text-sm text-gray-500 mt-0.5">Portfolio risk metrics and stress scenarios</p>
      </div>

      {/* Gauge cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4 mb-6">
        <GaugeCard
          label="VaR 95%"
          value={metrics.var_95 ?? 0}
          unit="%"
          max={10}
          thresholds={[3, 6]}
          description="1-day 95% Value at Risk"
          icon={<AlertTriangle size={18} />}
          invert
        />
        <GaugeCard
          label="VaR 99%"
          value={metrics.var_99 ?? 0}
          unit="%"
          max={15}
          thresholds={[5, 10]}
          description="1-day 99% Value at Risk"
          icon={<Shield size={18} />}
          invert
        />
        <GaugeCard
          label="Current Drawdown"
          value={Math.abs(metrics.current_drawdown ?? 0)}
          unit="%"
          max={30}
          thresholds={[10, 20]}
          description="From high-water mark"
          icon={<TrendingDown size={18} />}
          invert
        />
        <GaugeCard
          label="Portfolio Beta"
          value={metrics.beta ?? 0}
          unit=""
          max={2}
          thresholds={[1.2, 1.5]}
          description="Vs S&P 500"
          icon={<Activity size={18} />}
        />
      </div>

      {/* Charts */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-4 mb-4">
        {/* Concentration */}
        <div className="card p-5">
          <h2 className="font-semibold text-gray-900 mb-4">Top 10 Holdings by Weight</h2>
          {top10.length === 0 ? (
            <div className="h-52 flex items-center justify-center text-gray-400 text-sm">No position data</div>
          ) : (
            <ResponsiveContainer width="100%" height={220}>
              <BarChart data={top10} layout="vertical" margin={{ left: 10, right: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" horizontal={false} />
                <XAxis type="number" tick={{ fontSize: 11, fill: '#9ca3af' }} tickFormatter={(v) => `${v.toFixed(0)}%`} />
                <YAxis type="category" dataKey="ticker" tick={{ fontSize: 11, fill: '#374151', fontWeight: 600 }} width={45} />
                <Tooltip
                  formatter={(val: number) => [`${val.toFixed(2)}%`, 'Weight']}
                  contentStyle={{ borderRadius: '8px', border: '1px solid #e5e7eb' }}
                />
                <Bar dataKey="weight_pct" radius={[0, 4, 4, 0]}>
                  {top10.map((_, i) => (
                    <Cell
                      key={i}
                      fill={i === 0 ? '#3b82f6' : i < 3 ? '#6366f1' : '#93c5fd'}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          )}
        </div>

        {/* Sector allocation bar */}
        <div className="card p-5">
          <h2 className="font-semibold text-gray-900 mb-4">Sector Allocation</h2>
          {sectorData.length === 0 ? (
            <div className="h-52 flex items-center justify-center text-gray-400 text-sm">No sector data</div>
          ) : (
            <ResponsiveContainer width="100%" height={220}>
              <BarChart data={sectorData} layout="vertical" margin={{ left: 20, right: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" horizontal={false} />
                <XAxis type="number" tick={{ fontSize: 11, fill: '#9ca3af' }} tickFormatter={(v) => `${v.toFixed(0)}%`} />
                <YAxis type="category" dataKey="name" tick={{ fontSize: 10, fill: '#374151' }} width={80} />
                <Tooltip
                  formatter={(val: number) => [`${val.toFixed(2)}%`, 'Allocation']}
                  contentStyle={{ borderRadius: '8px', border: '1px solid #e5e7eb' }}
                />
                <Bar dataKey="value" fill="#10b981" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          )}
        </div>
      </div>

      {/* Stress tests */}
      <div className="card">
        <div className="p-5 border-b border-gray-100">
          <h2 className="font-semibold text-gray-900">Stress Test Scenarios</h2>
          <p className="text-xs text-gray-500 mt-0.5">Estimated portfolio loss under historical stress scenarios</p>
        </div>
        <StressTestTable tests={stressTests} />
      </div>
    </div>
  )
}
