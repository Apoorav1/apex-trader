import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  PieChart,
  Pie,
  Cell,
  ResponsiveContainer,
} from 'recharts'
import { api } from '../api/client'
import StatCard from '../components/StatCard'
import ApprovalQueue, { PendingTrade } from '../components/ApprovalQueue'
import {
  DollarSign,
  Activity,
  TrendingDown,
  Layers,
  Play,
  Clock,
  AlertCircle,
  Loader2,
  RefreshCw,
} from 'lucide-react'
import { format } from 'date-fns'
const SECTOR_COLORS = [
  '#3b82f6', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6',
  '#06b6d4', '#f97316', '#84cc16', '#ec4899', '#6366f1',
]

function PageHeader({
  title,
  subtitle,
  actions,
}: {
  title: string
  subtitle?: string
  actions?: React.ReactNode
}) {
  return (
    <div className="flex items-center justify-between mb-6">
      <div>
        <h1 className="text-2xl font-bold text-gray-900">{title}</h1>
        {subtitle && <p className="text-sm text-gray-500 mt-0.5">{subtitle}</p>}
      </div>
      {actions && <div className="flex items-center gap-3">{actions}</div>}
    </div>
  )
}

export default function Overview() {
  const queryClient = useQueryClient()

  const { data: portfolio, isLoading: portfolioLoading } = useQuery({
    queryKey: ['portfolio'],
    queryFn: () => api.getPortfolio().then((r) => r.data),
    refetchInterval: 30_000,
  })

  const { data: performance, isLoading: perfLoading } = useQuery({
    queryKey: ['performance'],
    queryFn: () => api.getPerformance('90d').then((r) => r.data),
    refetchInterval: 60_000,
  })

  const { data: pendingTrades, isLoading: pendingLoading } = useQuery({
    queryKey: ['pending-trades'],
    queryFn: () => api.getPendingTrades().then((r) => r.data),
    refetchInterval: 10_000,
  })

  const { data: systemStatus } = useQuery({
    queryKey: ['system-status'],
    queryFn: () => api.getSystemStatus().then((r) => r.data),
    refetchInterval: 15_000,
  })

  const runCycleMutation = useMutation({
    mutationFn: () => api.runCycle(),
    onSuccess: () => {
      setTimeout(() => {
        queryClient.invalidateQueries({ queryKey: ['portfolio'] })
        queryClient.invalidateQueries({ queryKey: ['pending-trades'] })
        queryClient.invalidateQueries({ queryKey: ['system-status'] })
      }, 2000)
    },
  })

  const nav = portfolio?.nav ?? 0
  const navChange = portfolio?.nav_change_pct ?? 0
  const sharpe = portfolio?.sharpe_30d ?? 0
  const drawdown = portfolio?.current_drawdown_pct ?? 0
  const openPositions = portfolio?.positions?.length ?? 0

  const equityCurve: Array<{ date: string; apex: number; spy: number }> =
    performance?.equity_curve ?? []

  const sectorData: Array<{ name: string; value: number }> =
    portfolio?.sector_allocation ?? []

  const pending: PendingTrade[] = pendingTrades?.trades ?? pendingTrades ?? []

  const lastCycleTime = systemStatus?.last_cycle_at
    ? format(new Date(systemStatus.last_cycle_at), 'MMM d, h:mm a')
    : 'Never'

  return (
    <div className="p-6 max-w-screen-2xl mx-auto">
      <PageHeader
        title="APEX Overview"
        subtitle="Autonomous Portfolio Intelligence System"
        actions={
          <div className="flex items-center gap-3">
            <div className="flex items-center gap-2 text-sm text-gray-500">
              <Clock size={14} />
              <span>Last cycle: {lastCycleTime}</span>
            </div>
            <button
              onClick={() => runCycleMutation.mutate()}
              disabled={runCycleMutation.isPending}
              className="btn-primary"
            >
              {runCycleMutation.isPending ? (
                <Loader2 size={15} className="animate-spin" />
              ) : (
                <Play size={15} />
              )}
              Run Cycle Now
            </button>
          </div>
        }
      />

      {/* Stat cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4 mb-6">
        <StatCard
          title="Net Asset Value"
          value={`$${nav.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`}
          change={`${navChange >= 0 ? '+' : ''}${navChange.toFixed(2)}% today`}
          changePositive={navChange >= 0}
          icon={<DollarSign size={20} />}
          loading={portfolioLoading}
        />
        <StatCard
          title="Sharpe Ratio (30d)"
          value={sharpe.toFixed(2)}
          subtitle="Rolling 30-day risk-adjusted return"
          icon={<Activity size={20} />}
          changePositive={sharpe >= 1 ? true : sharpe >= 0 ? undefined : false}
          loading={portfolioLoading}
        />
        <StatCard
          title="Current Drawdown"
          value={`${drawdown.toFixed(2)}%`}
          subtitle="From high-water mark"
          change={drawdown < 0 ? `${Math.abs(drawdown).toFixed(2)}% below HWM` : 'At high-water mark'}
          changePositive={drawdown >= 0}
          icon={<TrendingDown size={20} />}
          loading={portfolioLoading}
        />
        <StatCard
          title="Open Positions"
          value={openPositions}
          subtitle="Active holdings"
          icon={<Layers size={20} />}
          loading={portfolioLoading}
        />
      </div>

      {/* Charts row */}
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-4 mb-6">
        {/* NAV Chart */}
        <div className="xl:col-span-2 card p-5">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h2 className="font-semibold text-gray-900">NAV vs SPY (90 Days)</h2>
              <p className="text-xs text-gray-500 mt-0.5">Normalized to starting value</p>
            </div>
            <button
              onClick={() => queryClient.invalidateQueries({ queryKey: ['performance'] })}
              className="btn-ghost p-2 rounded-lg"
            >
              <RefreshCw size={14} />
            </button>
          </div>

          {perfLoading ? (
            <div className="h-52 skeleton rounded-lg" />
          ) : equityCurve.length === 0 ? (
            <div className="h-52 flex items-center justify-center text-gray-400 text-sm">
              No performance data available
            </div>
          ) : (
            <ResponsiveContainer width="100%" height={220}>
              <LineChart data={equityCurve} margin={{ top: 5, right: 10, left: 0, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" />
                <XAxis
                  dataKey="date"
                  tick={{ fontSize: 11, fill: '#9ca3af' }}
                  tickFormatter={(val) => {
                    try { return format(new Date(val), 'MMM d') } catch { return val }
                  }}
                />
                <YAxis
                  tick={{ fontSize: 11, fill: '#9ca3af' }}
                  tickFormatter={(val) => `${val.toFixed(0)}%`}
                />
                <Tooltip
                  formatter={(val: number, name: string) => [
                    `${val.toFixed(2)}%`,
                    name === 'apex' ? 'APEX' : 'SPY',
                  ]}
                  labelFormatter={(label) => {
                    try { return format(new Date(label), 'MMM d, yyyy') } catch { return label }
                  }}
                  contentStyle={{ borderRadius: '8px', border: '1px solid #e5e7eb' }}
                />
                <Legend
                  formatter={(val) => val === 'apex' ? 'APEX' : 'SPY Benchmark'}
                />
                <Line
                  type="monotone"
                  dataKey="apex"
                  stroke="#3b82f6"
                  strokeWidth={2}
                  dot={false}
                  activeDot={{ r: 4 }}
                />
                <Line
                  type="monotone"
                  dataKey="spy"
                  stroke="#9ca3af"
                  strokeWidth={1.5}
                  strokeDasharray="4 4"
                  dot={false}
                />
              </LineChart>
            </ResponsiveContainer>
          )}
        </div>

        {/* Sector Pie */}
        <div className="card p-5">
          <h2 className="font-semibold text-gray-900 mb-4">Sector Allocation</h2>
          {portfolioLoading ? (
            <div className="h-52 skeleton rounded-lg" />
          ) : sectorData.length === 0 ? (
            <div className="h-52 flex items-center justify-center text-gray-400 text-sm">
              No allocation data
            </div>
          ) : (
            <div>
              <ResponsiveContainer width="100%" height={160}>
                <PieChart>
                  <Pie
                    data={sectorData}
                    cx="50%"
                    cy="50%"
                    innerRadius={45}
                    outerRadius={70}
                    paddingAngle={2}
                    dataKey="value"
                  >
                    {sectorData.map((_, i) => (
                      <Cell key={i} fill={SECTOR_COLORS[i % SECTOR_COLORS.length]} />
                    ))}
                  </Pie>
                  <Tooltip
                    formatter={(val: number, name: string) => [`${val.toFixed(1)}%`, name]}
                    contentStyle={{ borderRadius: '8px', border: '1px solid #e5e7eb' }}
                  />
                </PieChart>
              </ResponsiveContainer>
              <div className="space-y-1.5 mt-3">
                {sectorData.slice(0, 6).map((sector, i) => (
                  <div key={sector.name} className="flex items-center justify-between text-xs">
                    <div className="flex items-center gap-2">
                      <div
                        className="w-2.5 h-2.5 rounded-full flex-shrink-0"
                        style={{ backgroundColor: SECTOR_COLORS[i % SECTOR_COLORS.length] }}
                      />
                      <span className="text-gray-600 truncate">{sector.name}</span>
                    </div>
                    <span className="font-medium text-gray-900">{sector.value.toFixed(1)}%</span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Pending Approvals */}
      <div className="card">
        <div className="flex items-center justify-between p-5 border-b border-gray-100">
          <div className="flex items-center gap-3">
            <h2 className="font-semibold text-gray-900">Pending Approvals</h2>
            {!pendingLoading && pending.length > 0 && (
              <span className="badge bg-amber-100 text-amber-700">
                <AlertCircle size={11} className="mr-1" />
                {pending.length} awaiting
              </span>
            )}
          </div>
          <button
            onClick={() => queryClient.invalidateQueries({ queryKey: ['pending-trades'] })}
            className="btn-ghost p-2 rounded-lg text-gray-400 hover:text-gray-600"
          >
            <RefreshCw size={14} />
          </button>
        </div>

        {pendingLoading ? (
          <div className="p-6 space-y-3">
            {[1, 2].map((i) => (
              <div key={i} className="skeleton h-12 rounded-lg" />
            ))}
          </div>
        ) : (
          <ApprovalQueue trades={pending} />
        )}
      </div>
    </div>
  )
}
