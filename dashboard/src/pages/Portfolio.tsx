import { useState, useMemo } from 'react'
import { useQuery } from '@tanstack/react-query'
import { api } from '../api/client'
import { ArrowUpDown, ArrowUp, ArrowDown, RefreshCw } from 'lucide-react'
import { clsx } from 'clsx'

interface Holding {
  ticker: string
  shares: number
  avg_cost: number
  current_price: number
  market_value: number
  weight_pct: number
  unrealized_pnl: number
  unrealized_pnl_pct: number
}

type SortKey = keyof Holding
type SortDir = 'asc' | 'desc'

function formatCurrency(val: number) {
  return val.toLocaleString('en-US', { style: 'currency', currency: 'USD', minimumFractionDigits: 2 })
}

function SortIcon({ column, sortKey, sortDir }: { column: SortKey; sortKey: SortKey; sortDir: SortDir }) {
  if (column !== sortKey) return <ArrowUpDown size={13} className="text-gray-300 ml-1" />
  return sortDir === 'asc'
    ? <ArrowUp size={13} className="text-blue-500 ml-1" />
    : <ArrowDown size={13} className="text-blue-500 ml-1" />
}

export default function Portfolio() {
  const [sortKey, setSortKey] = useState<SortKey>('market_value')
  const [sortDir, setSortDir] = useState<SortDir>('desc')

  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ['portfolio'],
    queryFn: () => api.getPortfolio().then((r) => r.data),
    refetchInterval: 30_000,
  })

  const holdings: Holding[] = data?.positions ?? []

  const sorted = useMemo(() => {
    return [...holdings].sort((a, b) => {
      const aVal = a[sortKey]
      const bVal = b[sortKey]
      if (typeof aVal === 'string' && typeof bVal === 'string') {
        return sortDir === 'asc' ? aVal.localeCompare(bVal) : bVal.localeCompare(aVal)
      }
      return sortDir === 'asc'
        ? (aVal as number) - (bVal as number)
        : (bVal as number) - (aVal as number)
    })
  }, [holdings, sortKey, sortDir])

  const totals = useMemo(() => ({
    market_value: holdings.reduce((s, h) => s + h.market_value, 0),
    unrealized_pnl: holdings.reduce((s, h) => s + h.unrealized_pnl, 0),
  }), [holdings])

  function toggleSort(key: SortKey) {
    if (sortKey === key) {
      setSortDir(d => d === 'asc' ? 'desc' : 'asc')
    } else {
      setSortKey(key)
      setSortDir('desc')
    }
  }

  const cols: { key: SortKey; label: string; align?: string }[] = [
    { key: 'ticker', label: 'Ticker' },
    { key: 'shares', label: 'Shares', align: 'right' },
    { key: 'avg_cost', label: 'Avg Cost', align: 'right' },
    { key: 'current_price', label: 'Current Price', align: 'right' },
    { key: 'market_value', label: 'Market Value', align: 'right' },
    { key: 'weight_pct', label: 'Weight %', align: 'right' },
    { key: 'unrealized_pnl', label: 'Unrealized P&L', align: 'right' },
    { key: 'unrealized_pnl_pct', label: 'P&L %', align: 'right' },
  ]

  return (
    <div className="p-6 max-w-screen-2xl mx-auto">
      <div className="flex items-center justify-between mb-6">
        <div>
          <h1 className="text-2xl font-bold text-gray-900">Portfolio</h1>
          <p className="text-sm text-gray-500 mt-0.5">
            {holdings.length} positions ·{' '}
            {formatCurrency(totals.market_value)} total value
          </p>
        </div>
        <button onClick={() => refetch()} className="btn-outline">
          <RefreshCw size={14} />
          Refresh
        </button>
      </div>

      <div className="card">
        {isLoading ? (
          <div className="p-6 space-y-3">
            {Array.from({ length: 8 }).map((_, i) => (
              <div key={i} className="skeleton h-10 rounded" />
            ))}
          </div>
        ) : error ? (
          <div className="p-12 text-center text-red-500 text-sm">
            Failed to load portfolio. Check API connection.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[900px]">
              <thead className="bg-gray-50 border-b border-gray-200">
                <tr>
                  {cols.map((col) => (
                    <th
                      key={col.key}
                      onClick={() => toggleSort(col.key)}
                      className={clsx('table-th', col.align === 'right' && 'text-right')}
                    >
                      <span className="inline-flex items-center gap-1">
                        {col.label}
                        <SortIcon column={col.key} sortKey={sortKey} sortDir={sortDir} />
                      </span>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-50">
                {sorted.map((h) => (
                  <tr key={h.ticker} className="table-tr">
                    <td className="table-td">
                      <span className="font-semibold text-gray-900 font-mono">{h.ticker}</span>
                    </td>
                    <td className="table-td text-right font-mono">{h.shares.toLocaleString()}</td>
                    <td className="table-td text-right font-mono">{formatCurrency(h.avg_cost)}</td>
                    <td className="table-td text-right font-mono">{formatCurrency(h.current_price)}</td>
                    <td className="table-td text-right font-mono font-medium">{formatCurrency(h.market_value)}</td>
                    <td className="table-td text-right">
                      <div className="flex items-center justify-end gap-2">
                        <div className="w-16 bg-gray-100 rounded-full h-1.5">
                          <div
                            className="bg-blue-500 h-1.5 rounded-full"
                            style={{ width: `${Math.min(h.weight_pct, 100)}%` }}
                          />
                        </div>
                        <span className="font-mono text-sm w-12 text-right">{h.weight_pct.toFixed(1)}%</span>
                      </div>
                    </td>
                    <td className={clsx(
                      'table-td text-right font-mono font-medium',
                      h.unrealized_pnl >= 0 ? 'text-emerald-600' : 'text-red-500'
                    )}>
                      {h.unrealized_pnl >= 0 ? '+' : ''}{formatCurrency(h.unrealized_pnl)}
                    </td>
                    <td className={clsx(
                      'table-td text-right font-mono font-medium',
                      h.unrealized_pnl_pct >= 0 ? 'text-emerald-600' : 'text-red-500'
                    )}>
                      {h.unrealized_pnl_pct >= 0 ? '+' : ''}{h.unrealized_pnl_pct.toFixed(2)}%
                    </td>
                  </tr>
                ))}
              </tbody>
              <tfoot className="bg-gray-50 border-t-2 border-gray-200">
                <tr>
                  <td className="table-td font-bold text-gray-900" colSpan={4}>TOTAL</td>
                  <td className="table-td text-right font-bold font-mono text-gray-900">
                    {formatCurrency(totals.market_value)}
                  </td>
                  <td className="table-td text-right font-bold font-mono">100.0%</td>
                  <td className={clsx(
                    'table-td text-right font-bold font-mono',
                    totals.unrealized_pnl >= 0 ? 'text-emerald-600' : 'text-red-500'
                  )}>
                    {totals.unrealized_pnl >= 0 ? '+' : ''}{formatCurrency(totals.unrealized_pnl)}
                  </td>
                  <td className="table-td" />
                </tr>
              </tfoot>
            </table>
          </div>
        )}
      </div>
    </div>
  )
}
