import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { api } from '../api/client'
import ApprovalQueue, { PendingTrade } from '../components/ApprovalQueue'
import { format } from 'date-fns'
import { clsx } from 'clsx'
import { RefreshCw, ChevronDown, ChevronUp, AlertCircle } from 'lucide-react'

interface Trade {
  id: string
  ticker: string
  side: 'BUY' | 'SELL'
  shares: number
  price: number
  pnl?: number
  executed_at: string
  status: string
  explanation?: string
}

export default function Trades() {
  const [tab, setTab] = useState<'history' | 'pending'>('history')
  const [expandedId, setExpandedId] = useState<string | null>(null)
  const [page, setPage] = useState(0)
  const limit = 50

  const { data: tradesData, isLoading: histLoading, refetch: refetchHistory } = useQuery({
    queryKey: ['trades', page],
    queryFn: () => api.getTrades({ limit, offset: page * limit }).then((r) => r.data),
    enabled: tab === 'history',
  })

  const { data: pendingData, isLoading: pendingLoading, refetch: refetchPending } = useQuery({
    queryKey: ['pending-trades'],
    queryFn: () => api.getPendingTrades().then((r) => r.data),
    refetchInterval: 10_000,
  })

  const trades: Trade[] = tradesData?.trades ?? tradesData ?? []
  const pending: PendingTrade[] = pendingData?.trades ?? pendingData ?? []

  const pendingCount = pending.length

  return (
    <div className="p-6 max-w-screen-2xl mx-auto">
      <div className="flex items-center justify-between mb-6">
        <div>
          <h1 className="text-2xl font-bold text-gray-900">Trades</h1>
          <p className="text-sm text-gray-500 mt-0.5">Execution history and approval queue</p>
        </div>
        <button
          onClick={() => (tab === 'history' ? refetchHistory() : refetchPending())}
          className="btn-outline"
        >
          <RefreshCw size={14} />
          Refresh
        </button>
      </div>

      {/* Tabs */}
      <div className="flex gap-1 mb-4 p-1 bg-gray-100 rounded-lg w-fit">
        {(['history', 'pending'] as const).map((t) => (
          <button
            key={t}
            onClick={() => setTab(t)}
            className={clsx(
              'px-4 py-2 rounded-md text-sm font-medium transition-all',
              tab === t
                ? 'bg-white text-gray-900 shadow-sm'
                : 'text-gray-500 hover:text-gray-700'
            )}
          >
            {t === 'history' ? 'Trade History' : 'Pending Approval'}
            {t === 'pending' && pendingCount > 0 && (
              <span className="ml-2 badge bg-amber-100 text-amber-700 text-xs">
                {pendingCount}
              </span>
            )}
          </button>
        ))}
      </div>

      <div className="card">
        {tab === 'history' ? (
          histLoading ? (
            <div className="p-6 space-y-3">
              {Array.from({ length: 8 }).map((_, i) => <div key={i} className="skeleton h-10 rounded" />)}
            </div>
          ) : trades.length === 0 ? (
            <div className="py-12 text-center text-gray-400 text-sm">No trade history yet.</div>
          ) : (
            <>
              <div className="overflow-x-auto">
                <table className="w-full">
                  <thead className="bg-gray-50 border-b border-gray-200">
                    <tr>
                      <th className="table-th">Date</th>
                      <th className="table-th">Ticker</th>
                      <th className="table-th">Side</th>
                      <th className="table-th text-right">Shares</th>
                      <th className="table-th text-right">Price</th>
                      <th className="table-th text-right">Value</th>
                      <th className="table-th text-right">P&L</th>
                      <th className="table-th">Status</th>
                      <th className="table-th w-8" />
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-gray-50">
                    {trades.map((trade) => (
                      <>
                        <tr key={trade.id} className="table-tr">
                          <td className="table-td text-gray-500 text-xs">
                            {trade.executed_at
                              ? format(new Date(trade.executed_at), 'MMM d, yyyy h:mm a')
                              : '—'}
                          </td>
                          <td className="table-td">
                            <span className="font-semibold font-mono text-gray-900">{trade.ticker}</span>
                          </td>
                          <td className="table-td">
                            <span className={clsx('badge', trade.side === 'BUY' ? 'badge-green' : 'badge-red')}>
                              {trade.side}
                            </span>
                          </td>
                          <td className="table-td text-right font-mono">{trade.shares.toLocaleString()}</td>
                          <td className="table-td text-right font-mono">${trade.price?.toFixed(2)}</td>
                          <td className="table-td text-right font-mono">
                            ${(trade.shares * trade.price).toLocaleString('en-US', { minimumFractionDigits: 0 })}
                          </td>
                          <td className={clsx(
                            'table-td text-right font-mono font-medium',
                            trade.pnl === undefined || trade.pnl === null
                              ? 'text-gray-400'
                              : trade.pnl >= 0
                              ? 'text-emerald-600'
                              : 'text-red-500'
                          )}>
                            {trade.pnl !== undefined && trade.pnl !== null
                              ? `${trade.pnl >= 0 ? '+' : ''}$${trade.pnl.toFixed(2)}`
                              : '—'}
                          </td>
                          <td className="table-td">
                            <span className={clsx(
                              'badge',
                              trade.status === 'executed' ? 'badge-green' :
                              trade.status === 'rejected' ? 'badge-red' :
                              'badge-gray'
                            )}>
                              {trade.status}
                            </span>
                          </td>
                          <td className="table-td">
                            {trade.explanation && (
                              <button
                                onClick={() => setExpandedId(expandedId === trade.id ? null : trade.id)}
                                className="text-gray-400 hover:text-gray-600"
                              >
                                {expandedId === trade.id ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
                              </button>
                            )}
                          </td>
                        </tr>
                        {expandedId === trade.id && trade.explanation && (
                          <tr key={`${trade.id}-exp`} className="bg-blue-50">
                            <td colSpan={9} className="px-4 py-3">
                              <p className="text-sm text-gray-700 leading-relaxed">
                                <span className="font-semibold text-blue-700">AI Rationale: </span>
                                {trade.explanation}
                              </p>
                            </td>
                          </tr>
                        )}
                      </>
                    ))}
                  </tbody>
                </table>
              </div>

              {/* Pagination */}
              <div className="flex items-center justify-between px-4 py-3 border-t border-gray-100">
                <span className="text-sm text-gray-500">
                  Showing {page * limit + 1}–{Math.min((page + 1) * limit, (tradesData?.total ?? trades.length))} of {tradesData?.total ?? trades.length}
                </span>
                <div className="flex gap-2">
                  <button
                    disabled={page === 0}
                    onClick={() => setPage(p => p - 1)}
                    className="btn-outline disabled:opacity-40"
                  >
                    Previous
                  </button>
                  <button
                    disabled={trades.length < limit}
                    onClick={() => setPage(p => p + 1)}
                    className="btn-outline disabled:opacity-40"
                  >
                    Next
                  </button>
                </div>
              </div>
            </>
          )
        ) : (
          <div>
            {pendingCount > 0 && (
              <div className="flex items-center gap-2 p-4 bg-amber-50 border-b border-amber-100">
                <AlertCircle size={16} className="text-amber-500" />
                <span className="text-sm text-amber-700 font-medium">
                  {pendingCount} trade{pendingCount !== 1 ? 's' : ''} awaiting your approval
                </span>
              </div>
            )}
            {pendingLoading ? (
              <div className="p-6 space-y-3">
                {[1, 2].map(i => <div key={i} className="skeleton h-12 rounded" />)}
              </div>
            ) : (
              <ApprovalQueue trades={pending} compact={false} />
            )}
          </div>
        )}
      </div>
    </div>
  )
}
