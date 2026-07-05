import { useState } from 'react'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { api } from '../api/client'
import { Check, X, AlertTriangle, Loader2, ChevronDown, ChevronUp } from 'lucide-react'
import { clsx } from 'clsx'

export interface PendingTrade {
  id: string
  ticker: string
  side: 'BUY' | 'SELL'
  shares: number
  price: number
  composite_score?: number
  explanation?: string
  estimated_value?: number
  created_at?: string
}

interface ApprovalQueueProps {
  trades: PendingTrade[]
  compact?: boolean
}

interface ConfirmState {
  tradeId: string
  action: 'approve' | 'reject'
  ticker: string
}

function RejectModal({
  onConfirm,
  onCancel,
  ticker,
}: {
  onConfirm: (reason: string) => void
  onCancel: () => void
  ticker: string
}) {
  const [reason, setReason] = useState('')

  return (
    <div className="fixed inset-0 bg-black/50 flex items-center justify-center z-50 p-4">
      <div className="bg-white rounded-xl shadow-xl max-w-md w-full p-6">
        <div className="flex items-center gap-3 mb-4">
          <div className="w-10 h-10 bg-red-100 rounded-full flex items-center justify-center">
            <X size={20} className="text-red-600" />
          </div>
          <div>
            <h3 className="font-semibold text-gray-900">Reject Trade</h3>
            <p className="text-sm text-gray-500">Rejecting order for {ticker}</p>
          </div>
        </div>
        <textarea
          value={reason}
          onChange={(e) => setReason(e.target.value)}
          placeholder="Reason for rejection (optional)..."
          className="w-full border border-gray-200 rounded-lg p-3 text-sm resize-none h-24 focus:outline-none focus:ring-2 focus:ring-red-300"
        />
        <div className="flex gap-3 mt-4 justify-end">
          <button onClick={onCancel} className="btn-outline">
            Cancel
          </button>
          <button
            onClick={() => onConfirm(reason)}
            className="btn-danger"
          >
            Reject Trade
          </button>
        </div>
      </div>
    </div>
  )
}

function ApproveModal({
  onConfirm,
  onCancel,
  trade,
}: {
  onConfirm: () => void
  onCancel: () => void
  trade: PendingTrade
}) {
  return (
    <div className="fixed inset-0 bg-black/50 flex items-center justify-center z-50 p-4">
      <div className="bg-white rounded-xl shadow-xl max-w-md w-full p-6">
        <div className="flex items-center gap-3 mb-4">
          <div className="w-10 h-10 bg-emerald-100 rounded-full flex items-center justify-center">
            <Check size={20} className="text-emerald-600" />
          </div>
          <div>
            <h3 className="font-semibold text-gray-900">Confirm Approval</h3>
            <p className="text-sm text-gray-500">This will execute the trade</p>
          </div>
        </div>

        <div className="bg-gray-50 rounded-lg p-4 space-y-2 mb-4">
          <div className="flex justify-between text-sm">
            <span className="text-gray-500">Ticker</span>
            <span className="font-semibold text-gray-900">{trade.ticker}</span>
          </div>
          <div className="flex justify-between text-sm">
            <span className="text-gray-500">Side</span>
            <span
              className={clsx(
                'font-semibold',
                trade.side === 'BUY' ? 'text-emerald-600' : 'text-red-500'
              )}
            >
              {trade.side}
            </span>
          </div>
          <div className="flex justify-between text-sm">
            <span className="text-gray-500">Shares</span>
            <span className="font-semibold">{trade.shares.toLocaleString()}</span>
          </div>
          <div className="flex justify-between text-sm">
            <span className="text-gray-500">Price</span>
            <span className="font-semibold">${trade.price?.toFixed(2)}</span>
          </div>
          {trade.estimated_value && (
            <div className="flex justify-between text-sm border-t border-gray-200 pt-2 mt-2">
              <span className="text-gray-500">Est. Value</span>
              <span className="font-semibold">
                ${trade.estimated_value.toLocaleString('en-US', { minimumFractionDigits: 2 })}
              </span>
            </div>
          )}
        </div>

        <div className="flex items-start gap-2 text-xs text-amber-600 bg-amber-50 rounded-lg p-3 mb-4">
          <AlertTriangle size={14} className="flex-shrink-0 mt-0.5" />
          <span>This action will place a real market order. Confirm only if intended.</span>
        </div>

        <div className="flex gap-3 justify-end">
          <button onClick={onCancel} className="btn-outline">
            Cancel
          </button>
          <button onClick={onConfirm} className="btn-success">
            <Check size={15} />
            Approve Trade
          </button>
        </div>
      </div>
    </div>
  )
}

export default function ApprovalQueue({ trades, compact = false }: ApprovalQueueProps) {
  const queryClient = useQueryClient()
  const [confirmState, setConfirmState] = useState<ConfirmState | null>(null)
  const [expandedId, setExpandedId] = useState<string | null>(null)

  const approveMutation = useMutation({
    mutationFn: (id: string) => api.approveTrade(id),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['pending-trades'] })
      queryClient.invalidateQueries({ queryKey: ['trades'] })
      setConfirmState(null)
    },
  })

  const rejectMutation = useMutation({
    mutationFn: ({ id, reason }: { id: string; reason: string }) =>
      api.rejectTrade(id, reason),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['pending-trades'] })
      queryClient.invalidateQueries({ queryKey: ['trades'] })
      setConfirmState(null)
    },
  })

  const isLoading = approveMutation.isPending || rejectMutation.isPending

  if (trades.length === 0) {
    return (
      <div className="flex items-center justify-center py-8 text-gray-400 text-sm">
        <div className="text-center">
          <Check size={24} className="mx-auto mb-2 text-gray-300" />
          <p>No pending approvals</p>
        </div>
      </div>
    )
  }

  return (
    <>
      {/* Modals */}
      {confirmState?.action === 'approve' && (
        <ApproveModal
          trade={trades.find((t) => t.id === confirmState.tradeId)!}
          onConfirm={() => approveMutation.mutate(confirmState.tradeId)}
          onCancel={() => setConfirmState(null)}
        />
      )}
      {confirmState?.action === 'reject' && (
        <RejectModal
          ticker={confirmState.ticker}
          onConfirm={(reason) =>
            rejectMutation.mutate({ id: confirmState.tradeId, reason })
          }
          onCancel={() => setConfirmState(null)}
        />
      )}

      <div className="overflow-x-auto">
        <table className="w-full">
          <thead className="bg-gray-50 border-b border-gray-200">
            <tr>
              <th className="table-th">Ticker</th>
              <th className="table-th">Side</th>
              <th className="table-th text-right">Shares</th>
              <th className="table-th text-right">Price</th>
              <th className="table-th text-right">Est. Value</th>
              {!compact && <th className="table-th text-right">Score</th>}
              <th className="table-th text-center">Actions</th>
              {!compact && <th className="table-th w-8" />}
            </tr>
          </thead>
          <tbody className="divide-y divide-gray-100">
            {trades.map((trade) => (
              <>
                <tr key={trade.id} className="table-tr">
                  <td className="table-td">
                    <span className="font-semibold text-gray-900 font-mono">
                      {trade.ticker}
                    </span>
                  </td>
                  <td className="table-td">
                    <span
                      className={clsx(
                        'badge',
                        trade.side === 'BUY' ? 'badge-green' : 'badge-red'
                      )}
                    >
                      {trade.side}
                    </span>
                  </td>
                  <td className="table-td text-right font-mono">
                    {trade.shares.toLocaleString()}
                  </td>
                  <td className="table-td text-right font-mono">
                    ${trade.price?.toFixed(2)}
                  </td>
                  <td className="table-td text-right font-mono">
                    {trade.estimated_value
                      ? `$${trade.estimated_value.toLocaleString('en-US', {
                          minimumFractionDigits: 0,
                          maximumFractionDigits: 0,
                        })}`
                      : '—'}
                  </td>
                  {!compact && (
                    <td className="table-td text-right">
                      {trade.composite_score !== undefined ? (
                        <span
                          className={clsx(
                            'font-semibold font-mono',
                            trade.composite_score >= 70
                              ? 'text-emerald-600'
                              : trade.composite_score >= 40
                              ? 'text-yellow-600'
                              : 'text-red-500'
                          )}
                        >
                          {trade.composite_score.toFixed(1)}
                        </span>
                      ) : (
                        '—'
                      )}
                    </td>
                  )}
                  <td className="table-td">
                    <div className="flex items-center justify-center gap-2">
                      <button
                        onClick={() =>
                          setConfirmState({
                            tradeId: trade.id,
                            action: 'approve',
                            ticker: trade.ticker,
                          })
                        }
                        disabled={isLoading}
                        className="inline-flex items-center gap-1.5 px-3 py-1.5 bg-emerald-600 text-white rounded-lg text-xs font-medium hover:bg-emerald-700 disabled:opacity-50 transition-colors"
                      >
                        {approveMutation.isPending && approveMutation.variables === trade.id ? (
                          <Loader2 size={12} className="animate-spin" />
                        ) : (
                          <Check size={12} />
                        )}
                        Approve
                      </button>
                      <button
                        onClick={() =>
                          setConfirmState({
                            tradeId: trade.id,
                            action: 'reject',
                            ticker: trade.ticker,
                          })
                        }
                        disabled={isLoading}
                        className="inline-flex items-center gap-1.5 px-3 py-1.5 bg-red-600 text-white rounded-lg text-xs font-medium hover:bg-red-700 disabled:opacity-50 transition-colors"
                      >
                        <X size={12} />
                        Reject
                      </button>
                    </div>
                  </td>
                  {!compact && (
                    <td className="table-td">
                      {trade.explanation && (
                        <button
                          onClick={() =>
                            setExpandedId(expandedId === trade.id ? null : trade.id)
                          }
                          className="text-gray-400 hover:text-gray-600 transition-colors"
                        >
                          {expandedId === trade.id ? (
                            <ChevronUp size={16} />
                          ) : (
                            <ChevronDown size={16} />
                          )}
                        </button>
                      )}
                    </td>
                  )}
                </tr>
                {!compact && expandedId === trade.id && trade.explanation && (
                  <tr key={`${trade.id}-exp`} className="bg-blue-50">
                    <td colSpan={8} className="px-4 py-3">
                      <div className="text-sm text-gray-700 leading-relaxed">
                        <span className="font-semibold text-blue-700">AI Rationale: </span>
                        {trade.explanation}
                      </div>
                    </td>
                  </tr>
                )}
              </>
            ))}
          </tbody>
        </table>
      </div>
    </>
  )
}
