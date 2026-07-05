import { useState } from 'react'
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { api } from '../api/client'
import { clsx } from 'clsx'
import { Plus, Trash2, Search, BookMarked, Loader2 } from 'lucide-react'

interface WatchlistEntry {
  ticker: string
  current_price?: number
  change_pct?: number
  composite_score?: number
  recommendation?: string
  sector?: string
  added_at?: string
}

const REC_STYLES: Record<string, string> = {
  strong_buy: 'badge-dark-green',
  buy: 'badge-green',
  hold: 'badge-gray',
  sell: 'badge-red',
  strong_sell: 'badge-dark-red',
}

const REC_LABELS: Record<string, string> = {
  strong_buy: 'Strong Buy',
  buy: 'Buy',
  hold: 'Hold',
  sell: 'Sell',
  strong_sell: 'Strong Sell',
}

export default function Watchlist() {
  const [addInput, setAddInput] = useState('')
  const [search, setSearch] = useState('')
  const queryClient = useQueryClient()

  const { data, isLoading, error } = useQuery({
    queryKey: ['watchlist'],
    queryFn: () => api.getWatchlist().then((r) => r.data),
    refetchInterval: 30_000,
  })

  const addMutation = useMutation({
    mutationFn: (ticker: string) => api.addToWatchlist(ticker),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['watchlist'] })
      setAddInput('')
    },
  })

  const removeMutation = useMutation({
    mutationFn: (ticker: string) => api.removeFromWatchlist(ticker),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['watchlist'] })
    },
  })

  const watchlist: WatchlistEntry[] = data?.watchlist ?? data ?? []

  const filtered = watchlist.filter((w) =>
    w.ticker.toLowerCase().includes(search.toLowerCase()) ||
    (w.sector ?? '').toLowerCase().includes(search.toLowerCase())
  )

  function handleAdd(e: React.FormEvent) {
    e.preventDefault()
    const ticker = addInput.trim().toUpperCase()
    if (ticker && !watchlist.find((w) => w.ticker === ticker)) {
      addMutation.mutate(ticker)
    }
  }

  return (
    <div className="p-6 max-w-screen-2xl mx-auto">
      <div className="flex items-center justify-between mb-6">
        <div>
          <h1 className="text-2xl font-bold text-gray-900">Watchlist</h1>
          <p className="text-sm text-gray-500 mt-0.5">{watchlist.length} securities tracked</p>
        </div>
      </div>

      {/* Controls */}
      <div className="flex items-center gap-3 mb-4 flex-wrap">
        <form onSubmit={handleAdd} className="flex gap-2">
          <input
            type="text"
            value={addInput}
            onChange={(e) => setAddInput(e.target.value.toUpperCase())}
            placeholder="Add ticker (e.g. AAPL)"
            className="border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-300 w-44 font-mono uppercase"
            maxLength={10}
          />
          <button
            type="submit"
            disabled={!addInput.trim() || addMutation.isPending}
            className="btn-primary disabled:opacity-50"
          >
            {addMutation.isPending ? <Loader2 size={14} className="animate-spin" /> : <Plus size={14} />}
            Add
          </button>
        </form>

        <div className="relative">
          <Search size={14} className="absolute left-3 top-1/2 -translate-y-1/2 text-gray-400" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Filter..."
            className="pl-9 pr-4 py-2 border border-gray-200 rounded-lg text-sm focus:outline-none focus:ring-2 focus:ring-blue-300 w-44"
          />
        </div>
      </div>

      {addMutation.isError && (
        <div className="mb-4 p-3 bg-red-50 border border-red-200 rounded-lg text-red-600 text-sm">
          Failed to add ticker. It may not exist in the APEX universe.
        </div>
      )}

      <div className="card">
        {isLoading ? (
          <div className="p-6 space-y-3">
            {Array.from({ length: 6 }).map((_, i) => <div key={i} className="skeleton h-10 rounded" />)}
          </div>
        ) : error ? (
          <div className="p-12 text-center text-red-500 text-sm">Failed to load watchlist.</div>
        ) : filtered.length === 0 ? (
          <div className="py-16 flex flex-col items-center justify-center gap-3 text-center">
            <div className="w-14 h-14 bg-gray-100 rounded-full flex items-center justify-center">
              <BookMarked size={22} className="text-gray-400" />
            </div>
            {watchlist.length === 0 ? (
              <>
                <p className="text-gray-600 font-medium">Your watchlist is empty</p>
                <p className="text-sm text-gray-400">Add tickers above to track them here</p>
              </>
            ) : (
              <p className="text-gray-500">No results match "{search}"</p>
            )}
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full">
              <thead className="bg-gray-50 border-b border-gray-200">
                <tr>
                  <th className="table-th">Ticker</th>
                  <th className="table-th">Sector</th>
                  <th className="table-th text-right">Price</th>
                  <th className="table-th text-right">Change</th>
                  <th className="table-th text-right">APEX Score</th>
                  <th className="table-th">Recommendation</th>
                  <th className="table-th w-12" />
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-50">
                {filtered.map((entry) => (
                  <tr key={entry.ticker} className="table-tr">
                    <td className="table-td">
                      <span className="font-semibold font-mono text-gray-900">{entry.ticker}</span>
                    </td>
                    <td className="table-td text-gray-500">{entry.sector ?? '—'}</td>
                    <td className="table-td text-right font-mono">
                      {entry.current_price !== undefined
                        ? `$${entry.current_price.toFixed(2)}`
                        : '—'}
                    </td>
                    <td className={clsx(
                      'table-td text-right font-mono font-medium',
                      entry.change_pct === undefined ? 'text-gray-400' :
                      entry.change_pct >= 0 ? 'text-emerald-600' : 'text-red-500'
                    )}>
                      {entry.change_pct !== undefined
                        ? `${entry.change_pct >= 0 ? '+' : ''}${entry.change_pct.toFixed(2)}%`
                        : '—'}
                    </td>
                    <td className="table-td text-right">
                      {entry.composite_score !== undefined ? (
                        <span className={clsx(
                          'font-semibold font-mono',
                          entry.composite_score >= 70 ? 'text-emerald-600' :
                          entry.composite_score >= 40 ? 'text-yellow-600' : 'text-red-500'
                        )}>
                          {entry.composite_score.toFixed(1)}
                        </span>
                      ) : '—'}
                    </td>
                    <td className="table-td">
                      {entry.recommendation ? (
                        <span className={clsx('badge', REC_STYLES[entry.recommendation] ?? 'badge-gray')}>
                          {REC_LABELS[entry.recommendation] ?? entry.recommendation}
                        </span>
                      ) : '—'}
                    </td>
                    <td className="table-td">
                      <button
                        onClick={() => removeMutation.mutate(entry.ticker)}
                        disabled={removeMutation.isPending}
                        className="text-gray-300 hover:text-red-400 transition-colors disabled:opacity-50"
                        title="Remove from watchlist"
                      >
                        {removeMutation.isPending && removeMutation.variables === entry.ticker
                          ? <Loader2 size={14} className="animate-spin" />
                          : <Trash2 size={14} />
                        }
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  )
}
