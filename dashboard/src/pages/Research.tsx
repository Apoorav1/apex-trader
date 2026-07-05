import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { api } from '../api/client'
import { clsx } from 'clsx'
import { X, Search, ExternalLink, ChevronUp, ChevronDown } from 'lucide-react'

interface ScoreEntry {
  ticker: string
  composite_score: number
  valuation: number
  growth: number
  quality: number
  momentum: number
  sentiment: number
  recommendation: string
  confidence: number
}

interface Thesis {
  ticker: string
  thesis: string
  key_risks: string[]
  catalysts: string[]
  target_price?: number
  updated_at?: string
}

type SortKey = keyof ScoreEntry
type SortDir = 'asc' | 'desc'

const REC_STYLES: Record<string, string> = {
  strong_buy: 'badge-dark-green',
  buy: 'badge-green',
  hold: 'badge-gray',
  sell: 'badge-red',
  strong_sell: 'badge-dark-red',
}

const REC_LABELS: Record<string, string> = {
  strong_buy: 'STRONG BUY',
  buy: 'BUY',
  hold: 'HOLD',
  sell: 'SELL',
  strong_sell: 'STRONG SELL',
}

function ScoreBar({ value, max = 100 }: { value: number; max?: number }) {
  const pct = Math.min((value / max) * 100, 100)
  const color = value >= 70 ? 'bg-emerald-500' : value >= 40 ? 'bg-yellow-400' : 'bg-red-400'
  return (
    <div className="flex items-center gap-2">
      <div className="w-16 bg-gray-100 rounded-full h-1.5">
        <div className={clsx('h-1.5 rounded-full transition-all', color)} style={{ width: `${pct}%` }} />
      </div>
      <span
        className={clsx(
          'text-sm font-mono font-semibold w-8 text-right',
          value >= 70 ? 'text-emerald-600' : value >= 40 ? 'text-yellow-600' : 'text-red-500'
        )}
      >
        {value.toFixed(0)}
      </span>
    </div>
  )
}

function ThesisModal({ ticker, onClose }: { ticker: string; onClose: () => void }) {
  const { data, isLoading, error } = useQuery({
    queryKey: ['thesis', ticker],
    queryFn: () => api.getThesis(ticker).then((r) => r.data),
  })

  const thesis: Thesis | undefined = data

  return (
    <div className="fixed inset-0 bg-black/50 flex items-end sm:items-center justify-center z-50 p-4">
      <div className="bg-white rounded-xl shadow-2xl max-w-2xl w-full max-h-[80vh] flex flex-col">
        <div className="flex items-center justify-between p-5 border-b border-gray-100">
          <div>
            <h2 className="text-lg font-bold text-gray-900">{ticker}</h2>
            <p className="text-sm text-gray-500">Investment Thesis</p>
          </div>
          <button onClick={onClose} className="btn-ghost p-2 rounded-lg">
            <X size={18} />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-5">
          {isLoading ? (
            <div className="space-y-3">
              {[1, 2, 3].map((i) => <div key={i} className="skeleton h-6 rounded" />)}
            </div>
          ) : error ? (
            <div className="text-red-500 text-sm text-center py-8">
              Failed to load thesis for {ticker}
            </div>
          ) : thesis ? (
            <div className="space-y-5">
              <div>
                <h3 className="font-semibold text-gray-900 mb-2">Thesis</h3>
                <p className="text-gray-700 leading-relaxed text-sm">{thesis.thesis}</p>
              </div>

              {thesis.catalysts && thesis.catalysts.length > 0 && (
                <div>
                  <h3 className="font-semibold text-gray-900 mb-2">Catalysts</h3>
                  <ul className="space-y-1.5">
                    {thesis.catalysts.map((c, i) => (
                      <li key={i} className="flex items-start gap-2 text-sm text-gray-700">
                        <span className="text-emerald-500 mt-0.5">→</span>
                        {c}
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {thesis.key_risks && thesis.key_risks.length > 0 && (
                <div>
                  <h3 className="font-semibold text-gray-900 mb-2">Key Risks</h3>
                  <ul className="space-y-1.5">
                    {thesis.key_risks.map((r, i) => (
                      <li key={i} className="flex items-start gap-2 text-sm text-gray-700">
                        <span className="text-red-400 mt-0.5">⚠</span>
                        {r}
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {thesis.target_price && (
                <div className="bg-blue-50 rounded-lg p-4">
                  <div className="text-sm text-gray-500">Target Price</div>
                  <div className="text-2xl font-bold text-blue-700">
                    ${thesis.target_price.toFixed(2)}
                  </div>
                </div>
              )}
            </div>
          ) : (
            <div className="text-gray-400 text-sm text-center py-8">No thesis available</div>
          )}
        </div>
      </div>
    </div>
  )
}

export default function Research() {
  const [search, setSearch] = useState('')
  const [selectedTicker, setSelectedTicker] = useState<string | null>(null)
  const [sortKey, setSortKey] = useState<SortKey>('composite_score')
  const [sortDir, setSortDir] = useState<SortDir>('desc')
  const [filterRec, setFilterRec] = useState<string>('all')

  const { data, isLoading, error } = useQuery({
    queryKey: ['scores'],
    queryFn: () => api.getScores().then((r) => r.data),
    refetchInterval: 60_000,
  })

  const scores: ScoreEntry[] = data?.scores ?? data ?? []

  const filtered = scores
    .filter((s) => {
      const matchSearch = s.ticker.toLowerCase().includes(search.toLowerCase())
      const matchRec = filterRec === 'all' || s.recommendation === filterRec
      return matchSearch && matchRec
    })
    .sort((a, b) => {
      const av = a[sortKey]
      const bv = b[sortKey]
      if (typeof av === 'string') {
        return sortDir === 'asc' ? (av as string).localeCompare(bv as string) : (bv as string).localeCompare(av as string)
      }
      return sortDir === 'asc' ? (av as number) - (bv as number) : (bv as number) - (av as number)
    })

  function toggleSort(key: SortKey) {
    if (sortKey === key) setSortDir(d => d === 'asc' ? 'desc' : 'asc')
    else { setSortKey(key); setSortDir('desc') }
  }

  const SortIcon = ({ col }: { col: SortKey }) =>
    sortKey === col
      ? sortDir === 'asc' ? <ChevronUp size={13} className="ml-1 text-blue-500" /> : <ChevronDown size={13} className="ml-1 text-blue-500" />
      : <ChevronDown size={13} className="ml-1 text-gray-300" />

  return (
    <div className="p-6 max-w-screen-2xl mx-auto">
      {selectedTicker && (
        <ThesisModal ticker={selectedTicker} onClose={() => setSelectedTicker(null)} />
      )}

      <div className="flex items-center justify-between mb-6">
        <div>
          <h1 className="text-2xl font-bold text-gray-900">Research Universe</h1>
          <p className="text-sm text-gray-500 mt-0.5">{filtered.length} securities scored</p>
        </div>
      </div>

      {/* Filters */}
      <div className="flex items-center gap-3 mb-4 flex-wrap">
        <div className="relative">
          <Search size={14} className="absolute left-3 top-1/2 -translate-y-1/2 text-gray-400" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search ticker..."
            className="pl-9 pr-4 py-2 border border-gray-200 rounded-lg text-sm focus:outline-none focus:ring-2 focus:ring-blue-300 w-48"
          />
        </div>
        <select
          value={filterRec}
          onChange={(e) => setFilterRec(e.target.value)}
          className="border border-gray-200 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-300 bg-white"
        >
          <option value="all">All Recommendations</option>
          <option value="strong_buy">Strong Buy</option>
          <option value="buy">Buy</option>
          <option value="hold">Hold</option>
          <option value="sell">Sell</option>
          <option value="strong_sell">Strong Sell</option>
        </select>
      </div>

      <div className="card">
        {isLoading ? (
          <div className="p-6 space-y-3">
            {Array.from({ length: 10 }).map((_, i) => <div key={i} className="skeleton h-10 rounded" />)}
          </div>
        ) : error ? (
          <div className="p-12 text-center text-red-500 text-sm">Failed to load research data.</div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[900px]">
              <thead className="bg-gray-50 border-b border-gray-200">
                <tr>
                  {[
                    { key: 'ticker' as SortKey, label: 'Ticker' },
                    { key: 'composite_score' as SortKey, label: 'Composite', align: 'right' },
                    { key: 'valuation' as SortKey, label: 'Valuation', align: 'right' },
                    { key: 'growth' as SortKey, label: 'Growth', align: 'right' },
                    { key: 'quality' as SortKey, label: 'Quality', align: 'right' },
                    { key: 'momentum' as SortKey, label: 'Momentum', align: 'right' },
                    { key: 'sentiment' as SortKey, label: 'Sentiment', align: 'right' },
                    { key: 'recommendation' as SortKey, label: 'Recommendation' },
                    { key: 'confidence' as SortKey, label: 'Confidence', align: 'right' },
                  ].map((col) => (
                    <th
                      key={col.key}
                      onClick={() => toggleSort(col.key)}
                      className={clsx('table-th', col.align === 'right' && 'text-right')}
                    >
                      <span className="inline-flex items-center">
                        {col.label}
                        <SortIcon col={col.key} />
                      </span>
                    </th>
                  ))}
                  <th className="table-th w-10" />
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-50">
                {filtered.map((entry) => (
                  <tr
                    key={entry.ticker}
                    className="table-tr cursor-pointer"
                    onClick={() => setSelectedTicker(entry.ticker)}
                  >
                    <td className="table-td">
                      <span className="font-semibold font-mono text-gray-900">{entry.ticker}</span>
                    </td>
                    <td className="table-td text-right"><ScoreBar value={entry.composite_score} /></td>
                    <td className="table-td text-right"><ScoreBar value={entry.valuation} /></td>
                    <td className="table-td text-right"><ScoreBar value={entry.growth} /></td>
                    <td className="table-td text-right"><ScoreBar value={entry.quality} /></td>
                    <td className="table-td text-right"><ScoreBar value={entry.momentum} /></td>
                    <td className="table-td text-right"><ScoreBar value={entry.sentiment} /></td>
                    <td className="table-td">
                      <span className={clsx('badge', REC_STYLES[entry.recommendation] ?? 'badge-gray')}>
                        {REC_LABELS[entry.recommendation] ?? entry.recommendation}
                      </span>
                    </td>
                    <td className="table-td text-right font-mono">
                      {(entry.confidence * 100).toFixed(0)}%
                    </td>
                    <td className="table-td">
                      <ExternalLink size={14} className="text-gray-300" />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>

            {filtered.length === 0 && (
              <div className="py-12 text-center text-gray-400 text-sm">
                No results match your filters
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  )
}
