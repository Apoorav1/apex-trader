import { ReactNode } from 'react'
import { clsx } from 'clsx'
import { TrendingUp, TrendingDown } from 'lucide-react'

interface StatCardProps {
  title: string
  value: string | ReactNode
  change?: string
  changePositive?: boolean
  icon?: ReactNode
  subtitle?: string
  loading?: boolean
  className?: string
}

function SkeletonStatCard() {
  return (
    <div className="card p-5">
      <div className="flex items-start justify-between">
        <div className="flex-1">
          <div className="skeleton h-4 w-24 mb-3" />
          <div className="skeleton h-8 w-32 mb-2" />
          <div className="skeleton h-4 w-20" />
        </div>
        <div className="skeleton w-10 h-10 rounded-lg" />
      </div>
    </div>
  )
}

export default function StatCard({
  title,
  value,
  change,
  changePositive,
  icon,
  subtitle,
  loading = false,
  className,
}: StatCardProps) {
  if (loading) return <SkeletonStatCard />

  return (
    <div className={clsx('card p-5 hover:shadow-md transition-shadow', className)}>
      <div className="flex items-start justify-between">
        <div className="flex-1 min-w-0">
          <p className="text-xs font-semibold text-gray-500 uppercase tracking-wider mb-1">
            {title}
          </p>
          <div className="text-2xl font-bold text-gray-900 tracking-tight truncate">
            {value}
          </div>

          {change && (
            <div
              className={clsx(
                'flex items-center gap-1 mt-1.5 text-sm font-medium',
                changePositive === true
                  ? 'text-emerald-600'
                  : changePositive === false
                  ? 'text-red-500'
                  : 'text-gray-500'
              )}
            >
              {changePositive === true ? (
                <TrendingUp size={14} />
              ) : changePositive === false ? (
                <TrendingDown size={14} />
              ) : null}
              <span>{change}</span>
            </div>
          )}

          {subtitle && !change && (
            <p className="text-sm text-gray-500 mt-1">{subtitle}</p>
          )}
        </div>

        {icon && (
          <div
            className={clsx(
              'flex-shrink-0 w-10 h-10 rounded-lg flex items-center justify-center ml-3',
              changePositive === true
                ? 'bg-emerald-50 text-emerald-600'
                : changePositive === false
                ? 'bg-red-50 text-red-500'
                : 'bg-blue-50 text-blue-600'
            )}
          >
            {icon}
          </div>
        )}
      </div>
    </div>
  )
}
