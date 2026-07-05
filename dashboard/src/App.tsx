import { Routes, Route, NavLink } from 'react-router-dom'
import { useState } from 'react'
import {
  LayoutDashboard,
  Briefcase,
  TrendingUp,
  FlaskConical,
  ArrowLeftRight,
  Shield,
  BarChart3,
  BookMarked,
  ChevronLeft,
  ChevronRight,
  Zap,
  Activity,
} from 'lucide-react'
import { clsx } from 'clsx'

import Overview from './pages/Overview'
import Portfolio from './pages/Portfolio'
import Performance from './pages/Performance'
import Research from './pages/Research'
import Trades from './pages/Trades'
import Risk from './pages/Risk'
import Backtest from './pages/Backtest'
import Watchlist from './pages/Watchlist'

const navItems = [
  { path: '/', label: 'Overview', icon: LayoutDashboard, exact: true },
  { path: '/portfolio', label: 'Portfolio', icon: Briefcase },
  { path: '/performance', label: 'Performance', icon: TrendingUp },
  { path: '/research', label: 'Research', icon: FlaskConical },
  { path: '/trades', label: 'Trades', icon: ArrowLeftRight },
  { path: '/risk', label: 'Risk', icon: Shield },
  { path: '/backtest', label: 'Backtest', icon: BarChart3 },
  { path: '/watchlist', label: 'Watchlist', icon: BookMarked },
]

export default function App() {
  const [collapsed, setCollapsed] = useState(false)

  return (
    <div className="flex h-screen overflow-hidden bg-gray-50">
      {/* Sidebar */}
      <aside
        className={clsx(
          'flex flex-col bg-[#1a1a2e] text-white transition-all duration-300 ease-in-out flex-shrink-0',
          collapsed ? 'w-16' : 'w-56'
        )}
      >
        {/* Logo */}
        <div className="flex items-center gap-3 px-4 py-5 border-b border-white/10">
          <div className="flex-shrink-0 w-8 h-8 bg-blue-500 rounded-lg flex items-center justify-center">
            <Zap size={16} className="text-white" />
          </div>
          {!collapsed && (
            <div>
              <div className="font-bold text-sm tracking-widest text-white">APEX</div>
              <div className="text-xs text-gray-400">Autonomous Trading</div>
            </div>
          )}
        </div>

        {/* Navigation */}
        <nav className="flex-1 py-4 overflow-y-auto">
          <ul className="space-y-1 px-2">
            {navItems.map(({ path, label, icon: Icon, exact }) => (
              <li key={path}>
                <NavLink
                  to={path}
                  end={exact}
                  className={({ isActive }) =>
                    clsx(
                      'flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm transition-all duration-150',
                      isActive
                        ? 'bg-blue-600 text-white shadow-lg shadow-blue-900/30'
                        : 'text-gray-400 hover:bg-white/10 hover:text-white'
                    )
                  }
                >
                  <Icon size={18} className="flex-shrink-0" />
                  {!collapsed && <span className="font-medium">{label}</span>}
                </NavLink>
              </li>
            ))}
          </ul>
        </nav>

        {/* System status indicator */}
        <div className="px-4 py-3 border-t border-white/10">
          {!collapsed ? (
            <div className="flex items-center gap-2 text-xs text-gray-400">
              <Activity size={12} className="text-emerald-400" />
              <span>System Active</span>
            </div>
          ) : (
            <div className="flex justify-center">
              <div className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
            </div>
          )}
        </div>

        {/* Collapse toggle */}
        <button
          onClick={() => setCollapsed(!collapsed)}
          className="flex items-center justify-center w-full py-3 border-t border-white/10 text-gray-400 hover:text-white hover:bg-white/5 transition-colors"
        >
          {collapsed ? <ChevronRight size={16} /> : <ChevronLeft size={16} />}
        </button>
      </aside>

      {/* Main content */}
      <main className="flex-1 overflow-y-auto">
        <div className="page-enter">
          <Routes>
            <Route path="/" element={<Overview />} />
            <Route path="/portfolio" element={<Portfolio />} />
            <Route path="/performance" element={<Performance />} />
            <Route path="/research" element={<Research />} />
            <Route path="/trades" element={<Trades />} />
            <Route path="/risk" element={<Risk />} />
            <Route path="/backtest" element={<Backtest />} />
            <Route path="/watchlist" element={<Watchlist />} />
          </Routes>
        </div>
      </main>
    </div>
  )
}
