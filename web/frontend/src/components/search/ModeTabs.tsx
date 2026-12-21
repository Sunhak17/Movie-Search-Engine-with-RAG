import { Search, Sparkles } from 'lucide-react'

export type Mode = 'search' | 'ask'

type Props = {
  mode: Mode
  onChange: (m: Mode) => void
  onDark: boolean // true = on the dark green header
}

const TABS = [
  { value: 'search' as const, label: 'Search', icon: Search, title: 'Find movies by words or a poster photo' },
  { value: 'ask' as const, label: 'Ask', icon: Sparkles, title: 'Get an answer from the movie plots (RAG)' },
]

export default function ModeTabs({ mode, onChange, onDark }: Props) {
  const track = onDark ? 'bg-white/10 ring-white/20' : 'bg-stone-100 ring-stone-200'
  const active = onDark ? 'bg-white text-emerald-900 shadow' : 'bg-white text-emerald-800 shadow-sm'
  const idle = onDark ? 'text-emerald-100 hover:text-white' : 'text-stone-500 hover:text-stone-800'

  return (
    <nav role="tablist" aria-label="Search or ask" className={`inline-flex gap-1 rounded-xl p-1 ring-1 ${track}`}>
      {TABS.map(({ value, label, icon: Icon, title }) => (
        <button
          key={value}
          type="button"
          role="tab"
          aria-selected={mode === value}
          title={title}
          onClick={() => onChange(value)}
          className={`flex items-center gap-2 rounded-lg px-4 py-1.5 text-sm font-semibold transition ${mode === value ? active : idle}`}
        >
          <Icon className="h-4 w-4" />
          {label}
        </button>
      ))}
    </nav>
  )
}
