import { useEffect, useRef, useState, type KeyboardEvent } from 'react'
import { Check, ChevronDown } from 'lucide-react'
import { METHODS, type Method } from '../../types'

type Props = {
  method: Method
  onChange: (m: Method) => void
  onDark: boolean 
}

const GROUPS = ['Modern', 'Classical'] as const

export default function MethodPicker({ method, onChange, onDark }: Props) {
  const [open, setOpen] = useState(false)
  const box = useRef<HTMLDivElement>(null)
  const current = METHODS.find((m) => m.value === method) ?? METHODS[0]

  useEffect(() => {
    if (!open) return
    const onClick = (e: MouseEvent) => {
      if (!box.current?.contains(e.target as Node)) setOpen(false)
    }
    document.addEventListener('mousedown', onClick)
    return () => document.removeEventListener('mousedown', onClick)
  }, [open])

  // when the card opens, focus the chosen method so arrow keys start there
  useEffect(() => {
    if (open) box.current?.querySelector<HTMLButtonElement>('[aria-selected="true"]')?.focus()
  }, [open])

  function onKeyDown(e: KeyboardEvent) {
    if (e.key === 'Escape') {
      setOpen(false)
      box.current?.querySelector<HTMLButtonElement>('button')?.focus() // back to the pill
      return
    }
    if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return
    e.preventDefault()
    const options = [...(box.current?.querySelectorAll<HTMLButtonElement>('[role="option"]') ?? [])]
    const i = options.indexOf(document.activeElement as HTMLButtonElement)
    const next = e.key === 'ArrowDown' ? Math.min(i + 1, options.length - 1) : Math.max(i - 1, 0)
    options[next]?.focus()
  }

  function choose(m: Method) {
    onChange(m)
    setOpen(false)
  }

  const pillStyle = onDark
    ? 'bg-white/10 text-white ring-white/20 hover:bg-white/20'
    : 'bg-stone-100 text-stone-700 ring-stone-200 hover:bg-stone-200'

  return (
    <div ref={box} className="relative" onKeyDown={onKeyDown}>
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        aria-haspopup="listbox"
        aria-expanded={open}
        className={`flex items-center gap-2 rounded-lg px-3 py-1.5 text-sm ring-1 transition ${pillStyle}`}
      >
        <span className={onDark ? 'text-emerald-200' : 'text-stone-500'}>Ranking</span>
        <span className="font-medium">{current.label}</span>
        <ChevronDown className={`h-4 w-4 opacity-70 transition ${open ? 'rotate-180' : ''}`} />
      </button>

      {open && (
        <div
          role="listbox"
          aria-label="Ranking method"
          className={`absolute left-0 z-30 w-[24rem] max-w-[calc(100vw-2rem)] rounded-2xl bg-white p-1.5 text-left shadow-xl ring-1 ring-black/5 ${
            onDark ? 'top-full mt-2' : 'bottom-full mb-2' // down in the header (no space above it), up on the start page
          }`}
        >
          <div className="max-h-72 overflow-y-auto scrollbar-none [&::-webkit-scrollbar]:hidden">
          {GROUPS.map((group, gi) => (
            <div key={group} className={gi > 0 ? 'mt-1 border-t border-stone-100 pt-1' : ''}>
              <p className="px-3 pt-2 pb-1 text-xs font-semibold tracking-wide text-stone-400 uppercase">{group}</p>
              {METHODS.filter((m) => m.group === group).map((m) => {
                const selected = m.value === method
                return (
                  <button
                    key={m.value}
                    type="button"
                    role="option"
                    aria-selected={selected}
                    onClick={() => choose(m.value)}
                    className={`flex w-full items-center gap-3 rounded-xl px-3 py-2 text-left outline-none transition hover:bg-emerald-50 focus-visible:bg-emerald-50 ${
                      selected ? 'bg-emerald-50/60' : ''
                    }`}
                  >
                    <span className="min-w-0 flex-1">
                      <span className="flex items-center gap-2">
                        <span className="font-medium text-stone-900">{m.label}</span>
                        {m.badge && (
                          <span className="rounded-full bg-emerald-50 px-2 py-0.5 text-[11px] font-medium text-emerald-700 ring-1 ring-emerald-200">
                            {m.badge}
                          </span>
                        )}
                      </span>
                      <span className="mt-0.5 block text-sm text-stone-500">{m.description}</span>
                    </span>
                    {selected && <Check className="h-5 w-5 shrink-0 text-emerald-600" />}
                  </button>
                )
              })}
            </div>
          ))}
          </div>

          <p className="mt-1 border-t border-stone-100 px-3 pt-2.5 pb-1.5 text-xs leading-relaxed text-stone-500">
            Changes how your words are ranked. <span className="font-medium text-stone-600">Ask</span> always uses Hybrid +
            re-ranker.
          </p>
        </div>
      )}
    </div>
  )
}
