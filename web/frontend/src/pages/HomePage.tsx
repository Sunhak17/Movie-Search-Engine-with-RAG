import { useState } from 'react'
import { Clapperboard, ImagePlus, Search, Sparkles } from 'lucide-react'
import AnswerBox from '../components/chat/AnswerBox'
import ModeTabs, { type Mode } from '../components/search/ModeTabs'
import ResultList from '../components/search/ResultList'
import SearchBar from '../components/search/SearchBar'
import { useBackendHealth } from '../hooks/useBackendHealth'
import { ask } from '../services/chatService'
import { searchByPhoto } from '../services/imageSearchService'
import { search } from '../services/searchService'
import type { Answer, Method, Result } from '../types'

const FEATURES = [
  { icon: Search, label: 'Keywords + meaning' },
  { icon: ImagePlus, label: 'Search by poster photo' },
  { icon: Sparkles, label: 'Ask a question' },
]

export default function HomePage() {
  const { health, setHealth, offline } = useBackendHealth()

  const [mode, setMode] = useState<Mode>('search')
  const [query, setQuery] = useState('')
  const [photo, setPhoto] = useState<File | null>(null)
  const [method, setMethod] = useState<Method>('hybrid_rerank')

  const [results, setResults] = useState<Result[] | null>(null)
  const [searchedQuery, setSearchedQuery] = useState('') // query of the shown results, for highlighting
  const [seconds, setSeconds] = useState<number | null>(null)
  const [searching, setSearching] = useState(false)

  const [answer, setAnswer] = useState<Answer | null>(null)
  const [asking, setAsking] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const imagesReady = health?.image_search_ready ?? false
  const canSearch = query.trim() !== '' || photo !== null
  const compact = results !== null || answer !== null || searching || asking // small header once there is something to show

  // words or a photo, never both: the newest one clears the other
  function changeQuery(q: string) {
    setQuery(q)
    if (q) setPhoto(null)
  }

  function changePhoto(p: File | null) {
    setPhoto(p)
    if (p) setQuery('')
  }

  async function runSearch() {
    const q = query
    if (!q.trim() && !photo) return
    setSearching(true)
    setError(null)
    setAnswer(null)
    const start = performance.now()
    try {
      const found = photo ? await searchByPhoto(photo) : await search(q, method)
      setResults(found)
      setSearchedQuery(q)
      setSeconds((performance.now() - start) / 1000)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setSearching(false)
    }
  }

  async function runAsk() {
    if (!query.trim()) return
    setAsking(true)
    setError(null)
    setResults(null)
    setAnswer(null)
    try {
      setAnswer(await ask(query))
      setHealth((h) => (h ? { ...h, rag_loaded: true } : h))
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setAsking(false)
    }
  }

  const searchBar = (onDark: boolean) => (
    <SearchBar
      mode={mode}
      query={query}
      onQueryChange={changeQuery}
      method={method}
      onMethodChange={setMethod}
      onSearch={runSearch}
      onAsk={runAsk}
      searching={searching}
      asking={asking}
      canSearch={canSearch}
      photoEnabled={imagesReady}
      photo={photo}
      onPhotoChange={changePhoto}
      onDark={onDark}
    />
  )

  const banners = (
    <>
      {offline && (
        <p className="mb-6 rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900">
          Waiting for the backend… start it from the Project folder with{' '}
          <code className="rounded bg-amber-100 px-1.5 py-0.5">python -m uvicorn web.backend.main:app --port 8000</code>
        </p>
      )}
      {error && <p className="mb-6 rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-800">{error}</p>}
    </>
  )

  // Start page: everything in the middle of the screen, plain white background
  if (!compact) {
    return (
      <div className="flex min-h-screen flex-col items-center justify-center px-4 py-12">
        <div className="w-full max-w-3xl text-center">
          <div className="flex items-center justify-center gap-3">
            <span className="rounded-xl p-2 ring-1 ring-emerald-200">
              <Clapperboard className="h-8 w-8 text-emerald-700" />
            </span>
            <h1 className="text-4xl font-extrabold tracking-tight text-emerald-950 sm:text-5xl">
              Movie<span className="text-emerald-600">Search</span>
            </h1>
          </div>
          <p className="mt-4 text-lg text-stone-500">Search 34,070 movie plots by words or a poster photo, or ask a question.</p>

          <div className="mt-8">
            <ModeTabs mode={mode} onChange={setMode} onDark={false} />
          </div>
          <div className="mt-4 text-left">{searchBar(false)}</div>

          <div className="mt-8 flex flex-wrap justify-center gap-3 text-sm text-emerald-800">
            {FEATURES.map(({ icon: Icon, label }) => (
              <span key={label} className="flex items-center gap-2 rounded-full bg-emerald-50 px-4 py-1.5 ring-1 ring-emerald-100">
                <Icon className="h-4 w-4 text-emerald-600" />
                {label}
              </span>
            ))}
          </div>

          <div className="mt-8 text-left">{banners}</div>
        </div>
      </div>
    )
  }

  // After searching / asking: compact dark green header on top, results below
  return (
    <div className="min-h-screen">
      <header className="relative z-20 bg-linear-to-br from-emerald-950 via-emerald-900 to-emerald-800 text-white">
        <div className="pointer-events-none absolute inset-0 overflow-hidden">
          <div className="absolute -top-24 -right-24 h-80 w-80 rounded-full bg-emerald-400/20 blur-3xl" />
          <div className="absolute -bottom-32 -left-20 h-80 w-80 rounded-full bg-lime-300/10 blur-3xl" />
        </div>

        <div className="relative px-4 py-6 sm:px-8 lg:px-12">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-center gap-3">
              <span className="rounded-xl p-2 ring-1 ring-emerald-300/30">
                <Clapperboard className="h-7 w-7 text-emerald-300" />
              </span>
              <h1 className="text-2xl font-extrabold tracking-tight">
                Movie<span className="text-emerald-300">Search</span>
              </h1>
            </div>
            <ModeTabs mode={mode} onChange={setMode} onDark />
          </div>
          <div className="mt-6">{searchBar(true)}</div>
        </div>
      </header>

      <main className="px-4 py-8 sm:px-8 lg:px-12">
        {banners}

        <div className="flex flex-col gap-6">
          <AnswerBox answer={answer} loading={asking} modelLoaded={health?.rag_loaded ?? false} />
          {results && <ResultList results={results} query={searchedQuery} seconds={seconds} />}
        </div>
      </main>
    </div>
  )
}
