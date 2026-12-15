import { Loader2, Search, Sparkles } from 'lucide-react'
import PhotoPicker from '../image-search/PhotoPicker'

type Props = {
  query: string
  onQueryChange: (q: string) => void
  onSearch: () => void
  onAsk: () => void
  searching: boolean
  asking: boolean
  canSearch: boolean // words or a photo given
  photoEnabled: boolean // image index built?
  photo: File | null
  onPhotoChange: (photo: File | null) => void
  onDark?: boolean // true = on the dark green header, false = on the white start page
}

/** Search box with a photo button at the end + "Search" and "Ask" buttons. Enter = search. */
export default function SearchBar(props: Props) {
  const { query, onQueryChange, onSearch, onAsk, searching, asking, canSearch, photoEnabled, photo, onPhotoChange } = props
  const onDark = props.onDark ?? true
  const busy = searching || asking
  const inputStyle = onDark ? 'shadow-lg ring-1 ring-emerald-950/10' : 'shadow-md ring-1 ring-stone-300'
  const searchStyle = onDark
    ? 'bg-emerald-400 text-emerald-950 hover:bg-emerald-300'
    : 'bg-emerald-700 text-white hover:bg-emerald-800'
  const askStyle = onDark
    ? 'bg-white/10 text-white ring-1 ring-white/30 hover:bg-white/20'
    : 'bg-white text-emerald-800 ring-1 ring-emerald-300 hover:bg-emerald-50'

  return (
    <form
      onSubmit={(e) => {
        e.preventDefault()
        onSearch()
      }}
      className="flex flex-col gap-3 sm:flex-row"
    >
      <div className="relative flex-1">
        <Search className="pointer-events-none absolute top-1/2 left-4 h-5 w-5 -translate-y-1/2 text-stone-400" />
        <input
          value={query}
          onChange={(e) => onQueryChange(e.target.value)}
          placeholder={photo ? 'Add words (optional) and press Search' : 'Title, actor, character, a scene… or a question to Ask'}
          className={`w-full rounded-xl border-0 bg-white py-3.5 pl-12 text-stone-900 outline-none placeholder:text-stone-400 focus:ring-4 focus:ring-emerald-400/50 ${inputStyle} ${
            photo ? 'pr-28' : 'pr-12'
          }`}
        />
        <PhotoPicker photo={photo} onPhotoChange={onPhotoChange} enabled={photoEnabled} />
      </div>

      <button
        type="submit"
        disabled={busy || !canSearch}
        className={`flex items-center justify-center gap-2 rounded-xl px-6 py-3.5 font-semibold shadow-lg transition disabled:cursor-not-allowed disabled:opacity-50 ${searchStyle}`}
      >
        {searching ? <Loader2 className="h-5 w-5 animate-spin" /> : <Search className="h-5 w-5" />}
        {searching ? 'Searching…' : 'Search'}
      </button>
      <button
        type="button"
        onClick={onAsk}
        disabled={busy || !query.trim()}
        title="Answer the question from the movie plots (RAG)"
        className={`flex items-center justify-center gap-2 rounded-xl px-6 py-3.5 font-semibold transition disabled:cursor-not-allowed disabled:opacity-50 ${askStyle}`}
      >
        {asking ? (
          <Loader2 className="h-5 w-5 animate-spin" />
        ) : (
          <Sparkles className={`h-5 w-5 ${onDark ? 'text-emerald-300' : 'text-emerald-600'}`} />
        )}
        {asking ? 'Thinking…' : 'Ask'}
      </button>
    </form>
  )
}
