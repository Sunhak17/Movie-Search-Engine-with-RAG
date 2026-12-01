import { useEffect, useRef, useState } from 'react'
import { ImagePlus, Loader2, Search, Sparkles, X } from 'lucide-react'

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
  const fileInput = useRef<HTMLInputElement>(null)
  const [preview, setPreview] = useState<string | null>(null)

  useEffect(() => {
    if (!photo) {
      setPreview(null)
      return
    }
    const url = URL.createObjectURL(photo)
    setPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [photo])

  function clearPhoto() {
    onPhotoChange(null)
    if (fileInput.current) fileInput.current.value = ''
  }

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
            preview ? 'pr-28' : 'pr-12'
          }`}
        />
        <div className="absolute inset-y-0 right-2 flex items-center gap-1">
          {preview && (
            <span className="flex items-center gap-1 rounded-lg bg-emerald-50 py-0.5 pr-1 pl-0.5 ring-1 ring-emerald-200">
              <img src={preview} alt="Chosen photo" className="h-8 w-6 rounded object-cover" />
              <button
                type="button"
                onClick={clearPhoto}
                aria-label="Remove photo"
                className="rounded p-0.5 text-stone-500 hover:bg-emerald-100 hover:text-red-600"
              >
                <X size={14} />
              </button>
            </span>
          )}
          <button
            type="button"
            onClick={() => fileInput.current?.click()}
            disabled={!photoEnabled}
            aria-label="Search by a poster photo"
            title={photoEnabled ? 'Search by a poster photo' : 'Photo search is not available'}
            className="rounded-lg p-2 text-stone-500 hover:bg-emerald-50 hover:text-emerald-700 disabled:cursor-not-allowed disabled:opacity-40"
          >
            <ImagePlus size={20} />
          </button>
          <input
            ref={fileInput}
            type="file"
            accept="image/*"
            className="hidden"
            onChange={(e) => onPhotoChange(e.target.files?.[0] ?? null)}
          />
        </div>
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
