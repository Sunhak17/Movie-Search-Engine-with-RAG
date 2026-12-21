import { Loader2, Search, Sparkles } from 'lucide-react'
import type { Method } from '../../types'
import PhotoPicker from '../image-search/PhotoPicker'
import PhotoPreview from '../image-search/PhotoPreview'
import MethodPicker from './MethodPicker'
import type { Mode } from './ModeTabs'

type Props = {
  mode: Mode // search: words/photo + ranking; ask: a question for RAG
  query: string
  onQueryChange: (q: string) => void
  method: Method
  onMethodChange: (m: Method) => void
  onSearch: () => void
  onAsk: () => void
  searching: boolean
  asking: boolean
  canSearch: boolean // words or a photo given (never both)
  photoEnabled: boolean // image index built?
  photo: File | null
  onPhotoChange: (photo: File | null) => void
  onDark?: boolean // true = on the dark green header, false = on the white start page
}

export default function SearchBar(props: Props) {
  const { mode, query, onQueryChange, method, onMethodChange, onSearch, onAsk, searching, asking, canSearch, photoEnabled, photo, onPhotoChange } =
    props
  const onDark = props.onDark ?? true
  const isAsk = mode === 'ask'
  const busy = searching || asking
  const inputStyle = onDark ? 'shadow-lg ring-1 ring-emerald-950/10' : 'shadow-md ring-1 ring-stone-300'
  const buttonStyle = onDark
    ? 'bg-emerald-400 text-emerald-950 hover:bg-emerald-300'
    : 'bg-emerald-700 text-white hover:bg-emerald-800'
  const placeholder = isAsk
    ? 'Ask about a movie, e.g. Who is Tony Stark?'
    : photo
      ? 'Press Search, or type to search by words instead'
      : method === 'boolean'
        ? 'e.g. titanic AND iceberg NOT cameron   (AND, OR, NOT in capitals)'
        : 'Title, actor, character or a scene'
  const Icon = isAsk ? Sparkles : Search
  const loading = isAsk ? asking : searching

  return (
    <form
      onSubmit={(e) => {
        e.preventDefault()
        if (isAsk) onAsk()
        else onSearch()
      }}
      className="flex flex-col gap-2"
    >
      <div className="flex flex-col gap-3 sm:flex-row">
        <div className="relative flex-1">
          <Icon className="pointer-events-none absolute top-1/2 left-4 h-5 w-5 -translate-y-1/2 text-stone-400" />
          <input
            value={query}
            onChange={(e) => onQueryChange(e.target.value)}
            placeholder={placeholder}
            className={`w-full rounded-xl border-0 bg-white py-3.5 pr-12 pl-12 text-stone-900 outline-none placeholder:text-stone-400 focus:ring-4 focus:ring-emerald-400/50 ${inputStyle}`}
          />
          {!isAsk && <PhotoPicker onPhotoChange={onPhotoChange} enabled={photoEnabled} />}
        </div>

        <button
          type="submit"
          disabled={busy || (isAsk ? !query.trim() : !canSearch)}
          title={isAsk ? 'Answer the question from the movie plots (RAG)' : undefined}
          className={`flex items-center justify-center gap-2 rounded-xl px-6 py-3.5 font-semibold shadow-lg transition disabled:cursor-not-allowed disabled:opacity-50 ${buttonStyle}`}
        >
          {loading ? <Loader2 className="h-5 w-5 animate-spin" /> : <Icon className="h-5 w-5" />}
          {isAsk ? (asking ? 'Thinking…' : 'Ask') : searching ? 'Searching…' : 'Search'}
        </button>
      </div>

      {/* the ranking methods are for words, so a photo takes their place */}
      {!isAsk && photo && <PhotoPreview photo={photo} onRemove={() => onPhotoChange(null)} onDark={onDark} />}
      {!isAsk && !photo && (
        <div className="flex">
          <MethodPicker method={method} onChange={onMethodChange} onDark={onDark} />
        </div>
      )}
    </form>
  )
}
