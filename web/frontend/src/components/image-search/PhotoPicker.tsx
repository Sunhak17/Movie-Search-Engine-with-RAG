import { useEffect, useRef, useState } from 'react'
import { ImagePlus, X } from 'lucide-react'

type Props = {
  photo: File | null
  onPhotoChange: (photo: File | null) => void
  enabled: boolean // image index built?
}

/** Photo button inside the search box + a small preview of the chosen photo with a remove button. */
export default function PhotoPicker({ photo, onPhotoChange, enabled }: Props) {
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
        disabled={!enabled}
        aria-label="Search by a poster photo"
        title={enabled ? 'Search by a poster photo' : 'Photo search is not available'}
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
  )
}
