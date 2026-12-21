import { useRef } from 'react'
import { ImagePlus } from 'lucide-react'

type Props = {
  onPhotoChange: (photo: File) => void
  enabled: boolean
}

export default function PhotoPicker({ onPhotoChange, enabled }: Props) {
  const fileInput = useRef<HTMLInputElement>(null)

  function choosePhoto() {
    if (!fileInput.current) return
    fileInput.current.value = '' // so the same photo can be chosen again
    fileInput.current.click()
  }

  return (
    <div className="absolute inset-y-0 right-2 flex items-center">
      <button
        type="button"
        onClick={choosePhoto}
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
        onChange={(e) => e.target.files?.[0] && onPhotoChange(e.target.files[0])}
      />
    </div>
  )
}
