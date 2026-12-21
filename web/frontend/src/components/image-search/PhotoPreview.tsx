import { useEffect, useState } from 'react'
import { X } from 'lucide-react'

type Props = {
  photo: File
  onRemove: () => void
  onDark: boolean // smaller in the green header, so the results stay visible
}

export default function PhotoPreview({ photo, onRemove, onDark }: Props) {
  const [preview, setPreview] = useState<string | null>(null)

  useEffect(() => {
    const url = URL.createObjectURL(photo)
    setPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [photo])

  if (!preview) return null
  return (
    <div className={`relative mt-2 self-start rounded-xl bg-white p-1.5 shadow-md ring-1 ${onDark ? 'ring-emerald-950/10' : 'ring-stone-300'}`}>
      <img src={preview} alt="Chosen photo" className={`w-auto max-w-full rounded-lg object-contain ${onDark ? 'h-40' : 'h-56'}`} />
      <button
        type="button"
        onClick={onRemove}
        aria-label="Remove photo"
        title="Remove photo"
        className="absolute -top-2 -right-2 rounded-full bg-white p-1 text-stone-600 shadow-md ring-1 ring-stone-300 hover:text-red-600"
      >
        <X size={16} />
      </button>
    </div>
  )
}
