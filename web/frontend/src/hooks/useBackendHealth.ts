import { useEffect, useState } from 'react'
import { getHealth } from '../services/searchService'
import type { Health } from '../types'

/** The backend needs ~15-60 s to load its models: keep checking /health until it answers. */
export function useBackendHealth() {
  const [health, setHealth] = useState<Health | null>(null)
  const [offline, setOffline] = useState(false)

  useEffect(() => {
    let stop = false
    async function check() {
      try {
        const h = await getHealth()
        if (!stop) {
          setHealth(h)
          setOffline(false)
        }
      } catch {
        if (!stop) {
          setOffline(true)
          setTimeout(check, 3000)
        }
      }
    }
    check()
    return () => {
      stop = true
    }
  }, [])

  return { health, setHealth, offline }
}
