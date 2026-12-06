import { useCallback, useEffect, useRef, useState } from 'react'

export type Citation = { chunk_id: string; document_id: string; filename: string; pages: number[] }
export type Answer = { status: 'complete' | 'partial' | 'insufficient_evidence'; parts: { text: string; citations: Citation[] }[]; unanswered: string[]; evidence: string }
export type Turn = { question: string; answer: Answer }
export type Ingestion = { set_id: string; status: 'processing' | 'ready' | 'failed'; documents: { document_id: string; filename: string; status: 'processing' | 'ready' | 'failed'; error: { code: string; message: string } | null }[] }
type Busy = 'upload' | 'replace' | 'delete' | 'chat' | null
const storageKey = 'intellidoc-workspace'

function readSaved(): { setId: string; turns: Turn[] } | null {
  try {
    const saved = JSON.parse(sessionStorage.getItem(storageKey) || 'null')
    return saved && typeof saved.setId === 'string' && Array.isArray(saved.turns) ? saved : null
  } catch { return null }
}

async function request<T>(url: string, options?: RequestInit): Promise<T> {
  const response = await fetch(url, options)
  if (!response.ok) {
    const body = await response.json().catch(() => ({}))
    const error = new Error(body.message || 'Request failed. Please try again.') as Error & { status: number; location: string | null }
    error.status = response.status
    error.location = response.headers.get('Location')
    throw error
  }
  return response.status === 204 ? undefined as T : response.json()
}

export function useWorkspace() {
  const [saved] = useState(readSaved)
  const [set, setSet] = useState<Ingestion | null>(null)
  const [turns, setTurns] = useState<Turn[]>(saved?.turns || [])
  const [connection, setConnection] = useState<'checking' | 'connected' | 'unavailable'>('checking')
  const [busy, setBusy] = useState<Busy>(null)
  const [error, setError] = useState('')
  const [statusError, setStatusError] = useState('')
  const generation = useRef(0)

  const checkHealth = useCallback(async () => {
    try {
      const body = await request<{ status: string }>('/api/health')
      setConnection(body.status === 'ok' ? 'connected' : 'unavailable')
    } catch { setConnection('unavailable') }
  }, [])

  const load = useCallback(async (id: string) => {
    const current = ++generation.current
    try {
      const value = await request<Ingestion>(`/api/ingestions/${encodeURIComponent(id)}`)
      if (current === generation.current) setSet(value)
      return value
    } catch (cause) {
      if (current !== generation.current) return null
      if (current === generation.current && (cause as { status?: number }).status === 404) {
        setSet(null)
        setTurns([])
        sessionStorage.removeItem(storageKey)
      }
      throw cause
    }
  }, [])

  useEffect(() => {
    void checkHealth()
    if (saved) void load(saved.setId).catch(cause => setError((cause as Error).message))
  }, [checkHealth, load, saved])

  useEffect(() => {
    if (set) {
      try { sessionStorage.setItem(storageKey, JSON.stringify({ setId: set.set_id, turns })) } catch { /* Storage can be unavailable. */ }
    }
  }, [set, turns])

  useEffect(() => {
    if (!set || !set.documents.some(document => document.status === 'processing') || busy) return
    let cancelled = false
    let timer: number
    let delay = 1500
    const poll = async () => {
      try {
        const result = await load(set.set_id)
        if (cancelled) return
        setStatusError('')
        delay = 1500
        if (!result) return
      } catch (cause) {
        if (cancelled) return
        setStatusError((cause as Error).message)
        if ((cause as { status?: number }).status === 404) return
        delay = Math.min(delay * 2, 15000)
      }
      timer = window.setTimeout(poll, delay)
    }
    timer = window.setTimeout(poll, delay)
    return () => { cancelled = true; window.clearTimeout(timer) }
  }, [set?.set_id, set?.documents.some(document => document.status === 'processing'), load, busy])

  async function upload(files: FileList | File[]) {
    ++generation.current
    setBusy('upload'); setError('')
    try {
      const form = new FormData()
      Array.from(files).forEach(file => form.append('files', file))
      const result = await request<Ingestion>('/api/ingestions', { method: 'POST', body: form })
      setTurns([]); setSet(result)
    } catch (cause) {
      const failure = cause as Error & { status?: number; location?: string }
      if (failure.status === 409 && failure.location?.startsWith('/api/ingestions/')) {
        try {
          const id = failure.location.slice('/api/ingestions/'.length)
          if (id !== saved?.setId) setTurns([])
          await load(id)
          setError('An existing PDF set is active. Continue with it or start a new conversation.')
        } catch (loadError) { setError((loadError as Error).message) }
      } else setError(failure.message)
    } finally { setBusy(null) }
  }

  async function replace(documentId: string, file: File) {
    if (!set) return
    ++generation.current
    setBusy('replace'); setError('')
    try {
      const form = new FormData(); form.append('file', file)
      setSet(await request<Ingestion>(`/api/ingestions/${encodeURIComponent(set.set_id)}/documents/${encodeURIComponent(documentId)}`, { method: 'PUT', body: form }))
    } catch (cause) { setError((cause as Error).message) } finally { setBusy(null) }
  }

  async function reset() {
    if (!set) { setTurns([]); return }
    ++generation.current
    setBusy('delete'); setError('')
    try {
      await request<void>(`/api/ingestions/${encodeURIComponent(set.set_id)}`, { method: 'DELETE' })
      setSet(null); setTurns([]); sessionStorage.removeItem(storageKey)
    } catch (cause) {
      if ((cause as { status?: number }).status === 404) { setSet(null); setTurns([]); sessionStorage.removeItem(storageKey) }
      else { setError((cause as Error).message); void load(set.set_id).catch(() => {}) }
    } finally { setBusy(null) }
  }

  async function send(question: string) {
    if (!set || !question.trim()) return
    setBusy('chat'); setError('')
    try {
      const answer = await request<Answer>(`/api/ingestions/${encodeURIComponent(set.set_id)}/chat`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ question: question.trim() }) })
      setTurns(previous => [...previous, { question: question.trim(), answer }])
    } catch (cause) {
      if ((cause as { status?: number }).status === 404) {
        ++generation.current
        setSet(null); setTurns([]); sessionStorage.removeItem(storageKey)
      }
      setError((cause as Error).message); throw cause
    } finally { setBusy(null) }
  }

  async function refresh() {
    setError('')
    void checkHealth()
    if (set && !busy) try { await load(set.set_id); setStatusError('') } catch (cause) { setStatusError((cause as Error).message) }
  }
  return { connection, set, turns, busy, error: error || statusError, upload, replace, reset, send, refresh, clearError: () => { setError(''); setStatusError('') } }
}
