import { StrictMode, useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { AnswerView } from './Answer'
import { useWorkspace } from './useWorkspace'
import './style.css'

const prompts = [
  { icon: 'summary', title: 'Summarize the key points', detail: 'Get an overview of the documents' },
  { icon: 'compare', title: 'Compare the documents', detail: 'Find agreements and differences' },
  { icon: 'search', title: 'Find supporting evidence', detail: 'Explore a claim with citations' },
]

function Icon({ name }: { name: string }) {
  const paths: Record<string, string> = {
    brand: 'M5 3h9l5 5v13H5z M14 3v5h5 M8 12h8 M8 16h6',
    menu: 'M4 7h16 M4 12h16 M4 17h16',
    plus: 'M12 5v14 M5 12h14',
    search: 'M11 18a7 7 0 1 1 0-14 7 7 0 0 1 0 14z M16 16l4 4',
    summary: 'M5 5h14 M5 10h14 M5 15h9 M5 20h6',
    compare: 'M4 5h6v14H4z M14 5h6v14h-6z',
    document: 'M5 3h10l4 4v14H5z M15 3v5h4 M8 12h8 M8 16h8',
    moon: 'M20 15a8 8 0 0 1-11-11 8 8 0 1 0 11 11z',
    sun: 'M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8z M12 2v3 M12 19v3 M2 12h3 M19 12h3 M5 5l2 2 M17 17l2 2 M19 5l-2 2 M7 17l-2 2',
    send: 'M12 19V5 M6 11l6-6 6 6',
    external: 'M14 4h6v6 M20 4l-9 9 M19 14v6H4V5h6',
    spark: 'M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8z M18 16v4 M16 18h4',
    close: 'M5 5l14 14 M19 5L5 19',
  }
  return <svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round"><path d={paths[name]} /></svg>
}

function App() {
  const workspace = useWorkspace()
  const { connection, set, turns, busy, error, upload, replace, reset, send, clearError } = workspace
  const [sidebarOpen, setSidebarOpen] = useState(() => window.innerWidth > 760)
  const [dark, setDark] = useState(() => localStorage.getItem('intellidoc-theme') !== 'light')
  const [query, setQuery] = useState('')
  const [draft, setDraft] = useState('')
  const [pendingQuestion, setPendingQuestion] = useState('')
  const [newAnswerIndex, setNewAnswerIndex] = useState<number | null>(null)
  const textarea = useRef<HTMLTextAreaElement>(null)
  const uploadInput = useRef<HTMLInputElement>(null)
  const scroll = useRef<HTMLDivElement>(null)
  const sidebar = useRef<HTMLElement>(null)
  const menu = useRef<HTMLButtonElement>(null)
  const search = useRef<HTMLInputElement>(null)
  const focusSearch = useRef(false)

  useEffect(() => {
    function handleShortcut(event: KeyboardEvent) {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault()
        if (sidebarOpen) search.current?.focus()
        else { focusSearch.current = true; setSidebarOpen(true) }
      }
    }
    document.addEventListener('keydown', handleShortcut)
    return () => document.removeEventListener('keydown', handleShortcut)
  }, [sidebarOpen])

  useEffect(() => {
    if (!sidebarOpen || window.innerWidth > 760) return
    const panel = sidebar.current
    const previous = document.activeElement as HTMLElement | null
    panel?.querySelector<HTMLButtonElement>('button')?.focus()
    function handleKey(event: KeyboardEvent) {
      if (event.key === 'Escape') { setSidebarOpen(false); return }
      if (event.key !== 'Tab' || !panel) return
      const items = Array.from(panel.querySelectorAll<HTMLElement>('button:not(:disabled), input:not(:disabled), a[href]'))
      const first = items[0]
      const last = items[items.length - 1]
      if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last?.focus() }
      else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first?.focus() }
    }
    document.addEventListener('keydown', handleKey)
    return () => { document.removeEventListener('keydown', handleKey); (previous?.isConnected ? previous : menu.current)?.focus() }
  }, [sidebarOpen])
  useEffect(() => {
    if (sidebarOpen && focusSearch.current) {
      search.current?.focus()
      focusSearch.current = false
    }
  }, [sidebarOpen])

  useEffect(() => { localStorage.setItem('intellidoc-theme', dark ? 'dark' : 'light') }, [dark])
  useEffect(() => {
    if (textarea.current) {
      textarea.current.style.height = 'auto'
      textarea.current.style.height = `${Math.min(textarea.current.scrollHeight, 160)}px`
    }
  }, [draft])
  useEffect(() => { scroll.current?.scrollTo({ top: scroll.current.scrollHeight, behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' }) }, [turns.length, busy])

  const submit = async () => {
    const question = draft.trim()
    if (!question || set?.status !== 'ready' || busy) return
    setPendingQuestion(question)
    setDraft('')
    try {
      await send(question)
      setNewAnswerIndex(turns.length)
    } catch {
      setDraft(current => current || question)
    } finally {
      setPendingQuestion('')
    }
  }
  const startNew = () => {
    if (set && !window.confirm('Start a new conversation? This clears the current PDFs and conversation.')) return
    void reset()
    setDraft('')
    setNewAnswerIndex(null)
  }
  return (
    <div className={`app-shell ${sidebarOpen ? 'sidebar-open' : ''} ${dark ? 'theme-dark' : ''}`}>
      {sidebarOpen && <button className="mobile-overlay" aria-label="Close sidebar" onClick={() => setSidebarOpen(false)} />}
      <aside ref={sidebar} className="sidebar" aria-label="Conversation sidebar" inert={!sidebarOpen}>
        <div className="sidebar-header">
          <div className="brand"><span className="brand-mark"><Icon name="brand" /></span><span>IntelliDoc</span></div>
          <button className="icon-button sidebar-close" aria-label="Close sidebar" onClick={() => setSidebarOpen(false)}><Icon name="menu" /></button>
        </div>
        <button className="new-chat" onClick={startNew} disabled={!!busy}><Icon name="plus" /> New conversation</button>
        <div className="history-heading">This conversation</div>
        <div className="history-search"><Icon name="search" /><input ref={search} aria-label="Search questions" placeholder="Search questions" value={query} onChange={event => setQuery(event.target.value)} onKeyDown={event => { if (event.key === 'Escape' && query) { event.stopPropagation(); setQuery('') } }} />{query ? <button className="search-clear" aria-label="Clear search" onClick={() => { setQuery(''); search.current?.focus() }}><Icon name="close" /></button> : <kbd>⌘/Ctrl K</kbd>}</div>
        <div className="history-list">
          {turns.map((turn, index) => ({ turn, index })).filter(({ turn }) => turn.question.toLowerCase().includes(query.toLowerCase())).map(({ turn, index }) => (
            <button className="history-item" key={index} onClick={() => { document.getElementById(`turn-${index}`)?.scrollIntoView({ behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' }); if (window.innerWidth <= 760) setSidebarOpen(false) }}>
              <Icon name="document" /><span>{turn.question}</span>
            </button>
          ))}
          {turns.length === 0 && <p className="history-empty">Your questions will appear here.</p>}
          {turns.length > 0 && query && !turns.some(turn => turn.question.toLowerCase().includes(query.toLowerCase())) && <p className="history-empty">No questions match your search.</p>}
        </div>
        <div className="sidebar-footer">
          <div className="connection" role="status"><span className={`connection-dot ${connection}`} />{connection === 'connected' ? 'Backend connected' : connection === 'checking' ? 'Checking connection' : 'Backend unavailable'}</div>
          <a href="http://127.0.0.1:8000/docs">API documentation <Icon name="external" /></a>
        </div>
      </aside>
      <main className="main-panel">
        <header className="topbar">
          <div className="breadcrumb"><button ref={menu} className="icon-button menu-button" aria-label={sidebarOpen ? 'Hide sidebar' : 'Show sidebar'} aria-expanded={sidebarOpen} onClick={() => setSidebarOpen(!sidebarOpen)}><Icon name="menu" /></button><span>Workspace</span><span className="breadcrumb-divider">/</span><strong>Document chat</strong></div>
          <button className="icon-button theme-toggle" aria-label={dark ? 'Switch to light theme' : 'Switch to dark theme'} onClick={() => setDark(!dark)}><span key={dark ? 'sun' : 'moon'}><Icon name={dark ? 'sun' : 'moon'} /></span></button>
        </header>
        <div className="conversation-scroll" ref={scroll}>
          <div className="conversation-inner">
            {turns.length === 0 && !busy && <div className="empty-state">
              <div className="folio" aria-hidden="true"><div className="folio-page folio-back" /><div className="folio-page folio-front"><i /><i /><i /></div><span><Icon name="spark" /></span></div>
              <h1>Chat with your documents</h1>
              <p>Bring your PDFs together, ask a question, and trace every answer back to its source.</p>
              <div className="suggestions">{prompts.map(prompt => <button className="suggestion" key={prompt.title} onClick={() => { setDraft(prompt.title); textarea.current?.focus() }}><span className="suggestion-icon"><Icon name={prompt.icon} /></span><strong>{prompt.title}</strong><small>{prompt.detail}</small></button>)}</div>
            </div>}
            <div className="messages">{turns.map((turn, index) => <div className="turn" id={`turn-${index}`} key={index}><div className="message message-user"><div className="message-label">You</div><p>{turn.question}</p></div><div className={`message message-assistant ${index === newAnswerIndex ? 'answer-new' : ''}`} onAnimationEnd={() => setNewAnswerIndex(null)}><div className="message-label"><span className="assistant-mark"><Icon name="spark" /></span> IntelliDoc</div><AnswerView answer={turn.answer} /></div></div>)}
              {busy === 'chat' && <><div className="message message-user"><div className="message-label">You</div><p>{pendingQuestion}</p></div><div className="message message-assistant" role="status"><div className="message-label"><span className="assistant-mark"><Icon name="spark" /></span> IntelliDoc</div><p className="thinking">Searching your documents<span>…</span></p></div></>}
            </div>
          </div>
        </div>
        <div className="composer-area">
          {set && <div className="document-list" aria-label="Documents">
            {set.documents.map(document => <div className="document-row" key={document.document_id}><Icon name="document" /><span>{document.filename}</span><span>{document.status === 'ready' ? 'Ready' : document.status === 'processing' ? 'Processing…' : document.error?.message || 'Processing failed'}</span>{document.status === 'failed' && document.error?.code !== 'deletion_pending' && <label className="replace-button">Replace<input className="sr-only" type="file" accept="application/pdf" disabled={!!busy} onChange={event => { const file = event.target.files?.[0]; if (file) void replace(document.document_id, file); event.target.value = '' }} /></label>}</div>)}
          </div>}
          {error && <div className="error-banner" role="alert"><span>{error}</span><button aria-label="Dismiss error" onClick={clearError}><Icon name="close" /></button></div>}
          <div className="composer">
            <textarea ref={textarea} className="composer-input" rows={1} placeholder={set?.status === 'ready' ? 'Ask anything about your documents…' : 'Add PDFs to start asking questions…'} value={draft} onChange={event => setDraft(event.target.value)} onKeyDown={event => { if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) { event.preventDefault(); void submit() } }} aria-label="Message" />
            <div className="composer-footer">
              <div><input ref={uploadInput} className="sr-only" tabIndex={-1} type="file" accept="application/pdf" multiple onChange={event => { if (event.target.files?.length) void upload(event.target.files); event.target.value = '' }} /><button className="attach-button" disabled={!!set || !!busy} onClick={() => uploadInput.current?.click()}><Icon name="plus" /> Add PDFs</button><span className="composer-hint" role="status">{busy === 'upload' ? 'Uploading PDFs…' : set ? set.status === 'ready' ? 'Documents ready' : 'Preparing documents' : 'Searchable PDFs'}</span></div>
              <button className="send-button" aria-label="Send message" disabled={!draft.trim() || set?.status !== 'ready' || !!busy} onClick={() => void submit()}><Icon name="send" /></button>
            </div>
          </div>
          <p className="composer-note">Answers are grounded in your documents. Check citations for context.</p>
        </div>
      </main>
    </div>
  )
}

createRoot(document.getElementById('root')!).render(<StrictMode><App /></StrictMode>)
