import { StrictMode, useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import './style.css'

type Connection = 'checking' | 'connected' | 'unavailable'

function App() {
  const [connection, setConnection] = useState<Connection>('checking')

  useEffect(() => {
    const controller = new AbortController()

    async function checkConnection() {
      try {
        const response = await fetch('/api/health', { signal: controller.signal })
        if (!response.ok) throw new Error('Health check failed')

        const body: unknown = await response.json()
        if (typeof body !== 'object' || body === null || !('status' in body) || body.status !== 'ok') {
          throw new Error('Unexpected health response')
        }
        setConnection('connected')
      } catch {
        if (!controller.signal.aborted) setConnection('unavailable')
      }
    }

    void checkConnection()
    return () => controller.abort()
  }, [])

  const connectionText = {
    checking: 'Checking connection',
    connected: 'Backend connected',
    unavailable: 'Backend unavailable',
  }[connection]

  return (
    <main className="workspace">
      <h1>IntelliDoc</h1>
      <div className={`status status--${connection}`} role="status">
        <span className="status-dot" aria-hidden="true" />
        {connectionText}
      </div>
      {connection === 'unavailable' && (
        <p>Start the backend, then refresh this page.</p>
      )}
      <a href="http://127.0.0.1:8000/docs">Open API documentation</a>
    </main>
  )
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
