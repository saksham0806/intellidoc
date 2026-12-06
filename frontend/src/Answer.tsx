import { useEffect, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import rehypeHighlight from 'rehype-highlight'
import 'highlight.js/styles/github-dark.css'
import type { Answer } from './useWorkspace'

function CopyButton({ text, label }: { text: string; label: string }) {
  const [feedback, setFeedback] = useState('')
  useEffect(() => {
    if (!feedback) return
    const timer = window.setTimeout(() => setFeedback(''), 2000)
    return () => window.clearTimeout(timer)
  }, [feedback])
  async function copy() {
    try {
      await navigator.clipboard.writeText(text)
      setFeedback('Copied')
    } catch {
      setFeedback('Copy failed')
    }
  }
  return <button type="button" className={`copy-button ${feedback ? 'copy-feedback' : ''}`} onClick={copy} aria-label={feedback || label} aria-live="polite">{feedback || label}</button>
}

function Markdown({ text }: { text: string }) {
  return <div className="markdown"><ReactMarkdown remarkPlugins={[remarkGfm]} rehypePlugins={[rehypeHighlight]}>{text}</ReactMarkdown></div>
}

export function AnswerView({ answer }: { answer: Answer }) {
  const copyText = [
    ...answer.parts.map(part => `${part.text}\n${part.citations.map(source => `${source.filename}, ${source.pages.length === 1 ? 'page' : 'pages'} ${source.pages.join(', ')}`).join('; ')}`),
    ...answer.unanswered,
  ].join('\n\n')
  return <div className="answer-content">
    {answer.parts.map((part, index) => <div className="answer-part" key={index}>
      <Markdown text={part.text} />
      <div className="answer-sources" aria-label="Sources">{part.citations.map(source => <span className="source-citation" key={source.chunk_id}>{source.filename} · {source.pages.length === 1 ? 'p.' : 'pp.'} {source.pages.join(', ')}</span>)}</div>
    </div>)}
    {answer.unanswered.length > 0 && <div className="answer-unanswered"><strong>{answer.status === 'insufficient_evidence' ? 'Insufficient evidence' : 'Not established in the PDFs'}</strong>{answer.unanswered.map((item, index) => <Markdown key={index} text={item} />)}</div>}
    <div className="answer-actions"><CopyButton text={copyText} label="Copy answer" /></div>
  </div>
}
