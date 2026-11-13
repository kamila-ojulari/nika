import { useEffect, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'

const API_URL = (import.meta.env.VITE_API_URL || '').replace(/\/+$/, '')
const CHAT_REQUEST_TIMEOUT_MS = 90_000
const WAKE_UP_DELAY_MS = 8_000
const NETWORK_RETRY_DELAY_MS = 5_000

const suggestedQuestions = [
  'Registration and clearance',
  'School fees',
  'Course information',
  'Academic calendar',
]

function createConversationId() {
  if (globalThis.crypto?.randomUUID) {
    return globalThis.crypto.randomUUID()
  }

  return `lasu-${Date.now()}-${Math.random().toString(36).slice(2)}`
}

async function fetchChat(message, conversationId, signal) {
  const response = await fetch(`${API_URL}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message, conversation_id: conversationId }),
    signal,
  })
  let result
  try {
    result = await response.json()
  } catch (error) {
    if (error instanceof TypeError) throw error
    result = null
  }
  return { response, result }
}

function App() {
  const [conversationId, setConversationId] = useState(createConversationId)
  const [messages, setMessages] = useState([])
  const [messageText, setMessageText] = useState('')
  const [isSending, setIsSending] = useState(false)
  const [showWakeUpMessage, setShowWakeUpMessage] = useState(false)
  const conversationEndRef = useRef(null)

  useEffect(() => {
    conversationEndRef.current?.scrollIntoView({ block: 'end' })
  }, [messages, isSending])

  useEffect(() => {
    fetch(`${API_URL}/health`).catch(() => {})
  }, [])

  async function sendMessage(text) {
    const message = text.trim()
    if (!message || isSending) return
    const requestController = new AbortController()
    const requestTimeoutId = setTimeout(
      () => requestController.abort(),
      CHAT_REQUEST_TIMEOUT_MS,
    )
    const wakeUpTimeoutId = setTimeout(
      () => setShowWakeUpMessage(true),
      WAKE_UP_DELAY_MS,
    )

    setMessages((currentMessages) => [
      ...currentMessages,
      { id: createConversationId(), role: 'user', content: message },
    ])
    setMessageText('')
    setIsSending(true)
    setShowWakeUpMessage(false)

    try {
      let chatResult
      for (let attempt = 0; attempt < 2; attempt += 1) {
        try {
          chatResult = await fetchChat(message, conversationId, requestController.signal)
          break
        } catch (error) {
          const isNetworkError = error instanceof TypeError && error.name !== 'AbortError'
          if (!isNetworkError || attempt === 1) throw error
          await new Promise((resolve) => setTimeout(resolve, NETWORK_RETRY_DELAY_MS))
        }
      }
      const { response, result } = chatResult

      if (!response.ok) {
        const detail = typeof result?.detail === 'string' ? result.detail : null
        const errorMessage = response.status === 503
          ? 'Sorry, quota limit reached. Please try again later.'
          : detail || 'The assistant could not answer. Please try again.'
        throw new Error(errorMessage)
      }

      if (typeof result?.reply !== 'string' || !result.reply.trim()) {
        throw new Error('The assistant returned an unexpected response. Please try again.')
      }

      setMessages((currentMessages) => [
        ...currentMessages,
        { id: createConversationId(), role: 'assistant', content: result.reply },
      ])
    } catch (error) {
      const isNetworkError = error instanceof TypeError && error.name !== 'AbortError'
      const errorMessage = error?.name === 'AbortError'
        ? 'The assistant is taking longer than expected. Please try again.'
        : isNetworkError
          ? "Kamila couldn't connect. Please try again in a moment."
          : error?.message || 'The assistant could not answer. Please try again.'

      setMessages((currentMessages) => [
        ...currentMessages,
        { id: createConversationId(), role: 'assistant', content: errorMessage, isError: true },
      ])
    } finally {
      clearTimeout(requestTimeoutId)
      clearTimeout(wakeUpTimeoutId)
      setIsSending(false)
      setShowWakeUpMessage(false)
    }
  }

  function handleSubmit(event) {
    event.preventDefault()
    sendMessage(messageText)
  }

  function handleNewChat() {
    setMessages([])
    setMessageText('')
    setConversationId(createConversationId())
  }

  function handleInputKeyDown(event) {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      sendMessage(messageText)
    }
  }

  return (
    <div className="app-shell">
      <header className="top-bar">
        <div className="brand-lockup">
          <div className="kamila-avatar" aria-label="Kamila avatar">K</div>
          <div className="brand-copy">
            <div className="app-name">Kamila</div>
            <div className="app-subtitle">Personal assistant for Lasuites</div>
          </div>
        </div>
        <div className="top-bar-actions">
          <button className="new-chat-button" type="button" onClick={handleNewChat} disabled={isSending}>
            <span aria-hidden="true">+</span> New chat
          </button>
        </div>
      </header>

      <main className="chat-layout">
        <section className="conversation-area" aria-label="Conversation" aria-live="polite">
          {messages.length === 0 ? (
            <div className="empty-conversation">
              <p className="welcome-title">How can I help you with LASU today?</p>
              <p className="welcome-caption">
                Ask about your studies, student services, or life at Lagos State University.
              </p>
            </div>
          ) : (
            <div className="message-list">
              {messages.map((message) => {
                const content = message.role === 'assistant' && !message.content?.trim()
                  ? 'The assistant could not answer. Please try again.'
                  : message.content

                return (
                  <div
                    className={`message-row message-row--${message.role}`}
                    key={message.id}
                  >
                    <div className={`message-bubble${message.isError ? ' message-bubble--error' : ''}`}>
                      {message.role === 'assistant' && !message.isError ? (
                        <div className="message-markdown">
                          <ReactMarkdown
                            components={{
                              a: ({ node, ...props }) => (
                                <a {...props} target="_blank" rel="noopener noreferrer" />
                              ),
                            }}
                          >
                            {content}
                          </ReactMarkdown>
                        </div>
                      ) : content}
                    </div>
                  </div>
                )
              })}
              {isSending && (
                <div
                  className="message-row message-row--assistant typing-row"
                  role="status"
                  aria-label={showWakeUpMessage ? 'Waking up Kamila, this can take up to a minute' : 'Replying'}
                >
                  <span>{showWakeUpMessage ? 'Waking up Kamila, this can take up to a minute...' : 'replying'}</span>
                  {!showWakeUpMessage && (
                    <span className="typing-dots" aria-hidden="true">
                      <span className="typing-dot">.</span>
                      <span className="typing-dot">.</span>
                      <span className="typing-dot">.</span>
                    </span>
                  )}
                </div>
              )}
              <div ref={conversationEndRef} />
            </div>
          )}
        </section>

        <section className="composer-area" aria-label="Chat message area">
          {messages.length === 0 && (
            <div className="suggestions" aria-label="Suggested questions">
              {suggestedQuestions.map((question) => (
                <button
                  className="suggestion-button"
                  key={question}
                  type="button"
                  onClick={() => sendMessage(question)}
                  disabled={isSending}
                >
                  {question}
                </button>
              ))}
            </div>
          )}

          <form className="message-composer" onSubmit={handleSubmit}>
            <textarea
              aria-label="Message Kamila"
              placeholder="Message Kamila"
              rows="1"
              value={messageText}
              onChange={(event) => setMessageText(event.target.value)}
              onKeyDown={handleInputKeyDown}
              disabled={isSending}
            />
            <button
              className="send-button"
              type="submit"
              aria-label="Send message"
              disabled={!messageText.trim() || isSending}
            >
              <svg viewBox="0 0 24 24" aria-hidden="true">
                <path d="M12 19V5M6.5 10.5 12 5l5.5 5.5" />
              </svg>
            </button>
          </form>
          <p className="composer-note">
            Kamila is an unofficial student assistant and can make mistakes. Please verify important information with official LASU sources.
          </p>
        </section>
      </main>
    </div>
  )
}

export default App
