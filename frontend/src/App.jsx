import { useEffect, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'

const API_URL = (import.meta.env.VITE_API_URL || '').replace(/\/+$/, '')
const CHAT_REQUEST_TIMEOUT_MS = 90_000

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

function App() {
  const [logoUnavailable, setLogoUnavailable] = useState(false)
  const [conversationId, setConversationId] = useState(createConversationId)
  const [messages, setMessages] = useState([])
  const [messageText, setMessageText] = useState('')
  const [isSending, setIsSending] = useState(false)
  const [isFirstRequest, setIsFirstRequest] = useState(false)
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
    const isFirstMessage = messages.length === 0
    const controller = new AbortController()
    const timeoutId = setTimeout(() => controller.abort(), CHAT_REQUEST_TIMEOUT_MS)

    setMessages((currentMessages) => [
      ...currentMessages,
      { id: createConversationId(), role: 'user', content: message },
    ])
    setMessageText('')
    setIsSending(true)
    setIsFirstRequest(isFirstMessage)

    try {
      const response = await fetch(`${API_URL}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message, conversation_id: conversationId }),
        signal: controller.signal,
      })
      const result = await response.json().catch(() => null)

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
      const errorMessage = error.name === 'AbortError'
        ? 'The assistant is taking longer than expected. Please try again.'
        : error instanceof TypeError
          ? 'I could not connect to the assistant. Check that the backend server is running and try again.'
          : error.message

      setMessages((currentMessages) => [
        ...currentMessages,
        { id: createConversationId(), role: 'assistant', content: errorMessage, isError: true },
      ])
    } finally {
      clearTimeout(timeoutId)
      setIsSending(false)
      setIsFirstRequest(false)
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
        <div className="logo-space" aria-label="Official LASU logo">
          {logoUnavailable ? (
            <span className="logo-placeholder">Official LASU logo</span>
          ) : (
            <img
              className="university-logo"
              src="/lasu-logo/lasu-logo.png"
              alt="Lagos State University"
              onError={() => setLogoUnavailable(true)}
            />
          )}
        </div>
        <div className="top-bar-actions">
          <button className="new-chat-button" type="button" onClick={handleNewChat} disabled={isSending}>
            <span aria-hidden="true">+</span> New chat
          </button>
          <div className="app-name">LASU Assistant</div>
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
                  aria-label={isFirstRequest ? 'waking up the assistant, please wait' : 'Replying'}
                >
                  <span>{isFirstRequest ? 'waking up the assistant, please wait' : 'replying'}</span>
                  {!isFirstRequest && (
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
              aria-label="Message LASU Assistant"
              placeholder="Message LASU Assistant"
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
          <p className="composer-note">Press Enter to send; Shift + Enter for a new line</p>
        </section>
      </main>
    </div>
  )
}

export default App
