import { useEffect, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'

const API_URL = (import.meta.env.VITE_API_URL || '').replace(/\/+$/, '')
const CHAT_REQUEST_TIMEOUT_MS = 90_000
const WAKE_UP_DELAY_MS = 8_000
const NETWORK_RETRY_DELAY_MS = 5_000
const CHAT_STORAGE_KEY = 'nika_chat_history'
const VISITOR_STORAGE_KEY = 'nika_visitor_id'
const MAX_SAVED_CHATS = 30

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

function getOrCreateVisitorId() {
  try {
    const savedVisitorId = window.localStorage.getItem(VISITOR_STORAGE_KEY)
    if (savedVisitorId && savedVisitorId.length <= 128) return savedVisitorId
  } catch {
    // A visitor ID can still be used for this page session if storage is blocked.
  }

  const visitorId = typeof globalThis.crypto?.randomUUID === 'function'
    ? globalThis.crypto.randomUUID()
    : createConversationId()

  try {
    window.localStorage.setItem(VISITOR_STORAGE_KEY, visitorId)
  } catch {
    // Keep the visitor ID in memory when browser storage is unavailable.
  }
  return visitorId
}

function readChatHistory() {
  try {
    const storedValue = window.localStorage.getItem(CHAT_STORAGE_KEY)
    const parsedValue = storedValue ? JSON.parse(storedValue) : []
    if (!Array.isArray(parsedValue)) return []

    return parsedValue
      .filter((chat) => (
        chat &&
        typeof chat.id === 'string' &&
        typeof chat.title === 'string' &&
        Array.isArray(chat.messages)
      ))
      .map((chat) => ({
        id: chat.id,
        title: chat.title,
        updatedAt: typeof chat.updatedAt === 'string' ? chat.updatedAt : '',
        messages: chat.messages
          .filter((message) => (
            message &&
            (message.role === 'user' || message.role === 'assistant') &&
            typeof message.content === 'string'
          ))
          .map((message) => ({
            id: typeof message.id === 'string' ? message.id : createConversationId(),
            role: message.role,
            content: message.content,
            ...(message.isError ? { isError: true } : {}),
          })),
      }))
      .sort((first, second) => Date.parse(second.updatedAt) - Date.parse(first.updatedAt))
      .slice(0, MAX_SAVED_CHATS)
  } catch {
    return []
  }
}

async function fetchChat(message, conversationId, visitorId, signal) {
  const response = await fetch(`${API_URL}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      message,
      conversation_id: conversationId,
      visitor_id: visitorId,
    }),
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
  const [visitorId] = useState(getOrCreateVisitorId)
  const [initialHistory] = useState(readChatHistory)
  const [conversations, setConversations] = useState(initialHistory)
  const conversationsRef = useRef(initialHistory)
  const firstConversation = initialHistory[0]
  const [conversationId, setConversationId] = useState(
    () => firstConversation?.id || createConversationId(),
  )
  const conversationIdRef = useRef(conversationId)
  const [messages, setMessages] = useState(firstConversation?.messages || [])
  const messagesRef = useRef(firstConversation?.messages || [])
  const [messageText, setMessageText] = useState('')
  const [isSending, setIsSending] = useState(false)
  const [showWakeUpMessage, setShowWakeUpMessage] = useState(false)
  const [isHistoryOpen, setIsHistoryOpen] = useState(false)
  const [isCompactLayout, setIsCompactLayout] = useState(
    () => window.matchMedia('(max-width: 899px)').matches,
  )
  const conversationEndRef = useRef(null)
  const sidebarIsVisible = isCompactLayout ? isHistoryOpen : !isHistoryOpen

  useEffect(() => {
    try {
      window.localStorage.setItem(CHAT_STORAGE_KEY, JSON.stringify(conversations))
    } catch {
      // Keep the chat usable when browser storage is unavailable.
    }
  }, [conversations])

  useEffect(() => {
    conversationEndRef.current?.scrollIntoView({ block: 'end' })
  }, [messages, isSending])

  useEffect(() => {
    function closeHistoryOnEscape(event) {
      if (event.key === 'Escape') setIsHistoryOpen(false)
    }

    window.addEventListener('keydown', closeHistoryOnEscape)
    return () => window.removeEventListener('keydown', closeHistoryOnEscape)
  }, [])

  useEffect(() => {
    const mediaQuery = window.matchMedia('(max-width: 899px)')
    const updateLayout = () => {
      setIsCompactLayout(mediaQuery.matches)
      setIsHistoryOpen(false)
    }
    mediaQuery.addEventListener('change', updateLayout)
    return () => mediaQuery.removeEventListener('change', updateLayout)
  }, [])

  useEffect(() => {
    fetch(`${API_URL}/health`).catch(() => {})
  }, [])

  async function sendMessage(text) {
    const message = text.trim()
    if (!message || isSending) return
    const activeConversationId = conversationIdRef.current
    const requestController = new AbortController()
    const requestTimeoutId = setTimeout(
      () => requestController.abort(),
      CHAT_REQUEST_TIMEOUT_MS,
    )
    const wakeUpTimeoutId = setTimeout(
      () => setShowWakeUpMessage(true),
      WAKE_UP_DELAY_MS,
    )

    appendMessage(activeConversationId, { id: createConversationId(), role: 'user', content: message })
    setMessageText('')
    setIsSending(true)
    setShowWakeUpMessage(false)

    try {
      let chatResult
      for (let attempt = 0; attempt < 2; attempt += 1) {
        try {
          chatResult = await fetchChat(
            message,
            activeConversationId,
            visitorId,
            requestController.signal,
          )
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

      appendMessage(activeConversationId, {
        id: createConversationId(),
        role: 'assistant',
        content: result.reply,
      })
    } catch (error) {
      const isNetworkError = error instanceof TypeError && error.name !== 'AbortError'
      const errorMessage = error?.name === 'AbortError'
        ? 'The assistant is taking longer than expected. Please try again.'
        : isNetworkError
          ? "Nika couldn't connect. Please try again in a moment."
          : error?.message || 'The assistant could not answer. Please try again.'

      appendMessage(activeConversationId, {
        id: createConversationId(),
        role: 'assistant',
        content: errorMessage,
        isError: true,
      })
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
    if (isSending) return
    const newConversationId = createConversationId()
    conversationIdRef.current = newConversationId
    messagesRef.current = []
    setMessages([])
    setMessageText('')
    setConversationId(newConversationId)
    setIsHistoryOpen(false)
  }

  function appendMessage(targetConversationId, message) {
    const existingConversation = conversationsRef.current.find(
      (chat) => chat.id === targetConversationId,
    )
    const currentMessages = targetConversationId === conversationIdRef.current
      ? messagesRef.current
      : existingConversation?.messages || []
    const nextMessages = [...currentMessages, message]

    if (targetConversationId === conversationIdRef.current) {
      messagesRef.current = nextMessages
      setMessages(nextMessages)
    }

    const firstUserMessage = nextMessages.find(
      (item) => item.role === 'user' && item.content.trim(),
    )
    if (!firstUserMessage) return

    const nextConversation = {
      id: targetConversationId,
      title: firstUserMessage.content.trim().slice(0, 40),
      messages: nextMessages,
      updatedAt: new Date().toISOString(),
    }
    const nextHistory = [
      nextConversation,
      ...conversationsRef.current.filter((chat) => chat.id !== targetConversationId),
    ]
      .sort((first, second) => Date.parse(second.updatedAt) - Date.parse(first.updatedAt))
      .slice(0, MAX_SAVED_CHATS)

    conversationsRef.current = nextHistory
    setConversations(nextHistory)
  }

  function handleSelectConversation(chat) {
    if (isSending) return
    conversationIdRef.current = chat.id
    messagesRef.current = chat.messages
    setConversationId(chat.id)
    setMessages(chat.messages)
    setMessageText('')
    setIsHistoryOpen(false)
  }

  function handleDeleteConversation(targetConversationId) {
    if (isSending) return
    const nextHistory = conversationsRef.current.filter(
      (chat) => chat.id !== targetConversationId,
    )
    conversationsRef.current = nextHistory
    setConversations(nextHistory)

    if (conversationIdRef.current === targetConversationId) {
      const nextConversation = nextHistory[0]
      const nextId = nextConversation?.id || createConversationId()
      const nextMessages = nextConversation?.messages || []
      conversationIdRef.current = nextId
      messagesRef.current = nextMessages
      setConversationId(nextId)
      setMessages(nextMessages)
      setMessageText('')
    }
  }

  function handleClearAllConversations() {
    if (isSending || !window.confirm('Clear all saved chats from this device?')) return
    conversationsRef.current = []
    setConversations([])
    const nextId = createConversationId()
    conversationIdRef.current = nextId
    messagesRef.current = []
    setConversationId(nextId)
    setMessages([])
    setMessageText('')
    setIsHistoryOpen(false)
  }

  function handleInputKeyDown(event) {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      sendMessage(messageText)
    }
  }

  return (
    <div className="app-shell">
      <aside
        className={`history-panel${isCompactLayout && isHistoryOpen ? ' history-panel--open' : ''}${!isCompactLayout && isHistoryOpen ? ' history-panel--collapsed' : ''}`}
        id="chat-history-panel"
        aria-label="Chat history panel"
        aria-hidden={!sidebarIsVisible}
        inert={!sidebarIsVisible}
      >
        <div className="history-panel-heading">
          <span className="history-logo-frame">
            <img
              className="history-logo"
              src="/lasu-logo/lasu-logo.jpeg"
              alt="Nika logo"
            />
          </span>
          <span className="history-brand">Nika</span>
        </div>
        <button
          className="history-new-chat"
          type="button"
          onClick={handleNewChat}
          disabled={isSending}
          tabIndex={sidebarIsVisible ? 0 : -1}
        >
          <span aria-hidden="true">+</span> New chat
        </button>
        <h2 className="history-section-title">Chats</h2>
        <div className="history-list">
          {conversations.length === 0 ? (
            <p className="history-empty">Your saved chats will appear here.</p>
          ) : conversations.map((chat) => (
            <div
              className={`history-row${chat.id === conversationId ? ' history-row--active' : ''}`}
              key={chat.id}
            >
              <button
                className="history-chat-button"
                type="button"
                title={chat.title}
                onClick={() => handleSelectConversation(chat)}
                disabled={isSending}
                tabIndex={sidebarIsVisible ? 0 : -1}
              >
                {chat.title}
              </button>
              <button
                className="history-delete-button"
                type="button"
                aria-label={`Delete ${chat.title}`}
                onClick={() => handleDeleteConversation(chat.id)}
                disabled={isSending}
                tabIndex={sidebarIsVisible ? 0 : -1}
              >
                x
              </button>
            </div>
          ))}
        </div>
        <div className="history-panel-footer">
          <button
            className="history-clear-button"
            type="button"
            onClick={handleClearAllConversations}
            disabled={isSending || conversations.length === 0}
            tabIndex={sidebarIsVisible ? 0 : -1}
          >
            Clear all chats
          </button>
          <p>Chats are saved on this device only.</p>
        </div>

      </aside>

      {isCompactLayout && isHistoryOpen && (
        <button
          className="history-overlay"
          type="button"
          aria-label="Close chat history"
          onClick={() => setIsHistoryOpen(false)}
        />
      )}

      <div className={`main-area${!isCompactLayout && isHistoryOpen ? ' main-area--sidebar-collapsed' : ''}`}>
        <header className="top-bar">
          <button
            className="menu-button"
            type="button"
            aria-label={isCompactLayout
              ? isHistoryOpen ? 'Close chat history' : 'Open chat history'
              : isHistoryOpen ? 'Show chat history' : 'Hide chat history'}
            aria-expanded={isCompactLayout ? isHistoryOpen : !isHistoryOpen}
            aria-controls="chat-history-panel"
            onClick={() => setIsHistoryOpen((open) => !open)}
          >
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <path d="M4 7h16M4 16h10" />
            </svg>
          </button>
          <button
            className="topbar-new-chat"
            type="button"
            onClick={handleNewChat}
            disabled={isSending}
          >
            <span aria-hidden="true">+</span> New chat
          </button>
        </header>

      <main className="chat-layout">
        <section className="conversation-area" aria-label="Conversation" aria-live="polite">
          {messages.length === 0 ? (
            <div className="empty-conversation">
              <p className="welcome-title">
                Hi Prospective, new or existing LASU student, I'm Nika!
              </p>
              <p className="welcome-caption">
                Your friendly student companion, here to help you navigate life at Lagos State University.
                <br />
                How can I help you today?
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
                  aria-label={showWakeUpMessage ? 'Waking up Nika, this can take up to a minute' : 'Replying'}
                >
                  <span>{showWakeUpMessage ? 'Waking up Nika, this can take up to a minute...' : 'replying'}</span>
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
              aria-label="Message Nika"
              placeholder="Message Nika"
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
            Nika is an unofficial student assistant and can make mistakes. Please verify important information with official LASU sources.
          </p>
        </section>
      </main>
      </div>
    </div>
  )
}

export default App
