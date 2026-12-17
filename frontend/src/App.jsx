import { useEffect, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'

const API_URL = (import.meta.env.VITE_API_URL || '').replace(/\/+$/, '')
const CHAT_REQUEST_TIMEOUT_MS = 90_000
const DEFAULT_STATUS_TEXT = 'Nika is typing'
const LOOKUP_STATUS_TEXT = 'Looking through LASU information'
const STATUS_FALLBACKS = [
  { afterMs: 12_000, text: 'Still working on your answer' },
  {
    afterMs: 25_000,
    text: 'Nika is taking longer than usual. This can happen when the server wakes up, so please wait a little',
  },
]
const STREAM_MARKERS = [
  { value: '[[STATUS:retrieval]]', type: 'lookup' },
  { value: '[[STATUS:news_search]]', type: 'lookup' },
  { value: '[[ERROR]]', type: 'error' },
]
const NETWORK_RETRY_DELAY_MS = 5_000
const CHAT_STORAGE_KEY = 'nika_chat_history'
const VISITOR_STORAGE_KEY = 'nika_visitor_id'
const MAX_SAVED_CHATS = 30
const FEEDBACK_REASONS = ['Incorrect', 'Out of date', 'Not helpful', 'Other']

const suggestedQuestions = [
  { text: 'Registration and clearance', icon: 'document', accent: 'orange' },
  { text: 'School fees', icon: 'wallet', accent: 'blue' },
  { text: 'Course information', icon: 'graduation', accent: 'green' },
  { text: 'Academic calendar', icon: 'calendar', accent: 'orange' },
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

function SuggestionIcon({ type }) {
  const sharedProps = {
    className: 'suggestion-icon',
    viewBox: '0 0 24 24',
    fill: 'none',
    stroke: 'currentColor',
    strokeWidth: 1.8,
    strokeLinecap: 'round',
    strokeLinejoin: 'round',
    'aria-hidden': true,
  }

  if (type === 'document') {
    return (
      <svg {...sharedProps}>
        <path d="M7 3.5h7l4 4v13H7a2 2 0 0 1-2-2v-13a2 2 0 0 1 2-2Z" />
        <path d="M14 3.5v4h4M8.5 12h7M8.5 15.5h7" />
      </svg>
    )
  }

  if (type === 'wallet') {
    return (
      <svg {...sharedProps}>
        <path d="M4.5 6.5h14a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2h-14a2 2 0 0 1-2-2v-12a2 2 0 0 1 2-2Z" />
        <path d="M2.5 9h14a2 2 0 0 1 2 2v4h-5a2.5 2.5 0 0 1 0-5h5M14.5 12.5h.01" />
      </svg>
    )
  }

  if (type === 'graduation') {
    return (
      <svg {...sharedProps}>
        <path d="m2.5 9 9.5-5 9.5 5-9.5 5-9.5-5Z" />
        <path d="M6.5 11v5c3.2 2.5 7.8 2.5 11 0v-5M21.5 9v6" />
      </svg>
    )
  }

  return (
    <svg {...sharedProps}>
      <rect x="4" y="5.5" width="16" height="15" rx="2" />
      <path d="M8 3.5v4M16 3.5v4M4 10h16m-11 5 2 2 4-4" />
    </svg>
  )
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
            ...(message.feedback?.rating === 'up' || message.feedback?.rating === 'down'
              ? {
                  feedback: {
                    rating: message.feedback.rating,
                    reason: typeof message.feedback.reason === 'string'
                      ? message.feedback.reason
                      : '',
                  },
                }
              : {}),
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

function removeFailedTurns(messages) {
  const savedMessages = []
  for (const message of messages) {
    if (message.role === 'assistant' && message.isError) {
      if (savedMessages.at(-1)?.role === 'user') savedMessages.pop()
      continue
    }
    savedMessages.push(message)
  }
  return savedMessages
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
  const [pendingFeedback, setPendingFeedback] = useState({})
  const [feedbackSubmitting, setFeedbackSubmitting] = useState({})
  const [feedbackThanksId, setFeedbackThanksId] = useState(null)
  const feedbackSubmittingRef = useRef(new Set())
  const [isSending, setIsSending] = useState(false)
  const [hasReceivedFirstChunk, setHasReceivedFirstChunk] = useState(false)
  const [statusText, setStatusText] = useState(DEFAULT_STATUS_TEXT)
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
    const baseMessages = removeFailedTurns(messagesRef.current)
    const userMessage = { id: createConversationId(), role: 'user', content: message }
    const pendingMessages = [...baseMessages, userMessage]
    const requestController = new AbortController()
    const requestTimeoutId = setTimeout(
      () => requestController.abort(),
      CHAT_REQUEST_TIMEOUT_MS,
    )
    const statusTimeoutIds = STATUS_FALLBACKS.map((stage) => (
      setTimeout(() => setStatusText(stage.text), stage.afterMs)
    ))

    messagesRef.current = pendingMessages
    setMessages(pendingMessages)
    setMessageText('')
    setIsSending(true)
    setHasReceivedFirstChunk(false)
    setStatusText(DEFAULT_STATUS_TEXT)

    try {
      let answer = ''
      let useJsonEndpoint = typeof ReadableStream === 'undefined'
      for (let attempt = 0; attempt < 2; attempt += 1) {
        let streamResponseReceived = false
        try {
          if (useJsonEndpoint) break
          if (attempt > 0) {
            messagesRef.current = pendingMessages
            setMessages(pendingMessages)
            setHasReceivedFirstChunk(false)
            setStatusText(DEFAULT_STATUS_TEXT)
          }
          const response = await fetch(`${API_URL}/chat/stream`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              message,
              conversation_id: activeConversationId,
              visitor_id: visitorId,
            }),
            signal: requestController.signal,
          })
          streamResponseReceived = true

          if (response.status === 404 || response.status === 405 || !response.body?.getReader) {
            useJsonEndpoint = true
            break
          }

          if (!response.ok) {
            let result
            try {
              result = await response.json()
            } catch {
              result = null
            }
            const detail = typeof result?.detail === 'string' ? result.detail : null
            if (response.status === 503 && detail?.toLowerCase().includes('taking too long')) {
              throw new Error(detail)
            }
            if (response.status === 503) {
              throw new Error('Sorry, quota limit reached. Please try again later.')
            }
            throw new Error(detail || 'The assistant could not answer. Please try again.')
          }

          const reader = response.body.getReader()
          const decoder = new TextDecoder()
          let rawAnswer = ''
          let wireBuffer = ''
          let assistantId = null
          let streamEndedWithError = false

          function updateStreamedAnswer(content) {
            if (!assistantId) assistantId = createConversationId()
            const assistantMessage = { id: assistantId, role: 'assistant', content }
            const nextMessages = [...pendingMessages, assistantMessage]
            messagesRef.current = nextMessages
            setMessages(nextMessages)
            setHasReceivedFirstChunk(true)
          }

          function consumeStreamText(text, final = false) {
            wireBuffer += text
            while (wireBuffer) {
              const markerMatches = STREAM_MARKERS
                .map((marker) => ({ ...marker, index: wireBuffer.indexOf(marker.value) }))
                .filter((marker) => marker.index !== -1)
                .sort((first, second) => first.index - second.index)
              if (markerMatches.length) {
                const marker = markerMatches[0]
                rawAnswer += wireBuffer.slice(0, marker.index)
                wireBuffer = wireBuffer.slice(marker.index + marker.value.length)
                if (marker.type === 'lookup') {
                  setStatusText(LOOKUP_STATUS_TEXT)
                } else {
                  streamEndedWithError = true
                  wireBuffer = ''
                  break
                }
                continue
              }

              if (final) {
                rawAnswer += wireBuffer
                wireBuffer = ''
                break
              }

              const bufferedPrefixLength = STREAM_MARKERS.reduce((longest, marker) => {
                for (let length = 1; length < marker.value.length && length <= wireBuffer.length; length += 1) {
                  if (wireBuffer.endsWith(marker.value.slice(0, length))) {
                    longest = Math.max(longest, length)
                  }
                }
                return longest
              }, 0)
              rawAnswer += wireBuffer.slice(0, wireBuffer.length - bufferedPrefixLength)
              wireBuffer = bufferedPrefixLength
                ? wireBuffer.slice(-bufferedPrefixLength)
                : ''
              break
            }

            if (rawAnswer) updateStreamedAnswer(rawAnswer)
          }

          while (true) {
            const { value, done } = await reader.read()
            consumeStreamText(decoder.decode(value || new Uint8Array(), { stream: !done }), done)
            if (done) {
              break
            }
          }

          if (streamEndedWithError) {
            throw new Error('The assistant could not answer. Please try again.')
          }
          answer = rawAnswer
          break
        } catch (error) {
          const isNetworkError = error instanceof TypeError && error.name !== 'AbortError'
          if (!isNetworkError) throw error
          if (attempt === 1) {
            if (streamResponseReceived) throw error
            useJsonEndpoint = true
            break
          }
          await new Promise((resolve) => setTimeout(resolve, NETWORK_RETRY_DELAY_MS))
        }
      }

      if (useJsonEndpoint) {
        const { response, result } = await fetchChat(
          message,
          activeConversationId,
          visitorId,
          requestController.signal,
        )
        if (!response.ok) {
          const detail = typeof result?.detail === 'string' ? result.detail : null
          if (response.status === 503 && detail?.toLowerCase().includes('taking too long')) {
            throw new Error(detail)
          }
          throw new Error(response.status === 503
            ? 'Sorry, quota limit reached. Please try again later.'
            : detail || 'The assistant could not answer. Please try again.')
        }
        answer = typeof result?.reply === 'string' ? result.reply : ''
      }

      if (!answer.trim()) {
        throw new Error('The assistant returned an unexpected response. Please try again.')
      }

      const assistantMessage = {
        id: createConversationId(),
        role: 'assistant',
        content: answer,
      }
      const completedMessages = [...pendingMessages, assistantMessage]
      messagesRef.current = completedMessages
      setMessages(completedMessages)
      saveConversationMessages(activeConversationId, completedMessages)
    } catch (error) {
      const isNetworkError = error instanceof TypeError && error.name !== 'AbortError'
      const errorMessage = error?.name === 'AbortError'
        ? 'The assistant is taking longer than expected. Please try again.'
        : isNetworkError
          ? "Nika couldn't connect. Please try again in a moment."
          : error?.message || 'The assistant could not answer. Please try again.'

      const failedMessages = [...pendingMessages, {
        id: createConversationId(),
        role: 'assistant',
        content: errorMessage,
        isError: true,
      }]
      messagesRef.current = failedMessages
      setMessages(failedMessages)
    } finally {
      clearTimeout(requestTimeoutId)
      statusTimeoutIds.forEach(clearTimeout)
      setIsSending(false)
      setHasReceivedFirstChunk(false)
      setStatusText(DEFAULT_STATUS_TEXT)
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

  function saveConversationMessages(targetConversationId, nextMessages) {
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

  function persistMessageFeedback(targetConversationId, messageId, feedback) {
    const targetConversation = conversationsRef.current.find(
      (chat) => chat.id === targetConversationId,
    )
    const sourceMessages = conversationIdRef.current === targetConversationId
      ? messagesRef.current
      : targetConversation?.messages
    if (!sourceMessages) return

    const nextMessages = sourceMessages.map((message) => (
      message.id === messageId ? { ...message, feedback } : message
    ))
    const nextConversations = conversationsRef.current.map((chat) => (
      chat.id === targetConversationId ? { ...chat, messages: nextMessages } : chat
    ))
    conversationsRef.current = nextConversations
    setConversations(nextConversations)
    if (conversationIdRef.current === targetConversationId) {
      messagesRef.current = nextMessages
      setMessages(nextMessages)
    }
  }

  async function sendResponseFeedback(messageId, rating, reason = '') {
    const targetConversationId = conversationIdRef.current
    const currentMessages = messagesRef.current
    const messageIndex = currentMessages.findIndex((message) => message.id === messageId)
    const responseMessage = currentMessages[messageIndex]
    if (
      !responseMessage ||
      responseMessage.role !== 'assistant' ||
      responseMessage.isError ||
      responseMessage.feedback ||
      feedbackSubmittingRef.current.has(messageId)
    ) return

    const question = currentMessages
      .slice(0, messageIndex)
      .reverse()
      .find((message) => message.role === 'user')?.content || ''
    const payload = {
      conversation_id: targetConversationId,
      message_id: messageId,
      visitor_id: visitorId,
      rating,
      reason: rating === 'down' ? reason : '',
    }
    if (rating === 'down') {
      payload.question = question.slice(0, 1000)
      payload.answer = responseMessage.content.slice(0, 1000)
    }

    feedbackSubmittingRef.current.add(messageId)
    setFeedbackSubmitting((current) => ({ ...current, [messageId]: true }))
    try {
      const response = await fetch(`${API_URL}/feedback`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })
      if (!response.ok) {
        if (rating === 'up') {
          setPendingFeedback((current) => {
            const next = { ...current }
            delete next[messageId]
            return next
          })
        }
        return
      }

      const savedFeedback = { rating, reason: rating === 'down' ? reason : '' }
      persistMessageFeedback(targetConversationId, messageId, savedFeedback)
      setFeedbackThanksId(messageId)
      window.setTimeout(() => {
        setFeedbackThanksId((current) => current === messageId ? null : current)
      }, 2500)
      setPendingFeedback((current) => {
        const next = { ...current }
        delete next[messageId]
        return next
      })
    } catch {
      // Let the student retry without showing a technical error.
      if (rating === 'up') {
        setPendingFeedback((current) => {
          const next = { ...current }
          delete next[messageId]
          return next
        })
      }
    } finally {
      feedbackSubmittingRef.current.delete(messageId)
      setFeedbackSubmitting((current) => ({ ...current, [messageId]: false }))
    }
  }

  function handleResponseFeedback(messageId, vote) {
    const message = messagesRef.current.find((item) => item.id === messageId)
    if (!message || message.feedback || feedbackSubmittingRef.current.has(messageId)) return
    if (vote === 'down') {
      setPendingFeedback((current) => ({ ...current, [messageId]: 'down' }))
      return
    }
    setPendingFeedback((current) => ({ ...current, [messageId]: 'up' }))
    void sendResponseFeedback(messageId, 'up')
  }

  function handleFeedbackReason(messageId, reason) {
    void sendResponseFeedback(messageId, 'down', reason)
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
              src={`${import.meta.env.BASE_URL}lasu-logo/nika-logo.png`}
              alt="Nika logo"
            />
          </span>
        </div>
        <button
          className="history-new-chat"
          type="button"
          onClick={handleNewChat}
          disabled={isSending}
          tabIndex={sidebarIsVisible ? 0 : -1}
        >
          <svg className="history-new-chat-icon" viewBox="0 0 24 24" aria-hidden="true">
            <path d="M12 5v14M5 12h14" />
          </svg>
          New chat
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
                <svg className="history-chat-icon" viewBox="0 0 24 24" aria-hidden="true">
                  <path d="M7.5 18.5 4 20l1.2-3.6A8 8 0 1 1 7.5 18.5Z" />
                  <path d="M8 10h.01M12 10h.01M16 10h.01" />
                </svg>
                <span className="history-chat-title">{chat.title}</span>
              </button>
              <button
                className="history-delete-button"
                type="button"
                aria-label={`Delete ${chat.title}`}
                onClick={() => handleDeleteConversation(chat.id)}
                disabled={isSending}
                tabIndex={sidebarIsVisible ? 0 : -1}
              >
                <svg viewBox="0 0 24 24" aria-hidden="true">
                  <path d="M6 6l12 12M18 6 6 18" />
                </svg>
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
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <path d="M4 7h16M10 11v6M14 11v6M6 7l1 14h10l1-14M9 7V4h6v3" />
            </svg>
            <span>Clear all chats</span>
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
              <div className="welcome-title-wrap">
                <p className="welcome-title">
                  Hi prospective, new or existing LASU student,
                  <br />
                  I'm <span className="welcome-highlight">Nika.</span>
                </p>
              </div>
              <p className="welcome-caption">
                Your friendly student companion, here to help you navigate life at Lagos State University.
              </p>
              <p className="welcome-question">How can I help you today?</p>
            </div>
          ) : (
            <div className="message-list">
              {messages.map((message) => {
                const content = message.role === 'assistant' && !message.content?.trim()
                  ? 'The assistant could not answer. Please try again.'
                  : message.content
                const savedFeedback = message.feedback
                const downFeedbackSelected = savedFeedback?.rating === 'down'
                  || pendingFeedback[message.id] === 'down'
                const feedbackDisabled = Boolean(savedFeedback || feedbackSubmitting[message.id])

                return (
                  <div
                    className={`message-row message-row--${message.role}`}
                    key={message.id}
                  >
                    <div className={message.role === 'assistant' ? 'assistant-message-content' : undefined}>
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
                      {message.role === 'assistant' && !message.isError && !isSending && savedFeedback && feedbackThanksId === message.id && (
                        <div className="feedback-thanks" role="status" aria-live="polite">
                          Thanks for the feedback
                        </div>
                      )}
                      {message.role === 'assistant' && !message.isError && !isSending && !savedFeedback && (
                        <div className="message-feedback" role="group" aria-label="Rate this response">
                          <button
                            className={`message-feedback-button${savedFeedback?.rating === 'up' || pendingFeedback[message.id] === 'up' ? ' is-selected' : ''}`}
                            type="button"
                            aria-label="Helpful response"
                            aria-pressed={savedFeedback?.rating === 'up' || pendingFeedback[message.id] === 'up'}
                            disabled={feedbackDisabled}
                            onClick={() => handleResponseFeedback(message.id, 'up')}
                          >
                            <svg viewBox="0 0 24 24" aria-hidden="true">
                              <path d="M7 10v11H4a2 2 0 0 1-2-2v-7a2 2 0 0 1 2-2h3Zm0 0 5-8c2.5 0 3.5 2 2.5 4.5L13.5 10H19a3 3 0 0 1 2.9 3.8l-1.7 6A3 3 0 0 1 17.3 22H7" />
                            </svg>
                          </button>
                          <button
                            className={`message-feedback-button${downFeedbackSelected ? ' is-selected' : ''}`}
                            type="button"
                            aria-label="Not a helpful response"
                            aria-pressed={downFeedbackSelected}
                            disabled={feedbackDisabled}
                            onClick={() => handleResponseFeedback(message.id, 'down')}
                          >
                            <svg viewBox="0 0 24 24" aria-hidden="true">
                              <path d="M7 14V3H4a2 2 0 0 0-2 2v7a2 2 0 0 0 2 2h3Zm0 0 5 8c2.5 0 3.5-2 2.5-4.5L13.5 14H19a3 3 0 0 0 2.9-3.8l-1.7-6A3 3 0 0 0 17.3 2H7" />
                            </svg>
                          </button>
                          {downFeedbackSelected && (
                            <div className="message-feedback-followup">
                              <div className="feedback-reasons" role="group" aria-label="Why was this response not helpful?">
                                {FEEDBACK_REASONS.map((reason) => (
                                  <button
                                    className={`feedback-reason${savedFeedback?.reason === reason ? ' is-selected' : ''}`}
                                    key={reason}
                                    type="button"
                                    disabled={feedbackDisabled}
                                    onClick={() => handleFeedbackReason(message.id, reason)}
                                  >
                                    {reason}
                                  </button>
                                ))}
                              </div>
                              <p>This sends the question and answer to the developer to improve Nika.</p>
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  </div>
                )
              })}
              {isSending && !hasReceivedFirstChunk && (
                <div
                className="message-row message-row--assistant typing-row"
                role="status"
                aria-label={statusText}
                >
                  <span className="typing-status" key={statusText}>
                    {statusText}
                    </span>
                    <span className="typing-dots" aria-hidden="true">
                      <span className="typing-dot">.</span>
                      <span className="typing-dot">.</span>
                      <span className="typing-dot">.</span>
                      </span>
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
                  key={question.text}
                  type="button"
                  onClick={() => sendMessage(question.text)}
                  disabled={isSending}
                >
                  <span className={`suggestion-icon-shell suggestion-icon-shell--${question.accent}`}>
                    <SuggestionIcon type={question.icon} />
                  </span>
                  <span className="suggestion-label">{question.text}</span>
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
                <path d="M21 3 10 14M21 3 14 21l-4-7-8-4 19-7Z" />
              </svg>
            </button>
          </form>
          <p className="composer-note">
            Nika is an unofficial AI student assistant and can make mistakes. Please verify important information with official LASU sources.
          </p>
        </section>
      </main>
      </div>
    </div>
  )
}

export default App
