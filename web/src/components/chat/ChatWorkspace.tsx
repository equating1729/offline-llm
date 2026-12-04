import { useRef, useState, useEffect } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import {
  Paperclip,
  Play,
  Square,
  Copy,
  RotateCcw,
  Plus,
  Download,
  ChevronDown,
} from 'lucide-react'

import {
  createConversation,
  getConversation,
  getRuntimeStatus,
  listModels,
  loadModel,
  sendChat,
  sendChatStream,
  unloadModel,
} from '@/lib/api'
import type {
  ChatMessage,
  DocumentSource,
  RegisteredModel,
  RuntimeStatus,
} from '@/types'
import { MessageContent } from '@/components/chat/MessageContent'
import {
  getSettings,
  updateSettings,
  useSettings,
} from '@/store/settingsStore'

const TITLE_MAX_LENGTH = 60

function formatMessageTime(value: string | null): string {
  if (!value) {
    return new Date().toLocaleTimeString([], {
      hour: '2-digit',
      minute: '2-digit',
    })
  }

  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return ''

  return date.toLocaleTimeString([], {
    hour: '2-digit',
    minute: '2-digit',
  })
}

function deriveTitle(text: string): string {
  const cleaned = text.replace(/\s+/g, ' ').trim()
  if (!cleaned) return 'New Conversation'
  if (cleaned.length <= TITLE_MAX_LENGTH) return cleaned
  return `${cleaned.slice(0, TITLE_MAX_LENGTH - 1).trimEnd()}…`
}

export function ChatWorkspace() {
  const settings = useSettings()
  const [searchParams, setSearchParams] = useSearchParams()
  const conversationId = searchParams.get('conversation') ?? ''

  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [input, setInput] = useState('')
  const [generating, setGenerating] = useState(false)
  const [preparing, setPreparing] = useState(false)
  const [models, setModels] = useState<RegisteredModel[]>([])
  const [runtime, setRuntime] = useState<RuntimeStatus | null>(null)
  const [registryLoaded, setRegistryLoaded] = useState(false)
  const [conversationTitle, setConversationTitle] = useState('')
  const [loadingConversation, setLoadingConversation] = useState(false)
  const [error, setError] = useState('')

  const abortControllerRef = useRef<AbortController | null>(null)
  const skipNextLoadRef = useRef<string | null>(null)

  useEffect(() => {
    let cancelled = false

    const loadRegistry = async () => {
      try {
        const [registered, status] = await Promise.all([
          listModels(),
          getRuntimeStatus(),
        ])
        if (cancelled) return

        setModels(registered)
        setRuntime(status)

        const preferred = getSettings().defaultModelId
        const next =
          registered.find((model) => model.id === preferred)?.id ??
          registered[0]?.id ??
          ''
        if (next !== preferred) {
          updateSettings({ defaultModelId: next })
        }
      } catch (err) {
        if (!cancelled) {
          setError(
            err instanceof Error
              ? err.message
              : 'Could not load the model registry.',
          )
        }
      } finally {
        if (!cancelled) setRegistryLoaded(true)
      }
    }

    void loadRegistry()
    return () => {
      cancelled = true
    }
  }, [])

  // Restore the conversation referenced by /workspace?conversation=<id>.
  useEffect(() => {
    let cancelled = false

    if (!conversationId) {
      setMessages([])
      setConversationTitle('')
      setLoadingConversation(false)
      return () => {
        cancelled = true
      }
    }

    // The first send creates a conversation and updates the URL. Its messages
    // are already on screen, so skip the redundant fetch for that id.
    if (skipNextLoadRef.current === conversationId) {
      skipNextLoadRef.current = null
      return () => {
        cancelled = true
      }
    }

    setLoadingConversation(true)
    setError('')

    getConversation(conversationId)
      .then((conversation) => {
        if (cancelled) return
        setConversationTitle(conversation.title)
        setMessages(
          conversation.messages.map((message) => ({
            role: message.role === 'assistant' ? 'ASSISTANT' : 'USER',
            text: message.content,
            time: formatMessageTime(message.created_at),
          })),
        )
      })
      .catch((err) => {
        if (cancelled) return
        setError(
          err instanceof Error
            ? err.message
            : 'Could not load the conversation.',
        )
        setMessages([])
        setConversationTitle('')
      })
      .finally(() => {
        if (!cancelled) setLoadingConversation(false)
      })

    return () => {
      cancelled = true
    }
  }, [conversationId])

  const selectModel = (id: string) => {
    updateSettings({ defaultModelId: id })
  }

  const selectedModel =
    models.find((model) => model.id === settings.defaultModelId) ?? null

  /**
   * Make sure the model chosen in the UI is the one llama-server is serving.
   * Switching models unloads the previous managed instance first.
   */
  const ensureModelLoaded = async (): Promise<void> => {
    if (!settings.defaultModelId) {
      throw new Error(
        'No model is selected. Download or register a model on the Models page first.',
      )
    }

    const status = await getRuntimeStatus()
    setRuntime(status)

    if (
      status.status === 'running' &&
      status.model_id === settings.defaultModelId
    ) {
      return
    }

    if (status.status === 'starting' || status.status === 'stopping') {
      throw new Error('A model is starting or stopping. Try again shortly.')
    }

    if (status.status === 'running' && status.model_id) {
      await unloadModel(status.model_id)
    }

    setPreparing(true)
    try {
      const loaded = await loadModel(settings.defaultModelId)
      setRuntime(loaded)
    } finally {
      setPreparing(false)
    }
  }

  const send = async (
    promptOverride?: string,
    historyOverride?: ChatMessage[],
    mode: 'normal' | 'regenerate' = 'normal',
    targetAssistantIndex?: number,
    replaceAssistantIndex?: number,
  ) => {
    const prompt = (promptOverride ?? input).trim()

    if (!prompt || generating) return

    if (mode === 'regenerate' && !conversationId) {
      setError('Cannot regenerate without a saved conversation.')
      return
    }

    if (mode === 'regenerate' && targetAssistantIndex === undefined) {
      setError('Cannot regenerate without a target assistant turn.')
      return
    }

    const now = new Date().toLocaleTimeString([], {
      hour: '2-digit',
      minute: '2-digit',
    })

    const userMessage: ChatMessage = {
      role: 'USER',
      text: prompt,
      time: now,
    }

    const conversationHistory = historyOverride ?? messages
    // For a new turn the answer is appended. For regeneration the answer is
    // written back into the clicked slot so later turns keep their position.
    const nextMessages = [...conversationHistory, userMessage]
    const assistantSlot =
      mode === 'regenerate' && targetAssistantIndex !== undefined
        ? targetAssistantIndex
        : nextMessages.length
    const previousAssistantText =
      mode === 'regenerate' && targetAssistantIndex !== undefined
        ? (messages[targetAssistantIndex]?.text ?? '')
        : ''

    if (mode === 'regenerate') {
      setMessages((current) => {
        const updated = [...current]
        if (updated[assistantSlot]?.role === 'ASSISTANT') {
          updated[assistantSlot] = { ...updated[assistantSlot], text: '' }
        }
        return updated
      })
    } else {
      setMessages([
        ...nextMessages,
        { role: 'ASSISTANT', text: '', time: now },
      ])
    }

    setInput('')
    setGenerating(true)
    setError('')

    // Create abort controller for this generation request
    const controller = new AbortController()
    abortControllerRef.current = controller

    try {
      // Make sure the selected model is the one actually serving requests.
      await ensureModelLoaded()

      // A new workspace has no id yet. Create the row before the first turn so
      // the URL, the header, and the backend all agree on the conversation.
      let activeConversationId = conversationId
      if (!activeConversationId) {
        const conversation = await createConversation({
          model: selectedModel?.name,
        })
        activeConversationId = conversation.id
        skipNextLoadRef.current = conversation.id
        setConversationTitle(deriveTitle(prompt))
        setSearchParams({ conversation: conversation.id }, { replace: true })
      }

      const requestOptions = {
        temperature: settings.temperature,
        max_tokens: settings.maxTokens,
        top_p: settings.topP,
        sampling_top_k: settings.samplingTopK,
        model_id: settings.defaultModelId,
        conversation_id: activeConversationId,
        persist_user_message: mode !== 'regenerate',
        replace_assistant_index:
          mode === 'regenerate' ? replaceAssistantIndex : undefined,
        use_documents: settings.useDocuments,
        onSources: (sources: DocumentSource[]) => {
          setMessages((current) => {
            const updated = [...current]
            const target = updated[assistantSlot]
            if (target?.role === 'ASSISTANT') {
              updated[assistantSlot] = { ...target, sources }
            }
            return updated
          })
        },
      }

      if (settings.streaming) {
        const contentChunks: string[] = []

        for await (const delta of sendChatStream(
          nextMessages,
          requestOptions,
          controller.signal,
        )) {
          contentChunks.push(delta)

          setMessages((current) => {
            const updated = [...current]
            const target = updated[assistantSlot]

            if (target?.role === 'ASSISTANT') {
              updated[assistantSlot] = {
                ...target,
                text: contentChunks.join(''),
              }
            }

            return updated
          })
        }
      } else {
        const result = await sendChat(
          nextMessages,
          requestOptions,
          controller.signal,
        )

        setMessages((current) => {
          const updated = [...current]
          const target = updated[assistantSlot]

          if (target?.role === 'ASSISTANT') {
            updated[assistantSlot] = {
              ...target,
              text: result.content,
              sources: result.sources,
            }
          }

          return updated
        })
      }
    } catch (err) {
      if (err instanceof Error && err.name === 'AbortError') {
        setMessages((current) => {
          const updated = [...current]
          const target = updated[assistantSlot]

          if (target?.role === 'ASSISTANT') {
            updated[assistantSlot] = {
              ...target,
              text:
                target.text ||
                (mode === 'regenerate'
                  ? previousAssistantText
                  : 'Generation stopped'),
            }
          }

          return updated
        })
      } else {
        setError(
          err instanceof Error ? err.message : 'An unknown error occurred.',
        )
        setMessages((current) => {
          const updated = [...current]
          const target = updated[assistantSlot]

          if (target?.role !== 'ASSISTANT') return current

          if (mode === 'regenerate') {
            // Restore the previous answer so the saved history is not lost.
            updated[assistantSlot] = {
              ...target,
              text: previousAssistantText,
            }
            return updated
          }

          if (!target.text) {
            return updated.slice(0, assistantSlot)
          }

          return updated
        })
      }
    } finally {
      abortControllerRef.current = null
      setPreparing(false)
      setGenerating(false)
    }
  }

  const stopGeneration = () => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort()
    }
  }

  const copy = (text: string) => {
    void navigator.clipboard?.writeText(text)
  }

  const regenerate = (assistantIndex: number) => {
    if (generating) return

    const userIndex = assistantIndex - 1
    const userMessage = messages[userIndex]

    if (userMessage?.role !== 'USER') return

    // The backend addresses answers by their ordinal among assistant messages,
    // not by their position in the rendered list.
    const assistantOrdinal = messages
      .slice(0, assistantIndex)
      .filter((message) => message.role === 'ASSISTANT').length

    const history = messages.slice(0, userIndex)
    void send(
      userMessage.text,
      history,
      'regenerate',
      assistantIndex,
      assistantOrdinal,
    )
  }

  const startNewChat = () => {
    if (generating || preparing) return
    setSearchParams({}, { replace: true })
    setMessages([])
    setConversationTitle('')
    setInput('')
    setError('')
  }

  const exportConversation = () => {
    const text = messages
      .map((message) => `${message.role}: ${message.text}`)
      .join('\n\n')

    const blob = new Blob([text], {
      type: 'text/plain;charset=utf-8',
    })
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')

    link.href = url
    link.download = 'offline-session.txt'
    link.click()
    URL.revokeObjectURL(url)
  }

  return (
    <div className="flex min-h-screen flex-col">
      <header className="border-b rule px-7 py-5 lg:px-9">
        <div className="flex items-start justify-between gap-4">
          <div>
            <div className="editorial-label">
              Workspace / Conversation
            </div>

            <h1 className="mt-2 text-xl font-semibold tracking-tight">
              {conversationTitle ||
                (loadingConversation ? 'Loading…' : 'New Session')}
            </h1>

            <div className="mt-1 mono text-[10px] text-[var(--muted)]">
              {selectedModel
                ? `${selectedModel.quant} · ${selectedModel.context.toLocaleString()} ctx`
                : 'No model selected'}
              {runtime?.status === 'running' &&
              runtime.model_id === settings.defaultModelId
                ? ' · LOADED'
                : ''}
            </div>
          </div>

          <div className="flex items-center gap-2">
            <div className="relative">
              <select
                value={settings.defaultModelId}
                onChange={(event) => selectModel(event.target.value)}
                disabled={generating || preparing || models.length === 0}
                className="max-w-[240px] appearance-none truncate border rule bg-transparent py-2 pl-3 pr-8 mono text-[11px] outline-none disabled:opacity-50"
              >
                {models.length === 0 ? (
                  <option value="">No models registered</option>
                ) : (
                  models.map((model) => (
                    <option key={model.id} value={model.id}>
                      {model.name} · {model.quant}
                    </option>
                  ))
                )}
              </select>

              <ChevronDown
                size={13}
                className="pointer-events-none absolute right-2 top-2.5 text-[var(--muted)]"
              />
            </div>

            <button
              title="New chat"
              onClick={startNewChat}
              disabled={generating || preparing}
              className="flex h-8 items-center gap-2 border rule px-3 text-[10px] uppercase tracking-wider text-[var(--muted)] hover:text-[var(--text)] disabled:opacity-50"
            >
              <Plus size={13} />
              <span className="hidden sm:inline">New chat</span>
            </button>

            <button
              title="Export conversation"
              onClick={exportConversation}
              className="hidden h-8 items-center gap-2 border rule px-3 text-[10px] uppercase tracking-wider sm:flex"
            >
              <Download size={13} />
              Export
            </button>
          </div>
        </div>
      </header>

      {registryLoaded && models.length === 0 && (
        <div className="border-b rule bg-[var(--surface)] px-7 py-3 text-xs text-[var(--muted)] lg:px-9">
          No models registered. Open the{' '}
          <Link to="/models" className="underline">
            Models
          </Link>{' '}
          page to download or register a GGUF file.
        </div>
      )}

      <section className="flex-1 px-7 py-10 lg:px-14">
        {loadingConversation ? (
          <p className="mx-auto max-w-3xl pt-12 text-sm text-[var(--muted)]">
            Loading conversation…
          </p>
        ) : messages.length === 0 ? (
          <Empty />
        ) : (
          <div className="mx-auto max-w-3xl">
            {messages.map((message, index) => (
              <article
                key={index}
                className="fade-in border-b rule py-7 first:pt-0"
              >
                <div className="mb-3 flex justify-between">
                  <div className="editorial-label">
                    {message.role}
                  </div>

                  <span className="mono text-[10px] text-[var(--muted)]">
                    {message.time}
                  </span>
                </div>

                <MessageContent content={message.text} className="prose-local whitespace-pre-wrap text-[15px] leading-7" />

                {message.sources && message.sources.length > 0 && (
                  <div className="mt-4 border-t rule pt-3">
                    <div className="editorial-label mb-2">Sources</div>

                    <ul className="space-y-1">
                      {message.sources.map((source) => (
                        <li
                          key={source.n}
                          title={source.snippet}
                          className="mono text-[10px] text-[var(--muted)]"
                        >
                          [{source.n}] {source.document_name}
                          {source.page ? ` · p.${source.page}` : ''}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

                {message.role === 'ASSISTANT' && message.text && (
                  <div className="mt-5 flex gap-2">
                    <button
                      onClick={() => copy(message.text)}
                      className="flex items-center gap-1 border rule px-2 py-1 text-[9px] tracking-wider text-[var(--muted)]"
                    >
                      <Copy size={11} />
                      COPY
                    </button>

                    <button
                      onClick={() => regenerate(index)}
                      disabled={generating}
                      className="flex items-center gap-1 border rule px-2 py-1 text-[9px] tracking-wider text-[var(--muted)] disabled:opacity-50"
                    >
                      <RotateCcw size={11} />
                      REGENERATE
                    </button>
                  </div>
                )}

                {generating && message.role === 'ASSISTANT' && !message.text && (
                  <div className="mt-5 text-sm text-[var(--muted)]">
                    {preparing ? 'Loading model…' : 'Generating...'}
                  </div>
                )}
              </article>
            ))}

            {generating && (
              <div className="mt-6 mono text-[10px] text-[var(--accent)]">
                {selectedModel?.name ?? 'No model'} ·{' '}
                <span className="inline-block animate-pulse">
                  {preparing ? 'LOADING MODEL' : '● GENERATING'}
                </span>
              </div>
            )}
          </div>
        )}
      </section>

      <div className="sticky bottom-0 bg-[var(--bg)] px-7 pb-6 pt-2 lg:px-14">
        <div className="mx-auto max-w-3xl border rule bg-[var(--surface)]">
          <textarea
            value={input}
            onChange={(event) => setInput(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === 'Enter' && !event.shiftKey) {
                event.preventDefault()
                void send()
              }
            }}
            rows={3}
            placeholder="Write a prompt..."
            className="w-full resize-none bg-transparent p-4 text-sm outline-none placeholder:text-[var(--muted)]"
          />

          <div className="flex items-center justify-between border-t rule px-3 py-2">
            <div className="flex items-center gap-3">
              <button
                type="button"
                title="Answer from my documents"
                aria-label="Use documents as context"
                aria-pressed={settings.useDocuments}
                onClick={() =>
                  updateSettings({ useDocuments: !settings.useDocuments })
                }
                className={`flex h-7 items-center gap-1.5 px-1.5 hover:text-[var(--text)] ${
                  settings.useDocuments
                    ? 'text-[var(--text)]'
                    : 'text-[var(--muted)]'
                }`}
              >
                <Paperclip size={15} />
                <span className="mono text-[9px] tracking-wider">
                  {settings.useDocuments ? 'DOCS ON' : 'DOCS OFF'}
                </span>
              </button>

              <span className="hidden mono text-[9px] text-[var(--muted)] sm:inline">
                SHIFT + ENTER&nbsp; NEW LINE
              </span>

              <span className="hidden mono text-[9px] text-[var(--muted)] sm:inline">
                ENTER&nbsp; RUN
              </span>
            </div>

            {generating ? (
              <button
                onClick={stopGeneration}
                className="flex items-center gap-2 bg-[var(--text)] px-3 py-1.5 text-[10px] text-[var(--bg)]"
              >
                <Square size={11} fill="currentColor" />
                STOP
              </button>
            ) : (
              <button
                onClick={() => void send()}
                disabled={!input.trim()}
                className="flex items-center gap-2 bg-[var(--accent)] px-3 py-1.5 text-[10px] text-[var(--bg)] disabled:opacity-50"
              >
                <Play size={11} fill="currentColor" />
                RUN
              </button>
            )}
          </div>

          {error && (
            <div
              role="alert"
              className="border-t rule px-4 py-2 text-xs text-red-500"
            >
              {error}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

function Empty() {
  return (
    <div className="mx-auto max-w-3xl pt-12 lg:pt-20">
      <div className="editorial-label">Private runtime</div>

      <h2 className="mt-3 text-4xl font-semibold leading-[.95] tracking-[-.045em] sm:text-6xl">
        LOCAL
        <br />
        INTELLIGENCE
      </h2>

      <p className="mt-7 max-w-lg text-sm leading-6 text-[var(--muted)]">
        A private language model running entirely on this machine.
      </p>

      <div className="mt-12 border-t rule">
        {[
          ['01', 'SUMMARIZE', 'Summarize a document or long-form text'],
          ['02', 'ANALYZE', 'Examine arguments, concepts, or technical material'],
          ['03', 'WRITE', 'Draft, rewrite, or improve text'],
          ['04', 'ASK', 'Query the local language model'],
        ].map((item) => (
          <div
            key={item[0]}
            className="grid grid-cols-[34px_130px_1fr] items-center gap-4 border-b rule py-5 text-sm"
          >
            <span className="mono text-[10px] text-[var(--muted)]">
              {item[0]}
            </span>
            <span className="mono text-[10px]">{item[1]}</span>
            <span className="text-[var(--muted)]">{item[2]}</span>
          </div>
        ))}
      </div>
    </div>
  )
}