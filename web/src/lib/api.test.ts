import { afterEach, describe, expect, it, vi } from 'vitest'

import { sendChat, sendChatStream, uploadDocument } from './api'

function sseResponse(frames: string[]): Response {
  const encoder = new TextEncoder()
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const frame of frames) controller.enqueue(encoder.encode(frame))
      controller.close()
    },
  })
  return new Response(body, {
    status: 200,
    headers: { 'Content-Type': 'text/event-stream' },
  })
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('sendChatStream with retrieval', () => {
  it('reports sources without leaking them into the text', async () => {
    const sources = [
      {
        n: 1,
        document_id: 'doc-1',
        document_name: 'plants.pdf',
        page: 3,
        chunk_index: 0,
        score: 0.8,
        snippet: 'Chlorophyll absorbs sunlight.',
      },
    ]
    const fetchMock = vi.fn().mockResolvedValue(
      sseResponse([
        `data: ${JSON.stringify({ sources })}\n\n`,
        `data: ${JSON.stringify({ content: 'Plants ' })}\n\n`,
        `data: ${JSON.stringify({ content: 'use light [1].' })}\n\n`,
        'data: [DONE]\n\n',
      ]),
    )
    vi.stubGlobal('fetch', fetchMock)

    const onSources = vi.fn()
    const deltas: string[] = []
    for await (const delta of sendChatStream(
      [{ role: 'USER', text: 'What does chlorophyll do?', time: '' }],
      { use_documents: true, onSources },
    )) {
      deltas.push(delta)
    }

    expect(deltas.join('')).toBe('Plants use light [1].')
    expect(onSources).toHaveBeenCalledTimes(1)
    expect(onSources).toHaveBeenCalledWith(sources)

    expect(String(fetchMock.mock.calls[0][0])).toContain('/api/rag/chat/stream')
    const sent = JSON.parse(fetchMock.mock.calls[0][1].body as string)
    expect(sent.use_documents).toBeUndefined()
    expect(sent.messages).toEqual([
      { role: 'user', content: 'What does chlorophyll do?' },
    ])
  })

  it('works unchanged when the backend sends no sources', async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValue(
        sseResponse([
          `data: ${JSON.stringify({ content: 'Hi' })}\n\n`,
          'data: [DONE]\n\n',
        ]),
      )
    vi.stubGlobal('fetch', fetchMock)

    const onSources = vi.fn()
    const deltas: string[] = []
    for await (const delta of sendChatStream([{ role: 'USER', text: 'x', time: '' }], {
      onSources,
    })) {
      deltas.push(delta)
    }

    expect(deltas).toEqual(['Hi'])
    expect(onSources).not.toHaveBeenCalled()
    // Plain chat keeps using the original endpoint.
    expect(String(fetchMock.mock.calls[0][0])).toMatch(/\/api\/chat\/stream$/)
  })
})

describe('sendChat endpoint selection', () => {
  const ok = () =>
    new Response(JSON.stringify({ content: 'hi' }), {
      status: 200,
      headers: { 'Content-Type': 'application/json' },
    })
  const message = [{ role: 'USER' as const, text: 'x', time: '' }]

  it('uses the plain endpoint by default', async () => {
    const fetchMock = vi.fn().mockResolvedValue(ok())
    vi.stubGlobal('fetch', fetchMock)
    await sendChat(message, {})
    expect(String(fetchMock.mock.calls[0][0])).toMatch(/\/api\/chat$/)
  })

  it('uses the RAG endpoint and sends top_k when documents are on', async () => {
    const fetchMock = vi.fn().mockResolvedValue(ok())
    vi.stubGlobal('fetch', fetchMock)
    await sendChat(message, { use_documents: true, top_k: 3 })
    expect(String(fetchMock.mock.calls[0][0])).toMatch(/\/api\/rag\/chat$/)
    expect(JSON.parse(fetchMock.mock.calls[0][1].body as string).top_k).toBe(3)
  })
})

describe('uploadDocument', () => {
  it('posts the file as multipart form data', async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ id: 'doc-1', status: 'PROCESSING' }), {
        status: 202,
        headers: { 'Content-Type': 'application/json' },
      }),
    )
    vi.stubGlobal('fetch', fetchMock)

    const file = new File(['hello'], 'notes.txt', { type: 'text/plain' })
    const result = await uploadDocument(file)

    expect(result.id).toBe('doc-1')
    const [url, init] = fetchMock.mock.calls[0]
    expect(String(url)).toContain('/api/documents')
    expect(init.method).toBe('POST')
    expect(init.body).toBeInstanceOf(FormData)
    expect((init.body as FormData).get('file')).toBeInstanceOf(File)
    // The browser must set the multipart boundary itself.
    expect(init.headers?.['Content-Type']).toBeUndefined()
  })
})
