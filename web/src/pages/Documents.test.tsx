import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  deleteDocument,
  getDocument,
  getEmbeddingStatus,
  listDocuments,
  reindexDocument,
  setDocumentEnabled,
  uploadDocument,
} from '@/lib/api'
import type { DocumentRecord, EmbeddingStatus } from '@/types'
import Documents from './Documents'

vi.mock('@/lib/api', () => ({
  deleteDocument: vi.fn(),
  getDocument: vi.fn(),
  getEmbeddingStatus: vi.fn(),
  listDocuments: vi.fn(),
  reindexDocument: vi.fn(),
  setDocumentEnabled: vi.fn(),
  uploadDocument: vi.fn(),
}))

function doc(overrides: Partial<DocumentRecord>): DocumentRecord {
  return {
    id: 'doc-1',
    name: 'plants.pdf',
    type: 'PDF',
    size: 2048,
    status: 'INDEXED',
    error: null,
    pages: 3,
    chunks: 7,
    embedding: 'nomic-embed',
    stale: false,
    enabled: true,
    created_at: '2026-11-28T10:00:00Z',
    updated_at: '2026-11-28T10:00:00Z',
    ...overrides,
  }
}

const EMBEDDING: EmbeddingStatus = {
  status: 'unloaded',
  configured: true,
  configured_model: 'nomic-embed',
  external: false,
  model: null,
  port: null,
  pid: null,
  base_url: null,
  error: null,
  settings: {
    context: 512,
    pooling: 'mean',
    batch_size: 16,
    gpu_layers: null,
    threads: null,
  },
  warnings: [],
}

beforeEach(() => {
  vi.clearAllMocks()
  vi.mocked(listDocuments).mockResolvedValue([doc({})])
  vi.mocked(getEmbeddingStatus).mockResolvedValue(EMBEDDING)
  vi.mocked(getDocument).mockResolvedValue({
    ...doc({}),
    chunk_preview: [
      { index: 0, page: 1, text: 'Chlorophyll absorbs sunlight.' },
    ],
  })
  vi.mocked(uploadDocument).mockResolvedValue(doc({ status: 'PROCESSING' }))
  vi.mocked(deleteDocument).mockResolvedValue({
    success: true,
    deleted_id: 'doc-1',
  })
  vi.mocked(reindexDocument).mockResolvedValue(doc({ status: 'PROCESSING' }))
  vi.mocked(setDocumentEnabled).mockResolvedValue(doc({ enabled: false }))
})

afterEach(() => {
  vi.restoreAllMocks()
})

describe('Documents page', () => {
  it('lists documents from the backend with their status', async () => {
    vi.mocked(listDocuments).mockResolvedValue([
      doc({}),
      doc({
        id: 'doc-2',
        name: 'broken.pdf',
        status: 'ERROR',
        error: 'No extractable text found.',
      }),
      doc({ id: 'doc-3', name: 'old.txt', type: 'TXT', stale: true }),
    ])

    render(<Documents />)

    expect(await screen.findByText('plants.pdf')).toBeInTheDocument()
    expect(screen.getAllByText('2 KB')).toHaveLength(3)
    expect(screen.getAllByText('INDEXED')).toHaveLength(1)
    expect(screen.getAllByText(/No extractable text found\./).length).toBeGreaterThan(0)
    expect(screen.getByText(/STALE/)).toBeInTheDocument()
  })

  it('shows an empty state', async () => {
    vi.mocked(listDocuments).mockResolvedValue([])
    render(<Documents />)
    expect(await screen.findByText(/No documents yet/)).toBeInTheDocument()
  })

  it('warns when no embedding model is configured', async () => {
    vi.mocked(getEmbeddingStatus).mockResolvedValue({
      ...EMBEDDING,
      configured: false,
      configured_model: null,
    })
    render(<Documents />)
    expect(await screen.findByRole('alert')).toHaveTextContent(
      'EMBEDDING_MODEL_FILE',
    )
  })

  it('shows configuration warnings from the embedding status', async () => {
    vi.mocked(getEmbeddingStatus).mockResolvedValue({
      ...EMBEDDING,
      warnings: ['CHUNK_SIZE=2000 characters may exceed EMBEDDING_CONTEXT=128 tokens.'],
    })
    render(<Documents />)
    expect(await screen.findByRole('note')).toHaveTextContent('CHUNK_SIZE=2000')
  })

  it('uploads picked files and refreshes the list', async () => {
    const { container } = render(<Documents />)
    await screen.findByText('plants.pdf')
    const before = vi.mocked(listDocuments).mock.calls.length

    const file = new File(['hello'], 'notes.txt', { type: 'text/plain' })
    const input = container.querySelector('input[type="file"]') as HTMLInputElement
    fireEvent.change(input, { target: { files: [file] } })

    await waitFor(() => expect(uploadDocument).toHaveBeenCalledWith(file))
    await waitFor(() =>
      expect(vi.mocked(listDocuments).mock.calls.length).toBeGreaterThan(before),
    )
  })

  it('shows the server message when an upload is rejected', async () => {
    vi.mocked(uploadDocument).mockRejectedValue(
      new Error('This file is already in the knowledge base as plants.pdf.'),
    )
    const { container } = render(<Documents />)
    await screen.findByText('plants.pdf')

    const file = new File(['x'], 'dup.pdf')
    fireEvent.change(container.querySelector('input[type="file"]') as HTMLInputElement, {
      target: { files: [file] },
    })

    expect(await screen.findByRole('status')).toHaveTextContent(
      'dup.pdf: This file is already in the knowledge base',
    )
  })

  it('deletes a document after confirmation', async () => {
    vi.spyOn(window, 'confirm').mockReturnValue(true)
    render(<Documents />)
    await screen.findByText('plants.pdf')

    fireEvent.click(screen.getByRole('button', { name: 'Delete plants.pdf' }))

    await waitFor(() => expect(deleteDocument).toHaveBeenCalledWith('doc-1'))
  })

  it('does not delete when the confirmation is declined', async () => {
    vi.spyOn(window, 'confirm').mockReturnValue(false)
    render(<Documents />)
    await screen.findByText('plants.pdf')

    fireEvent.click(screen.getByRole('button', { name: 'Delete plants.pdf' }))

    expect(deleteDocument).not.toHaveBeenCalled()
  })

  it('re-indexes a document', async () => {
    render(<Documents />)
    await screen.findByText('plants.pdf')

    fireEvent.click(screen.getByRole('button', { name: 'Re-index plants.pdf' }))

    await waitFor(() => expect(reindexDocument).toHaveBeenCalledWith('doc-1'))
  })

  it('opens a document, previews chunks, and toggles context use', async () => {
    render(<Documents />)
    fireEvent.click(await screen.findByRole('button', { name: 'Open plants.pdf' }))

    expect(
      await screen.findByText('Chlorophyll absorbs sunlight.'),
    ).toBeInTheDocument()
    const dialogArea = screen.getByText('EMBEDDING').parentElement as HTMLElement
    expect(within(dialogArea).getByText('EMBEDDING')).toBeInTheDocument()
    expect(screen.getByText('nomic-embed')).toBeInTheDocument()

    const toggle = screen.getByRole('switch', { name: 'Use as context' })
    expect(toggle).toHaveAttribute('aria-checked', 'true')
    fireEvent.click(toggle)

    await waitFor(() =>
      expect(setDocumentEnabled).toHaveBeenCalledWith('doc-1', false),
    )
  })

  it('shows the indexing error inside the document panel', async () => {
    vi.mocked(listDocuments).mockResolvedValue([
      doc({ status: 'ERROR', error: 'No embedding model configured.' }),
    ])
    render(<Documents />)
    fireEvent.click(await screen.findByRole('button', { name: 'Open plants.pdf' }))

    expect(
      (await screen.findAllByText('No embedding model configured.')).length,
    ).toBeGreaterThan(0)
  })
})
