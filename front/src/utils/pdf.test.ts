import { describe, expect, it } from 'vitest'
import { buildPdf } from './pdf'

describe('buildPdf', () => {
  it('writes a cross-reference table that points at every object', async () => {
    const page = { jpeg: new Uint8Array([0xff, 0xd8, 0xff, 0xd9]), width: 10, height: 20 }
    const blob = buildPdf([page, page], 'बेकरी report')
    const bytes = await new Promise<ArrayBuffer>((resolve) => {
      const reader = new FileReader()
      reader.onload = () => resolve(reader.result as ArrayBuffer)
      reader.readAsArrayBuffer(blob)
    })
    // One character per byte, so string positions are byte offsets.
    const text = Array.from(new Uint8Array(bytes), (b) => String.fromCharCode(b)).join('')

    expect(blob.type).toBe('application/pdf')
    expect(text.startsWith('%PDF-1.4')).toBe(true)
    expect(text).toContain('/Count 2')
    const offsets = [...text.matchAll(/^(\d{10}) 00000 n $/gm)].map((match) => Number(match[1]))
    expect(offsets).toHaveLength(9)
    offsets.forEach((offset, i) => expect(text.slice(offset).startsWith(`${i + 1} 0 obj`)).toBe(true))
    const xref = Number(/startxref\n(\d+)/.exec(text)?.[1])
    expect(text.slice(xref).startsWith('xref')).toBe(true)
  })
})
