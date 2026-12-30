import { screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it } from 'vitest'
import { fail, mockApi, renderApp } from '../test/mockApi'
import { AddDataPage } from './AddDataPage'

const routes = [
  { path: '/onboarding/source', element: <AddDataPage /> },
  { path: '/data/:id', element: <p>data source page</p> },
]

describe('Add your sales data', () => {
  it('uploads a file without any Google step and opens the new data source', async () => {
    const calls = mockApi({ 'POST /api/data-sources/upload': { data_source: { id: 12 } } })
    const { router } = renderApp(routes, '/onboarding/source')
    const file = new File(['Date,Amount\n25/01/2026,10\n'], 'sales.csv', { type: 'text/csv' })
    await userEvent.upload(await screen.findByLabelText('Sales file'), file)
    await userEvent.click(screen.getByRole('button', { name: 'Upload and analyse' }))
    expect(await screen.findByText('data source page')).toBeInTheDocument()
    expect(router.state.location.pathname).toBe('/data/12')
    const sent = calls.find((call) => call.path === '/api/data-sources/upload')
    expect(sent?.body).toMatchObject({ filename: 'sales.csv', date_order: 'day_first' })
  })

  it('explains how to share a sheet that is not shared', async () => {
    mockApi({
      'POST /api/data-sources/link': fail(403, 'SHEET_NOT_SHARED', "Bizlytics can't open this sheet. In Google Sheets, click Share."),
    })
    renderApp(routes, '/onboarding/source')
    await userEvent.type(
      await screen.findByLabelText('Google Sheet link'),
      'https://docs.google.com/spreadsheets/d/1AbCdEfGhIjKlMnOpQrStUvWxYz/edit#gid=0',
    )
    await userEvent.click(screen.getByRole('button', { name: 'Connect and analyse' }))
    expect(await screen.findByText(/click Share/)).toBeInTheDocument()
  })

  it('refuses something that is not a Google Sheets link before calling the server', async () => {
    const calls = mockApi({})
    renderApp(routes, '/onboarding/source')
    await userEvent.type(await screen.findByLabelText('Google Sheet link'), 'https://example.com/my-sheet')
    await userEvent.click(screen.getByRole('button', { name: 'Connect and analyse' }))
    expect(await screen.findByText(/starts with https:\/\/docs.google.com\/spreadsheets/)).toBeInTheDocument()
    expect(calls).toHaveLength(0)
  })
})
