import { screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { adminSession, mockApi, ownerSession, renderApp } from '../../test/mockApi'
import type { Session } from '../../types/api'
import { AppLayout } from './layouts'

function renderLayout(session: Session, entry: string) {
  return renderApp(
    [
      { element: <AppLayout />, children: [{ path: '*', element: <p>page content</p> }] },
      { path: '/login', element: <p>login page</p> },
    ],
    entry,
    session,
  )
}

const mainNav = () => within(screen.getByRole('navigation', { name: 'Main' }))
const labels = () => [
  ...mainNav().getAllByRole('link').map((link) => link.textContent),
  ...mainNav().getAllByRole('button').map((button) => button.textContent),
]

afterEach(() => vi.unstubAllGlobals())

describe('application navigation', () => {
  it('gives a business user Dashboard, ML Analytics, AI Insights, Data Source, Profile and Logout', () => {
    renderLayout(ownerSession, '/dashboard')
    expect(labels()).toEqual(['Dashboard', 'ML Analytics', 'AI Insights', 'Data Source', 'Profile', 'Logout'])
    expect(mainNav().getAllByRole('link').map((link) => link.getAttribute('href'))).toEqual([
      '/dashboard', '/ml', '/insights', '/data', '/profile',
    ])  // prettier-ignore
    expect(mainNav().getByRole('link', { name: 'Dashboard' })).toHaveAttribute('aria-current', 'page')
  })

  it('gives an administrator Overview, Users, Sync Health and Logout', () => {
    renderLayout(adminSession, '/admin/users')
    expect(labels()).toEqual(['Overview', 'Users', 'Sync Health', 'Logout'])
    expect(mainNav().getAllByRole('link').map((link) => link.getAttribute('href'))).toEqual(['/admin', '/admin/users', '/admin/sync'])
    // "Overview" is /admin exactly, so it is not highlighted on /admin/users.
    expect(mainNav().getByRole('link', { name: 'Users' })).toHaveAttribute('aria-current', 'page')
    expect(mainNav().getByRole('link', { name: 'Overview' })).not.toHaveAttribute('aria-current')
  })

  it('keeps Data Source highlighted on a data source page', () => {
    renderLayout(ownerSession, '/data/7')
    expect(mainNav().getByRole('link', { name: 'Data Source' })).toHaveAttribute('aria-current', 'page')
  })

  it.each([
    ['a business user', ownerSession, '/dashboard'],
    ['an administrator', adminSession, '/admin'],
  ])('has no inventory, stock or supplier section for %s', (_who, session, entry) => {
    renderLayout(session, entry)
    expect(screen.getByRole('banner')).not.toHaveTextContent(/inventory|stock|supplier|warehouse|purchase order|restock/i)
  })

  it('logs out and returns to the sign-in page', async () => {
    mockApi({})
    const { auth } = renderLayout(ownerSession, '/dashboard')
    await userEvent.click(mainNav().getByRole('button', { name: 'Logout' }))
    expect(auth.logout).toHaveBeenCalledTimes(1)
    expect(await screen.findByText('login page')).toBeInTheDocument()
  })

  it('offers the same entries in the mobile menu', async () => {
    renderLayout(ownerSession, '/dashboard')
    await userEvent.click(screen.getByRole('button', { name: 'Toggle menu' }))
    const mobile = within(screen.getByRole('navigation', { name: 'Mobile' }))
    expect([...mobile.getAllByRole('link'), ...mobile.getAllByRole('button')].map((item) => item.textContent)).toEqual([
      'Dashboard', 'ML Analytics', 'AI Insights', 'Data Source', 'Profile', 'Logout',
    ])  // prettier-ignore
  })
})
