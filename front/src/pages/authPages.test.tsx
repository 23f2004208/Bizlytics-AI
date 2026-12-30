import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { createMemoryRouter, RouterProvider } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { AuthContext, type AuthContextValue } from '../hooks/useAuth'
import { ApiError } from '../services/apiClient'
import { LoginPage } from './LoginPage'
import { RegisterPage } from './RegisterPage'

function renderPage(element: React.ReactElement, value: Partial<AuthContextValue>) {
  const context: AuthContextValue = {
    status: 'anonymous',
    session: null,
    login: vi.fn(),
    register: vi.fn(),
    logout: vi.fn(),
    refresh: vi.fn(),
    setSession: vi.fn(),
    ...value,
  }
  const router = createMemoryRouter([{ path: '/', element }], { initialEntries: ['/'] })
  render(
    <AuthContext.Provider value={context}>
      <RouterProvider router={router} />
    </AuthContext.Provider>,
  )
  return context
}

afterEach(() => vi.restoreAllMocks())

describe('RegisterPage', () => {
  it('validates fields before calling the API', async () => {
    const register = vi.fn()
    renderPage(<RegisterPage />, { register })
    await userEvent.type(screen.getByLabelText('Work email'), 'not-an-email')
    await userEvent.type(screen.getByLabelText('Password'), 'letters-only')
    await userEvent.click(screen.getByRole('button', { name: 'Create account' }))

    expect(register).not.toHaveBeenCalled()
    expect(screen.getAllByText('This field is required.')).toHaveLength(2)
    expect(screen.getByText('Enter a valid email address.')).toBeInTheDocument()
    expect(screen.getByText('Password must contain at least one letter and one number.')).toBeInTheDocument()
  })

  it('submits the form and shows a duplicate-email error on the email field', async () => {
    const register = vi
      .fn()
      .mockRejectedValue(new ApiError(409, 'EMAIL_ALREADY_REGISTERED', 'An account with this email already exists.'))
    renderPage(<RegisterPage />, { register })
    await userEvent.type(screen.getByLabelText('Full name'), 'Olivia Owner')
    await userEvent.type(screen.getByLabelText('Business name'), "Olivia's Bakery")
    await userEvent.type(screen.getByLabelText('Work email'), 'olivia@example.com')
    await userEvent.type(screen.getByLabelText('Password'), 'Sales2026!')
    await userEvent.selectOptions(screen.getByLabelText(/Business type/), 'Retail')
    await userEvent.click(screen.getByRole('button', { name: 'Create account' }))

    expect(register).toHaveBeenCalledWith({
      full_name: 'Olivia Owner',
      business_name: "Olivia's Bakery",
      email: 'olivia@example.com',
      password: 'Sales2026!',
      business_type: 'Retail',
    })
    expect(await screen.findByText('An account with this email already exists.')).toBeInTheDocument()
  })
})

describe('LoginPage', () => {
  it('shows the server message for wrong credentials and never reveals which part was wrong', async () => {
    const login = vi.fn().mockRejectedValue(new ApiError(401, 'INVALID_CREDENTIALS', 'Incorrect email or password.'))
    renderPage(<LoginPage />, { login })
    await userEvent.type(screen.getByLabelText('Email'), 'olivia@example.com')
    await userEvent.type(screen.getByLabelText('Password'), 'wrong-password1')
    await userEvent.click(screen.getByRole('button', { name: 'Sign in' }))

    expect(login).toHaveBeenCalledWith({ email: 'olivia@example.com', password: 'wrong-password1' })
    expect(await screen.findByRole('alert')).toHaveTextContent('Incorrect email or password.')
  })

  it('can reveal the typed password', async () => {
    renderPage(<LoginPage />, {})
    const password = screen.getByLabelText('Password')
    expect(password).toHaveAttribute('type', 'password')
    await userEvent.click(screen.getByRole('button', { name: 'Show password' }))
    expect(password).toHaveAttribute('type', 'text')
  })
})
