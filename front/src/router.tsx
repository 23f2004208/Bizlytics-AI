import { createBrowserRouter, type RouteObject } from 'react-router'
import { AppLayout, AuthLayout, PublicLayout } from './components/layout/layouts'
import { PublicOnly, RequireAuth, RequireRole } from './components/routing/guards'
import { PageLoader } from './components/ui/Feedback'
import { AdminOverviewPage } from './pages/AdminOverviewPage'
import { AdminSyncHealthPage } from './pages/AdminSyncHealthPage'
import { AddDataPage } from './pages/AddDataPage'
import { AdminUsersPage } from './pages/AdminUsersPage'
import { DataSourceIndexPage } from './pages/DataSourceIndexPage'
import { NotFoundPage, RouteErrorPage } from './pages/ErrorPages'
import { LandingPage } from './pages/LandingPage'
import { LoginPage } from './pages/LoginPage'
import { OnboardingPage } from './pages/OnboardingPage'
import { ProfilePage } from './pages/ProfilePage'
import { RegisterPage } from './pages/RegisterPage'
import { WorkspacePage } from './pages/WorkspacePage'

export const routes: RouteObject[] = [
  {
    errorElement: <RouteErrorPage />,
    // Shown while a lazily loaded page is fetched on the very first navigation.
    hydrateFallbackElement: <PageLoader />,
    children: [
      // Public
      {
        element: <PublicLayout />,
        children: [{ index: true, element: <LandingPage /> }],
      },
      {
        element: <PublicOnly />,
        children: [
          {
            element: <AuthLayout />,
            children: [
              { path: 'login', element: <LoginPage /> },
              { path: 'register', element: <RegisterPage /> },
            ],
          },
        ],
      },
      // Authenticated
      {
        element: <RequireAuth />,
        children: [
          {
            element: <AppLayout />,
            children: [
              { path: 'onboarding', element: <OnboardingPage /> },
              { path: 'onboarding/source', element: <AddDataPage /> },
              // Chart-heavy pages load on demand, so landing/sign-in never download Recharts.
              {
                path: 'dashboard',
                lazy: async () => ({ Component: (await import('./pages/DashboardPage')).DashboardPage }),
              },
              {
                path: 'ml',
                lazy: async () => ({ Component: (await import('./pages/MLAnalyticsPage')).MLAnalyticsPage }),
              },
              {
                path: 'insights',
                lazy: async () => ({ Component: (await import('./pages/AIInsightsPage')).AIInsightsPage }),
              },
              // "Data Source" in the navigation: the one source, or the list when there are several.
              { path: 'data', element: <DataSourceIndexPage /> },
              {
                path: 'data/:dataSourceId',
                lazy: async () => ({ Component: (await import('./pages/DataSourcePage')).DataSourcePage }),
              },
              { path: 'workspace', element: <WorkspacePage /> },
              { path: 'profile', element: <ProfilePage /> },
              {
                // The API enforces the ADMIN role on every /api/admin route; this keeps the pages out of reach too.
                element: <RequireRole role="ADMIN" />,
                children: [
                  { path: 'admin', element: <AdminOverviewPage /> },
                  { path: 'admin/users', element: <AdminUsersPage /> },
                  { path: 'admin/sync', element: <AdminSyncHealthPage /> },
                ],
              },
            ],
          },
        ],
      },
      { path: '*', element: <NotFoundPage /> },
    ],
  },
]

export const router = createBrowserRouter(routes)
