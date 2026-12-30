// Apply the saved theme before first paint to avoid a light/dark flash.
// A separate file (not an inline script) so the app can be served with `script-src 'self'`.
try {
  var saved = localStorage.getItem('bizlytics-theme')
  var dark = saved === 'dark' || ((!saved || saved === 'system') && window.matchMedia('(prefers-color-scheme: dark)').matches)
  document.documentElement.dataset.theme = dark ? 'dark' : 'light'
} catch {
  // Storage can be unavailable (private mode, blocked cookies): follow the system theme.
  try {
    document.documentElement.dataset.theme = window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'
  } catch {
    // No matchMedia either: the light theme (the :root tokens) is used.
  }
}
