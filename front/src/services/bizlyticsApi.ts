import type {
  AdminOverview,
  AdminUser,
  AdminUserDetail,
  AIInsights,
  AnomalyResult,
  AskAnswer,
  BasketResult,
  Breakdown,
  Capabilities,
  DashboardSummary,
  DatasetPreview,
  DatasetProfile,
  Distribution,
  ForecastMetrics,
  ForecastResult,
  Granularity,
  MappingState,
  MlResult,
  Page,
  ProcessingSummary,
  ProductsResult,
  QualityReport,
  RejectedRows,
  SalesTrend,
  SegmentationResult,
  SyncHealthRow,
  SyncState,
  SyncStatus,
  DataSource,
  DateOrder,
  LoginPayload,
  ProfileUpdatePayload,
  RegisterPayload,
  Session,
} from '../types/api'
import { api } from './apiClient'

export const authService = {
  register: (payload: RegisterPayload) => api.post<Session>('/api/auth/register', payload),
  login: (payload: LoginPayload) => api.post<Session>('/api/auth/login', payload),
  logout: () => api.post<void>('/api/auth/logout'),
  me: (signal?: AbortSignal) => api.get<Session>('/api/auth/me', { signal }),
  updateProfile: (payload: ProfileUpdatePayload) => api.patch<Session>('/api/profile', payload),
}

/** A file's bytes as base64, for the JSON upload endpoints. */
export async function fileToBase64(file: Blob): Promise<string> {
  const bytes = new Uint8Array(await file.arrayBuffer())
  let binary = ''
  for (let i = 0; i < bytes.length; i += 0x8000) binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000))
  return btoa(binary)
}

export const dataSourceService = {
  /** A Google Sheet shared as "Anyone with the link" — no Google sign-in. Imports it straight away. */
  connectLink: (url: string, options: { name?: string; dateOrder?: DateOrder } = {}) =>
    api.post<DatasetPreview>('/api/data-sources/link', { url, name: options.name || undefined, date_order: options.dateOrder ?? 'auto' }),
  /** A CSV or Excel file as a new data source. Imports it straight away. */
  upload: async (file: File, options: { name?: string; dateOrder?: DateOrder } = {}) =>
    api.post<DatasetPreview>('/api/data-sources/upload', {
      filename: file.name,
      content_base64: await fileToBase64(file),
      name: options.name || undefined,
      date_order: options.dateOrder ?? 'auto',
    }),
  /** A new version of an uploaded file: compared with the stored copy like a sync. */
  uploadNewVersion: async (id: number, file: File) =>
    api.post<DatasetPreview>(`/api/data-sources/${id}/upload`, { filename: file.name, content_base64: await fileToBase64(file) }),
  list: (signal?: AbortSignal) => api.get<DataSource[]>('/api/data-sources', { signal }),
  get: (id: number, signal?: AbortSignal) => api.get<DataSource>(`/api/data-sources/${id}`, { signal }),
  runImport: (id: number) => api.post<DatasetPreview>(`/api/data-sources/${id}/import`),
  preview: (id: number, signal?: AbortSignal) =>
    api.get<DatasetPreview>(`/api/data-sources/${id}/preview`, { signal }),
  remove: (id: number) => api.delete(`/api/data-sources/${id}`),
}

export const datasetService = {
  profile: (id: number, signal?: AbortSignal) => api.get<DatasetProfile>(`/api/data-sources/${id}/profile`, { signal }),
  quality: (id: number, signal?: AbortSignal) => api.get<QualityReport>(`/api/data-sources/${id}/quality`, { signal }),
  mapping: (id: number, signal?: AbortSignal) => api.get<MappingState>(`/api/data-sources/${id}/mapping`, { signal }),
  updateMapping: (id: number, overrides: Record<string, string | null>) =>
    api.put<MappingState>(`/api/data-sources/${id}/mapping`, { overrides }),
  rejectedRows: (id: number, signal?: AbortSignal) =>
    api.get<RejectedRows>(`/api/data-sources/${id}/rejected-rows`, { query: { limit: 100 }, signal }),
  process: (id: number) => api.post<ProcessingSummary>(`/api/data-sources/${id}/process`),
}

/** `dataSourceId` null/undefined means "the most recently analysed data source". */
type SourceId = number | null | undefined

export const analyticsService = {
  capabilities: (dataSourceId: SourceId, signal?: AbortSignal) =>
    api.get<Capabilities>('/api/ml/capabilities', { query: { data_source_id: dataSourceId }, signal }),
  summary: (dataSourceId: SourceId, signal?: AbortSignal) =>
    api.get<DashboardSummary>('/api/dashboard/summary', { query: { data_source_id: dataSourceId }, signal }),
  salesTrend: (dataSourceId: SourceId, granularity: Granularity, signal?: AbortSignal) =>
    api.get<SalesTrend>('/api/dashboard/sales-trend', {
      query: { data_source_id: dataSourceId, granularity },
      signal,
    }),
  breakdown: (
    kind: 'products' | 'categories' | 'locations' | 'customers',
    dataSourceId: SourceId,
    signal?: AbortSignal,
  ) => api.get<Breakdown>(`/api/dashboard/${kind}`, { query: { data_source_id: dataSourceId, limit: 10 }, signal }),
  distribution: (dataSourceId: SourceId, signal?: AbortSignal) =>
    api.get<Distribution>('/api/dashboard/distribution', { query: { data_source_id: dataSourceId }, signal }),
}

export interface ForecastOptions {
  horizon?: number | null
  model?: string
  productId?: number | null
  force?: boolean
}

export interface BasketOptions {
  minConfidence?: number | null
  minLift?: number | null
  force?: boolean
}

/**
 * ML analytics. `get*` never trains anything: it returns the stored result, or status
 * NOT_RUN. `run*` queues the analysis (202) or returns a stored result that already
 * answers the request (200); either way the response has the same shape.
 */
export const mlService = {
  forecast: (dataSourceId: SourceId, productId: number | null, signal?: AbortSignal) =>
    api.get<MlResult<ForecastResult, ForecastMetrics>>('/api/ml/forecast', {
      query: { data_source_id: dataSourceId, product_id: productId },
      signal,
    }),
  runForecast: (dataSourceId: SourceId, options: ForecastOptions = {}) =>
    api.post<MlResult<ForecastResult, ForecastMetrics>>('/api/ml/forecast', {
      data_source_id: dataSourceId ?? null,
      horizon: options.horizon ?? null,
      model: options.model ?? 'auto',
      product_id: options.productId ?? null,
      force: options.force ?? false,
    }),
  anomalies: (dataSourceId: SourceId, method: string, signal?: AbortSignal) =>
    api.get<MlResult<AnomalyResult>>('/api/ml/anomalies', { query: { data_source_id: dataSourceId, method }, signal }),
  products: (dataSourceId: SourceId, signal?: AbortSignal) =>
    api.get<MlResult<ProductsResult>>('/api/ml/products', { query: { data_source_id: dataSourceId, limit: 20 }, signal }),
  marketBasket: (dataSourceId: SourceId, signal?: AbortSignal) =>
    api.get<MlResult<BasketResult>>('/api/ml/market-basket', { query: { data_source_id: dataSourceId }, signal }),
  runMarketBasket: (dataSourceId: SourceId, options: BasketOptions = {}) =>
    api.post<MlResult<BasketResult>>('/api/ml/market-basket', {
      data_source_id: dataSourceId ?? null,
      min_confidence: options.minConfidence ?? null,
      min_lift: options.minLift ?? null,
      force: options.force ?? false,
    }),
  segmentation: (dataSourceId: SourceId, signal?: AbortSignal) =>
    api.get<MlResult<SegmentationResult>>('/api/ml/customer-segmentation', { query: { data_source_id: dataSourceId }, signal }),
  runSegmentation: (dataSourceId: SourceId, options: { force?: boolean } = {}) =>
    api.post<MlResult<SegmentationResult>>('/api/ml/customer-segmentation', {
      data_source_id: dataSourceId ?? null,
      force: options.force ?? false,
    }),
}

/** Synchronisation of one data source. `syncNow` answers at once; poll `state` until it is no longer SYNCING. */
export const syncService = {
  state: (id: number, signal?: AbortSignal) => api.get<SyncState>(`/api/data-sources/${id}/sync`, { signal }),
  syncNow: (id: number) => api.post<SyncState>(`/api/data-sources/${id}/sync`),
  disconnect: (id: number) => api.post<DataSource>(`/api/data-sources/${id}/disconnect`),
  reconnect: (id: number) => api.post<DataSource>(`/api/data-sources/${id}/reconnect`),
}

/**
 * AI insights. `insights` never prepares anything (status NOT_RUN until asked);
 * `prepare` starts the background work (202) or returns the stored insights (200).
 */
export const aiService = {
  insights: (dataSourceId: SourceId, signal?: AbortSignal) =>
    api.get<AIInsights>('/api/ai/insights', { query: { data_source_id: dataSourceId }, signal }),
  prepare: (dataSourceId: SourceId, options: { force?: boolean } = {}) =>
    api.post<AIInsights>('/api/ai/insights', { data_source_id: dataSourceId ?? null, force: options.force ?? false }),
  ask: (dataSourceId: SourceId, question: string) =>
    api.post<AskAnswer>('/api/ai/ask', { data_source_id: dataSourceId ?? null, question }),
}

export const ADMIN_PAGE_SIZE = 25

export const adminService = {
  overview: (signal?: AbortSignal) => api.get<AdminOverview>('/api/admin/overview', { signal }),
  users: (params: { search?: string; page?: number }, signal?: AbortSignal) =>
    api.get<Page<AdminUser>>('/api/admin/users', {
      query: { search: params.search, page: params.page ?? 1, page_size: ADMIN_PAGE_SIZE },
      signal,
    }),
  user: (id: number, signal?: AbortSignal) => api.get<AdminUserDetail>(`/api/admin/users/${id}`, { signal }),
  setActive: (id: number, isActive: boolean) =>
    api.patch<AdminUserDetail>(`/api/admin/users/${id}`, { is_active: isActive }),
  remove: (id: number) => api.delete(`/api/admin/users/${id}`),
  syncHealth: (params: { status?: SyncStatus | null; page?: number }, signal?: AbortSignal) =>
    api.get<Page<SyncHealthRow>>('/api/admin/sync-health', {
      query: { status: params.status, page: params.page ?? 1, page_size: ADMIN_PAGE_SIZE },
      signal,
    }),
}
