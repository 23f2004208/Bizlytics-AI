// Mirrors the FastAPI response schemas in backend/app/schemas.

export type UserRole = 'USER' | 'ADMIN'
export type ConnectionStatus = 'PENDING' | 'CONNECTED' | 'ERROR' | 'DISCONNECTED'
export type ImportStatus = 'RUNNING' | 'SUCCEEDED' | 'FAILED'
export type ColumnType = 'integer' | 'decimal' | 'boolean' | 'date' | 'datetime' | 'text' | 'empty'
export type CellValue = string | number | boolean | null

export interface User {
  id: number
  full_name: string
  email: string
  role: UserRole
  is_active: boolean
  created_at: string
}

export interface Business {
  id: number
  business_name: string
  business_type: string | null
  created_at: string
}

export interface OnboardingStatus {
  has_data_source: boolean
  has_successful_import: boolean
  latest_data_source_id: number | null
}

export interface Session {
  user: User
  business: Business | null
  onboarding: OnboardingStatus
}

export interface RegisterPayload {
  full_name: string
  business_name: string
  email: string
  password: string
  business_type?: string | null
}

export interface LoginPayload {
  email: string
  password: string
}

export interface ProfileUpdatePayload {
  full_name?: string
  business_name?: string
  business_type?: string | null
}

export interface AdminUser extends User {
  business_name: string | null
  data_sources: number
  /** The most recent successful sync of any of the user's data sources. */
  last_sync_at: string | null
}

export interface Page<Item> {
  items: Item[]
  total: number
  page: number
  page_size: number
}

export interface AdminDataSource {
  id: number
  spreadsheet_name: string
  sheet_name: string
  connection_status: ConnectionStatus
  sync_status: SyncStatus
  last_sync_at: string | null
  error: string | null
}

export interface AdminUserDetail extends AdminUser {
  business_type: string | null
  sources: AdminDataSource[]
}

export interface AdminOverview {
  total_users: number
  active_users: number
  disabled_users: number
  data_sources: number
  connected_sheets: number
  /** Data sources whose most recent sync failed. */
  sync_failures: number
  failed_syncs_24h: number
  syncing_now: number
  auto_sync: AutoSync
}

export interface SyncHealthRow {
  data_source_id: number
  user_id: number
  user_name: string
  user_email: string
  business_name: string
  spreadsheet_name: string
  sheet_name: string
  connection_status: ConnectionStatus
  status: SyncStatus
  last_sync_at: string | null
  last_attempt_at: string | null
  consecutive_failures: number
  error: string | null
}

// --- Phase 4: synchronisation ---------------------------------------------------

/** CONNECTED: connected and not synchronised since. */
export type SyncStatus = 'CONNECTED' | 'SYNCING' | 'SUCCESS' | 'FAILED'

export interface AutoSync {
  /** False when scheduled sync is switched off on this server. */
  enabled: boolean
  interval_minutes: number
}

export interface SyncRun {
  id: number
  trigger: 'MANUAL' | 'SCHEDULED'
  status: SyncStatus
  /** False: the sheet matched the stored copy and nothing was rewritten. Null until compared. */
  changed: boolean | null
  rows_total: number | null
  new_rows: number | null
  updated_rows: number | null
  removed_rows: number | null
  duplicate_rows: number | null
  failed_rows: number | null
  analytics: { kept: string[]; recalculated: string[] } | null
  error_code: string | null
  error_message: string | null
  started_at: string
  completed_at: string | null
  duration_ms: number | null
}

export interface SyncState {
  data_source_id: number
  status: SyncStatus
  connection_status: ConnectionStatus
  last_sync_at: string | null
  last_attempt_at: string | null
  consecutive_failures: number
  auto_sync: AutoSync
  latest: SyncRun | null
  history: SyncRun[]
}

// --- Phase 4: AI insights ---------------------------------------------------------

export type InsightType =
  | 'SALES_GROWTH'
  | 'SALES_DECLINE'
  | 'ANOMALY'
  | 'FORECAST'
  | 'PRODUCT_PERFORMANCE'
  | 'PRODUCT_ASSOCIATION'
  | 'CUSTOMER_SEGMENT'
  | 'RECOMMENDATION'

/** What happened / what a model forecasts / what the owner could consider doing. */
export type InsightKind = 'observation' | 'prediction' | 'recommendation'

export interface Evidence {
  id: string
  statement: string
  source?: string | null
}

export interface Insight {
  id: string
  type: InsightType
  kind: InsightKind
  title: string
  summary: string
  evidence: Evidence[]
  source: string
  /** Confidence or caveat, where one applies. */
  qualification: string | null
  /** model: worded by the language model and checked against the evidence. rules: the built-in summariser. */
  written_by: 'model' | 'rules'
  /** Explainable AI: why this insight exists and what supports each sentence. Absent on older insights. */
  explanation?: InsightExplanation | null
  generated_at: string | null
}

export interface InsightTraceItem {
  text: string
  fact_id: string | null
}

export interface InsightExplanation {
  rule: string
  kind: string | null
  sources: string[]
  trace: { sentence: string; figures: InsightTraceItem[]; names: InsightTraceItem[]; status: 'verified' | 'general' | 'unmatched' }[]
  wording: string
  model_wording_rejected: string[]
}

export interface LanguageModel {
  configured: boolean
  provider: string | null
  model: string | null
}

export interface AIInsights {
  dataset: DatasetRef
  status: MlStatus
  available: boolean
  message: string | null
  language_model: LanguageModel
  /** The model that worded the stored insights; null when the rule-based summariser wrote them all. */
  generated_with: string | null
  insights: Insight[]
  /** What cannot be assessed for this dataset, with the reason. */
  unavailable: { type: InsightType; title: string; reason: string }[]
  notes: string[]
  written_by: { model: number; rules: number }
  requested_at: string | null
  started_at: string | null
  generated_at: string | null
  duration_ms: number | null
}

export interface AskAnswer {
  dataset: DatasetRef
  question: string
  answer: string
  evidence: Evidence[]
  answered_by: 'model' | 'rules'
  /** True when the computed analytics cannot answer the question. */
  insufficient: boolean
  notes: string[]
  language_model: LanguageModel
  generated_at: string
}

export interface DataImport {
  id: number
  status: ImportStatus
  row_count: number | null
  column_count: number | null
  header_row_number: number | null
  skipped_empty_rows: number | null
  warnings: string[] | null
  error_code: string | null
  error_message: string | null
  started_at: string
  completed_at: string | null
  processing_status: ProcessingStatus | null
  processing_error: string | null
  processed_at: string | null
}

export type DataSourceProvider = 'SHEET_LINK' | 'FILE_UPLOAD'
export type DateOrder = 'auto' | 'day_first' | 'month_first'

export interface DataSource {
  id: number
  /** SHEET_LINK: a Google Sheet shared by link · FILE_UPLOAD: a CSV/Excel file. */
  provider: DataSourceProvider
  spreadsheet_id: string
  spreadsheet_name: string
  /** Where to open the source; null for an uploaded file. */
  spreadsheet_url: string | null
  sheet_id: number
  sheet_name: string
  connection_status: ConnectionStatus
  sync_status: SyncStatus
  row_count: number | null
  column_count: number | null
  /** When the sheet was last read successfully, whether or not it had changed. */
  last_sync_at: string | null
  last_error: string | null
  created_at: string
  updated_at: string
  latest_import: DataImport | null
}

export interface ColumnProfile {
  index: number
  name: string
  inferred_type: ColumnType
  non_empty_count: number
  empty_count: number
  sample_values: CellValue[]
}

export interface DatasetPreview {
  data_source: DataSource
  import_id: number
  row_count: number
  column_count: number
  columns: ColumnProfile[]
  rows: { row_number: number; values: CellValue[] }[]
  preview_limit: number
  processing: ProcessingSummary | null
}

// --- Phase 2: profiling, mapping, quality, capabilities, dashboard -------------

export type ProcessingStatus = 'COMPLETED' | 'NEEDS_MAPPING' | 'FAILED'
export type MappingMethod = 'auto' | 'manual' | 'derived' | 'none'

export interface DatasetRef {
  data_source_id: number
  spreadsheet_name: string
  sheet_name: string
  import_id: number
  processing_status: ProcessingStatus | null
  processed_at: string | null
}

export interface FieldMapping {
  field: string
  label: string
  column_index: number | null
  column: string | null
  method: MappingMethod
  confidence: number
  reason: string
  candidates: { column: string; score: number; reason: string }[]
}

export interface ColumnProfileDetail {
  index: number
  name: string
  normalized_name: string
  inferred_type: ColumnType
  non_empty: number
  missing: number
  missing_pct: number
  unique: number
  unique_ratio: number
  sample_values: CellValue[]
  top_values: { value: string; count: number }[]
  numeric_stats: { min: number; max: number; mean: number; sum: number } | null
  date_range: { min: string; max: string } | null
  is_identifier: boolean
  is_categorical: boolean
  role_candidates: { field: string; score: number; reason: string }[]
}

export interface DatasetProfile {
  dataset: DatasetRef
  row_count: number
  column_count: number
  duplicate_row_count: number
  missing_cell_count: number
  missing_cell_pct: number
  columns: ColumnProfileDetail[]
  mapping: FieldMapping[]
  date_parsing: {
    column: string | null
    order: 'dmy' | 'mdy'
    source: 'data' | 'locale' | 'default'
    ambiguous_values: number
    discount_kind: string | null
  } | null
  currency: string | null
  locale: string | null
}

export interface QualityIssue {
  code: string
  field: string | null
  severity: 'error' | 'warning' | 'info'
  message: string
  count: number
  examples: number[]
}

export interface QualityReport {
  dataset: DatasetRef
  rows_received: number
  rows_processed: number
  rows_accepted: number
  rows_rejected: number
  duplicate_rows: number
  invalid_records: number
  missing_values: number
  missing_value_pct: number
  health_score: number
  health_label: 'Healthy' | 'Fair' | 'Poor'
  components: { validity: number; completeness: number; uniqueness: number }
  issues: QualityIssue[]
  field_stats: Record<string, { detected: boolean; column: string | null; present: number; missing: number; invalid: number }>
  created_at: string
}

export interface MappingState {
  dataset: DatasetRef
  columns: string[]
  fields: FieldMapping[]
  overrides: Record<string, string | null>
}

export interface ProcessingSummary {
  status: ProcessingStatus
  rows_received: number
  rows_accepted: number
  rows_rejected: number
  health_score: number | null
  missing_fields: string[]
  dropped_overrides: string[]
  error: string | null
}

export interface RejectedRow {
  row_number: number
  values: CellValue[]
  reasons: { code: string; field: string | null; message: string }[]
  duplicate_of_row: number | null
}

export interface RejectedRows {
  dataset: DatasetRef
  columns: string[]
  total: number
  items: RejectedRow[]
}

export interface DetectedField {
  field: string
  label: string
  detected: boolean
  column: string | null
  method: MappingMethod
  confidence: number
}

export interface Capability {
  key: string
  label: string
  description: string
  group: 'descriptive' | 'predictive' | 'customer' | 'basket'
  requires: string[]
  missing_fields: string[]
  available: boolean
  reason: string | null
}

export interface Capabilities {
  dataset: DatasetRef
  detected_fields: DetectedField[]
  capabilities: Capability[]
  flags: Record<string, boolean>
  stats: Record<string, number>
  modules: MlModule[]
}

// --- Phase 3: ML analytics ----------------------------------------------------

export type MlModuleKey = 'forecast' | 'anomalies' | 'products' | 'market_basket' | 'customer_segmentation'

export interface MlModelOption {
  key: string
  label: string
  applicable: boolean
  reason: string | null
}

export interface MlModule {
  key: MlModuleKey
  label: string
  description: string
  capability: string
  available: boolean
  reason: string | null
  models: MlModelOption[]
}

/** NOT_RUN: nothing stored yet. UNAVAILABLE: the data can't support it (see `message`). */
export type MlStatus = 'NOT_RUN' | 'PENDING' | 'RUNNING' | 'COMPLETED' | 'UNAVAILABLE' | 'FAILED'

export interface MlModel {
  key: string
  name: string
  type: string
  reason: string
  parameters: Record<string, unknown>
}

export interface MlResult<Result, Metrics = Record<string, number | string | null>> {
  dataset: DatasetRef
  analysis: MlModuleKey
  scope: string
  status: MlStatus
  available: boolean
  message: string | null
  currency: string | null
  request: Record<string, unknown>
  model: MlModel | null
  metrics: Metrics | null
  result: Result | null
  requested_at: string | null
  started_at: string | null
  completed_at: string | null
  duration_ms: number | null
}

export type Frequency = 'day' | 'week' | 'month'

export interface ForecastMetrics {
  mae: number
  rmse: number
  mape: number | null
  mape_unavailable_reason: string | null
  wape: number | null
  mase: number | null
  observations: number
  interval_coverage: number | null
}

export interface ForecastCandidate {
  key: string
  label: string
  type: string
  status: 'selected' | 'evaluated' | 'not_applicable' | 'failed'
  reason: string | null
  mae: number | null
  rmse: number | null
  mape: number | null
  wape: number | null
  mase: number | null
  interval_coverage: number | null
}

export interface ForecastPoint {
  period: string
  value: number
  lower: number | null
  upper: number | null
}

export interface ForecastResult {
  frequency: Frequency
  horizon: number
  interval_level: number | null
  history: { period: string; value: number }[]
  forecast: ForecastPoint[]
  total_forecast: number
  previous_total: number
  series: {
    observations: number
    start: string
    end: string
    filled_periods: number
    outliers: number
    seasonal_strength: number | null
    trimmed_before: string | null
  }
  evaluation: {
    scheme: string
    folds: number
    test_size: number
    test_periods: number
    holdout_periods?: number
    training_periods: number
    selection_metric: string
    benchmark: { key: string; label: string; mae: number; rmse: number; improvement: number | null } | null
  } | null
  candidates: ForecastCandidate[]
  /** Explainable AI for the chosen forecast. Absent on results computed before it existed. */
  explanation?: ForecastExplanation
  notes: string[]
  subject?: { kind: 'overall' } | { kind: 'product'; product_id: number; name: string }
  data_used?: { frequency: Frequency; observations: number; start: string; end: string }
}

export interface ForecastAttribution {
  available: boolean
  reason?: string
  method?: string
  description?: string
  base_label?: string
  /** Per forecast period: parts that add up to the forecast; the first part is the base. */
  periods: { period: string; value: number; parts: { factor: string; value: number }[] }[]
  overall: { factor: string; mean_abs_effect: number; share: number | null }[]
  additivity?: { max_error: number; holds: boolean }
  note?: string | null
}

export interface WhatIfScenario {
  scenario: 'without_unusual_periods' | 'repeat_previous_cycle' | 'recent_uplift'
  description: string
  forecast_total: number
  change: number
  change_pct: number | null
}

export interface ForecastExplanation {
  attribution: ForecastAttribution
  global_importance: { feature: string; group: string; mean_abs_shap: number; share: number | null }[]
  what_if: WhatIfScenario[]
  what_if_summary: string | null
  what_if_method: string | null
}

export type Severity = 'low' | 'medium' | 'high'

export interface Anomaly {
  period: string
  actual: number
  expected: number
  difference: number
  difference_pct: number | null
  score: number
  severity: Severity
  direction: 'spike' | 'drop'
  explanation: string
  drivers: { measure: string; actual: number; expected: number; z: number }[]
  /** Explainable AI: products accounting for the gap between actual and expected (when products are known). */
  contributors?: {
    contributors: { product: string; category: string | null; actual: number; expected: number; difference: number; share_of_gap: number }[]
    explained_share: number
  } | null
  contributors_text?: string | null
}

export interface AnomalyResult {
  frequency: Frequency
  method: { key: string; label: string; description: string; score_label: string }
  methods: (MlModelOption & { selected: boolean })[]
  points: { period: string; actual: number; expected: number; severity: Severity | null }[]
  anomalies: Anomaly[]
  summary: { periods: number; anomalies: number; spikes: number; drops: number; high: number; medium: number; low: number }
  notes: string[]
  data_used?: { frequency: Frequency; observations: number; start: string; end: string; measures: string[] }
}

export type TrendDirection = 'rising' | 'falling' | 'steady' | 'unknown'

export interface ProductInsight {
  product_id: number
  name: string
  category: string | null
  rank: number
  revenue: number
  share: number | null
  cumulative_share: number | null
  quantity: number | null
  average_price: number | null
  records: number
  active_days: number
  first_sale: string
  last_sale: string
  growth: { available: boolean; value: number | null; current: number | null; previous: number | null; reason: string | null }
  trend: { direction: TrendDirection; tau: number | null; p_value: number | null; reason: string | null }
  series: { period: string; revenue: number }[]
  forecast: { available: boolean; frequency: Frequency | null; reason: string | null }
}

export interface ProductsResult {
  total_products: number
  total_revenue: number
  unassigned_revenue: number
  has_quantity: boolean
  date_range: { start: string; end: string }
  growth_window: { days: number; current: { start: string; end: string }; previous: { start: string; end: string } } | null
  growth_unavailable_reason: string | null
  trend_bucket: 'week' | 'day' | null
  products: ProductInsight[]
  highlights: {
    top_seller: { name: string; share: number | null } | null
    biggest_gain: { name: string; change: number; growth: number | null } | null
    biggest_decline: { name: string; change: number; growth: number | null } | null
  }
  notes: string[]
  data_used?: { products: number; start: string; end: string }
}

export interface AssociationRule {
  antecedents: string[]
  consequents: string[]
  support: number
  confidence: number
  lift: number
  count: number
  antecedent_support: number
  consequent_support: number
  p_value: number
  explanation: string
}

export interface BasketResult {
  rules: AssociationRule[]
  frequent_pairs: { items: string[]; support: number; count: number; lift: number; significant: boolean }[]
  transactions: number
  multi_item_transactions: number
  average_basket_size: number
  caveat: string
  notes: string[]
  data_used?: { transactions: number; multi_item_transactions: number; products: number }
}

export interface CustomerSegment {
  cluster: number
  label: string
  description: string
  levels: { recency: string; frequency: string; monetary: string }
  customers: number
  customer_share: number
  revenue: number
  revenue_share: number | null
  median_recency_days: number
  median_frequency: number
  median_monetary: number
  average_order_value: number | null
}

export interface Quartiles {
  min: number
  q1: number
  median: number
  q3: number
  max: number
}

export interface SegmentRules {
  available: boolean
  method: string
  description: string
  /** Share of customers the rules put in the same segment as K-Means (in-sample, and cross-validated). */
  fidelity: number
  cv_fidelity: number | null
  trust: 'high' | 'moderate' | 'low'
  trust_text: string
  rules: { segment: string; cluster: number; conditions: string[]; customers: number; purity: number }[]
  importance: Record<string, number>
}

export interface SegmentationResult {
  clustered: boolean
  rfm: {
    customers: number
    repeat_customers: number
    repeat_share: number
    reference_date: string
    frequency_basis: string
    recency_days: Quartiles
    frequency: Quartiles
    monetary: Quartiles
    total_revenue: number
  }
  segments: CustomerSegment[]
  k_candidates: { k: number; silhouette: number; inertia: number; smallest_cluster: number }[]
  silhouette: { score: number | null; quality: 'strong' | 'reasonable' | 'weak' | 'none'; interpretation: string }
  top_customers: {
    customer: string
    last_purchase: string
    recency_days: number
    frequency: number
    monetary: number
    segment: string | null
  }[]
  /** Explainable AI: the segments as simple rules (a surrogate decision tree) and how faithfully they match. */
  explanation?: SegmentRules | null
  notes: string[]
  data_used?: { customers: number; reference_date: string; features: string[] }
}

export interface Metric {
  available: boolean
  value: number | null
  reason: string | null
  fallback?: { label: string; value: number }
  window_days?: number
  current_period?: { start: string; end: string; revenue: number }
  previous_period?: { start: string; end: string; revenue: number }
}

export type MetricKey =
  | 'total_revenue'
  | 'sales_records'
  | 'total_transactions'
  | 'average_transaction_value'
  | 'total_quantity'
  | 'product_count'
  | 'category_count'
  | 'customer_count'
  | 'location_count'
  | 'total_discount'
  | 'revenue_growth'

export interface DashboardSummary {
  dataset: DatasetRef
  date_range: { start: string | null; end: string | null; days_with_sales: number; span_days: number }
  currency: string | null
  quality: { health_score: number; health_label: string; rows_received: number; rows_accepted: number; rows_rejected: number }
  metrics: Record<MetricKey, Metric>
}

export type Granularity = 'auto' | 'day' | 'week' | 'month'

export interface TrendPoint {
  period: string
  revenue: number
  records: number
  transactions: number | null
  quantity: number | null
}

export interface SalesTrend {
  dataset: DatasetRef
  currency: string | null
  granularity: Exclude<Granularity, 'auto'>
  has_transactions: boolean
  has_quantity: boolean
  points: TrendPoint[]
}

export interface BreakdownItem {
  name: string
  revenue: number
  share: number
  quantity: number | null
  records: number
}

export interface Breakdown {
  dataset: DatasetRef
  currency: string | null
  available: boolean
  reason: string | null
  total: number
  items: BreakdownItem[]
  others: { count: number; revenue: number; share: number } | null
  unassigned_revenue: number | null
}

export interface Distribution {
  dataset: DatasetRef
  currency: string | null
  available: boolean
  reason: string | null
  basis: 'transaction' | 'record'
  count: number | null
  min: number | null
  max: number | null
  mean: number | null
  median: number | null
  bins: { start: number; end: number; count: number }[]
}
