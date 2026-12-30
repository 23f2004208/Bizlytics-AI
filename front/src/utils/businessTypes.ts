// Informational only: the business type never changes which analytics are run.
export const BUSINESS_TYPES = [
  'Retail',
  'E-commerce',
  'Food & Beverage',
  'Wholesale & Distribution',
  'Manufacturing',
  'Professional Services',
  'Health & Beauty',
  'Other',
]

export function businessTypeOptions(current?: string | null): { value: string; label: string }[] {
  const types = current && !BUSINESS_TYPES.includes(current) ? [current, ...BUSINESS_TYPES] : BUSINESS_TYPES
  return [{ value: '', label: 'Not specified' }, ...types.map((type) => ({ value: type, label: type }))]
}
