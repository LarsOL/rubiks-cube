/**
 * Removes the `bench` query parameter from a URL while preserving pathname,
 * other query parameters, and any `#hash` share state.
 */
export function stripBenchQueryParam(href: string): string {
  const url = new URL(href);
  url.searchParams.delete('bench');
  const search = url.searchParams.toString();
  return `${url.pathname}${search ? `?${search}` : ''}${url.hash}`;
}
