import { describe, expect, it } from 'vitest';
import { stripBenchQueryParam } from './perfProbeUtils';

describe('PerfProbe bench overlay utilities', () => {
  it('strips bench=1 while preserving pathname, other query params, and share hash', () => {
    expect(stripBenchQueryParam('http://localhost:5173/?bench=1')).toBe('/');
    expect(stripBenchQueryParam('http://localhost:5173/?foo=bar&bench=1&baz=2#c=abc')).toBe(
      '/?foo=bar&baz=2#c=abc'
    );
    expect(stripBenchQueryParam('http://localhost:5173/sub/path?bench=1#s=obsidian')).toBe(
      '/sub/path#s=obsidian'
    );
  });

  it('returns the URL unchanged when bench param is absent', () => {
    expect(stripBenchQueryParam('http://localhost:5173/?foo=1#hash')).toBe('/?foo=1#hash');
  });
});
