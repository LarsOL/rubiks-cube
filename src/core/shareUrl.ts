import {
  applyMoves,
  createSolvedCube,
  fromKociembaFaceletString,
  parseMoveSequence,
  toKociembaFaceletString,
} from './cubeEngine';
import { CubeSkinId, CubeState, MoveNotation } from './types';

export interface SharePayload {
  state?: CubeState;
  alg?: MoveNotation[];
  skin?: CubeSkinId;
  colorblind?: boolean;
}

export interface ParsedShareHash {
  cubeState?: CubeState;
  alg?: MoveNotation[];
  skin?: CubeSkinId;
  colorblind?: boolean;
}

const VALID_SKINS = new Set<CubeSkinId>(['obsidian', 'stickerless', 'frosted']);

/**
 * Builds a clean, stateless URL hash (`#state=...` or `#alg=...`) that works on any static host.
 */
export function buildShareHash(payload: SharePayload): string {
  const params = new URLSearchParams();

  if (payload.alg && payload.alg.length > 0) {
    params.set('alg', payload.alg.join(' '));
  } else if (payload.state) {
    params.set('state', toKociembaFaceletString(payload.state));
  }

  if (payload.skin && payload.skin !== 'obsidian') {
    params.set('skin', payload.skin);
  }
  if (payload.colorblind) {
    params.set('cb', '1');
  }

  const str = params.toString();
  return str ? `#${str}` : '';
}

/**
 * Parses a URL hash produced by `buildShareHash`.
 * Returns `null` if empty or malformed so normal app hydration falls back safely.
 */
export function parseShareHash(hash: string): ParsedShareHash | null {
  const trimmed = hash.replace(/^#/, '').trim();
  if (!trimmed) return null;

  const params = new URLSearchParams(trimmed);
  const stateParam = params.get('state');
  const algParam = params.get('alg');
  const skinParam = params.get('skin');
  const cbParam = params.get('cb');

  const result: ParsedShareHash = {};
  let hasContent = false;

  if (algParam) {
    try {
      const moves = parseMoveSequence(algParam);
      if (moves.length === 0) return null;
      result.alg = moves;
      result.cubeState = applyMoves(createSolvedCube(), moves);
      hasContent = true;
    } catch {
      return null;
    }
  } else if (stateParam) {
    try {
      result.cubeState = fromKociembaFaceletString(stateParam);
      hasContent = true;
    } catch {
      return null;
    }
  }

  if (skinParam && VALID_SKINS.has(skinParam as CubeSkinId)) {
    result.skin = skinParam as CubeSkinId;
    hasContent = true;
  }

  if (cbParam === '1') {
    result.colorblind = true;
    hasContent = true;
  }

  return hasContent ? result : null;
}

export function buildFullShareUrl(payload: SharePayload): string {
  const hash = buildShareHash(payload);
  if (typeof window === 'undefined') return hash;
  const base = `${window.location.origin}${window.location.pathname}`;
  return `${base}${hash}`;
}
