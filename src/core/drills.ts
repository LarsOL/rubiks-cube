import { applyMoves, createSolvedCube, isCubeSolved, parseMoveSequence, simplifyMoves } from './cubeEngine';
import { MoveNotation } from './types';

export type DrillId =
  | 'last-layer'
  | 'pll-only'
  | 'middle-layer'
  | 'checkerboard'
  | 'cube-in-cube'
  | 'superflip';

export interface DrillPreset {
  id: DrillId;
  name: string;
  category: 'stage' | 'pattern';
  description: string;
}

export interface AlgorithmPreset {
  id: string;
  name: string;
  category: string;
  notation: string;
  description: string;
}

export const DRILL_PRESETS: DrillPreset[] = [
  {
    id: 'last-layer',
    name: 'Last Layer (OLL + PLL)',
    category: 'stage',
    description: 'Bottom and middle layers solved — practice finishing the top layer.',
  },
  {
    id: 'pll-only',
    name: 'PLL Only (Permute Top)',
    category: 'stage',
    description: 'Entire top face oriented — practice permuting top corners & edges.',
  },
  {
    id: 'middle-layer',
    name: 'Middle + Top Layers',
    category: 'stage',
    description: 'Bottom layer solved — practice middle-layer edge inserts & last layer.',
  },
  {
    id: 'checkerboard',
    name: 'Checkerboard Pattern',
    category: 'pattern',
    description: 'Classic alternating checkerboard across all 6 faces.',
  },
  {
    id: 'cube-in-cube',
    name: 'Cube-in-a-Cube',
    category: 'pattern',
    description: 'Iconic nested 2×2 cube illusion inside the 3×3.',
  },
  {
    id: 'superflip',
    name: 'Superflip (20-move)',
    category: 'pattern',
    description: 'All 12 edges flipped in place — maximum God’s-number distance!',
  },
];

export const ALGORITHM_PRESETS: AlgorithmPreset[] = [
  {
    id: 'sexy-move',
    name: 'Sexy Move',
    category: 'Trigger',
    notation: "R U R' U'",
    description: 'The #1 beginner & CFOP right-hand trigger (order 6).',
  },
  {
    id: 'sune',
    name: 'Sune (OLL 27)',
    category: 'OLL',
    notation: "R U R' U R U2 R'",
    description: 'Orients 3 top corners and cycles top edges.',
  },
  {
    id: 'oll-cross',
    name: 'Top Cross (FRURUF)',
    category: 'OLL',
    notation: "F R U R' U' F'",
    description: 'Turns a top dot/line/L-shape into the top cross.',
  },
  {
    id: 't-perm',
    name: 'T-Perm',
    category: 'PLL',
    notation: "R U R' U' R' F R2 U' R' U' R U R' F'",
    description: 'Swaps two adjacent corners and two opposite edges.',
  },
  {
    id: 'ua-perm',
    name: 'Ua-Perm',
    category: 'PLL',
    notation: "R U' R U R U R U' R' U' R2",
    description: '3-cycles top edges counter-clockwise without touching corners.',
  },
  {
    id: 'h-perm',
    name: 'H-Perm',
    category: 'PLL',
    notation: 'M2 U M2 U2 M2 U M2',
    description: 'Swaps both pairs of opposite top edges cleanly.',
  },
  {
    id: 'niklas',
    name: 'Niklas',
    category: 'Beginner',
    notation: "U R U' L' U R' U' L",
    description: '3-cycles top corners while keeping Front-Right fixed.',
  },
];

const OLL_GENERATORS: MoveNotation[][] = [
  parseMoveSequence("F R U R' U' F'"),
  parseMoveSequence("R U R' U R U2 R'"),
  parseMoveSequence("R U2 R' U' R U' R'"),
  parseMoveSequence("F U R U' R' F'"),
];

const PLL_GENERATORS: MoveNotation[][] = [
  parseMoveSequence("R U R' U' R' F R2 U' R' U' R U R' F'"), // T-Perm
  parseMoveSequence("R U' R U R U R U' R' U' R2"), // Ua-Perm
  parseMoveSequence("R2 U R U R' U' R' U' R' U R'"), // Ub-Perm
  parseMoveSequence('M2 U M2 U2 M2 U M2'), // H-Perm
  parseMoveSequence("F R U' R' U' R U R' F' R U R' U' R' F R F'"), // Y-Perm
];

const MIDDLE_EDGE_GENERATORS: MoveNotation[][] = [
  parseMoveSequence("U R U' R' U' F' U F"),
  parseMoveSequence("U' L' U L U F U' F'"),
  parseMoveSequence("U B U' B' U' R' U R"),
  parseMoveSequence("U' B' U B U L U' L'"),
];

const U_TURNS: MoveNotation[][] = [[], ['U'], ['U2'], ["U'"]];

function pick<T>(arr: T[]): T {
  return arr[Math.floor(Math.random() * arr.length)];
}

/**
 * Generates a move sequence from a solved cube for a focused stage drill or classic pattern.
 */
export function generateDrillMoves(id: DrillId): MoveNotation[] {
  if (id === 'checkerboard') {
    return parseMoveSequence('M2 E2 S2');
  }
  if (id === 'cube-in-cube') {
    return parseMoveSequence("F L F U' R U F2 L2 U' L' B D' B' L2 U");
  }
  if (id === 'superflip') {
    return parseMoveSequence("U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2");
  }

  // Randomized stage drills guaranteed to produce an unsolved cube while preserving earlier stages
  for (let attempt = 0; attempt < 12; attempt++) {
    let moves: MoveNotation[] = [];
    if (id === 'pll-only') {
      moves = [...pick(U_TURNS), ...pick(PLL_GENERATORS), ...pick(U_TURNS), ...pick(PLL_GENERATORS), ...pick(U_TURNS)];
    } else if (id === 'last-layer') {
      moves = [
        ...pick(U_TURNS),
        ...pick(OLL_GENERATORS),
        ...pick(U_TURNS),
        ...pick(PLL_GENERATORS),
        ...pick(U_TURNS),
        ...pick(OLL_GENERATORS),
      ];
    } else if (id === 'middle-layer') {
      moves = [
        ...pick(MIDDLE_EDGE_GENERATORS),
        ...pick(U_TURNS),
        ...pick(MIDDLE_EDGE_GENERATORS),
        ...pick(U_TURNS),
        ...pick(OLL_GENERATORS),
        ...pick(PLL_GENERATORS),
      ];
    }

    const simplified = simplifyMoves(moves);
    if (simplified.length > 0 && !isCubeSolved(applyMoves(createSolvedCube(), simplified))) {
      return simplified;
    }
  }

  return parseMoveSequence("R U R' U R U2 R'");
}

/**
 * Parses a human-typed Singmaster algorithm string cleanly (supports parentheses and unicode prime ′ / ’).
 */
export function parseAlgorithmInput(
  raw: string
): { ok: true; moves: MoveNotation[] } | { ok: false; error: string } {
  const normalized = raw
    .replace(/[′’`]/g, "'")
    .replace(/[()[\],]/g, ' ')
    .trim();

  if (!normalized) {
    return { ok: false, error: 'Enter one or more moves (e.g. R U R\' U\').' };
  }

  try {
    const moves = parseMoveSequence(normalized);
    return { ok: true, moves };
  } catch (err) {
    return {
      ok: false,
      error: err instanceof Error ? err.message : 'Invalid move notation.',
    };
  }
}
