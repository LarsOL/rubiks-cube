import {
  applyMoves,
  cloneCubeState,
  getCenterColors,
  isCubeSolved,
  parseMove,
  parseMoveSequence,
  simplifyMoves,
} from '../core/cubeEngine';
import { CubeState, Cubie, FACE_COLORS, Face, MoveNotation, StickerColor } from '../core/types';
import {
  conjugateCubeToBase,
  selectBestBaseFace,
  unconjugateStepsFromBase,
} from './colorNeutral';
import { SolverPlugin, SolverResult, SolverStep } from './types';

type SideFace = 'F' | 'R' | 'B' | 'L';
const SIDES: SideFace[] = ['F', 'R', 'B', 'L'];
const U_CANDIDATES: MoveNotation[][] = [[], ['U'], ['U2'], ["U'"]];

function mapFaceFromView(face: Face, viewIdx: number): Face {
  if (face === 'U' || face === 'D') return face;
  return SIDES[(SIDES.indexOf(face) + viewIdx) % 4];
}

function mapMovesFromView(moves: MoveNotation[], viewIdx: number): MoveNotation[] {
  return moves.map((m) => {
    const p = parseMove(m);
    const mappedFace = mapFaceFromView(p.face as Face, viewIdx);
    const mod = p.isDouble ? '2' : p.clockwise ? '' : "'";
    return `${mappedFace}${mod}` as MoveNotation;
  });
}

function getRightNeighbor(side: SideFace): SideFace {
  return SIDES[(SIDES.indexOf(side) + 1) % 4];
}

function getSidePos(side: SideFace): [number, number] {
  switch (side) {
    case 'F':
      return [0, 1];
    case 'R':
      return [1, 0];
    case 'B':
      return [0, -1];
    case 'L':
      return [-1, 0];
  }
}

function getEdgePos(y: -1 | 0 | 1, sideA: SideFace, sideB?: SideFace): [number, number, number] {
  const [ax, az] = getSidePos(sideA);
  if (!sideB) return [ax, y, az];
  const [bx, bz] = getSidePos(sideB);
  return [ax + bx, y, az + bz];
}

function getCornerPos(y: -1 | 1, sideA: SideFace, sideB: SideFace): [number, number, number] {
  const [ax, az] = getSidePos(sideA);
  const [bx, bz] = getSidePos(sideB);
  return [ax + bx, y, az + bz];
}

function posEquals(a: [number, number, number], b: [number, number, number]): boolean {
  return a[0] === b[0] && a[1] === b[1] && a[2] === b[2];
}

function findCubieByColors(state: CubeState, colors: StickerColor[]): Cubie {
  const target = [...colors].sort().join('');
  const found = state.cubies.find((c) => {
    const vals = Object.values(c.stickers) as StickerColor[];
    if (vals.length !== colors.length) return false;
    return [...vals].sort().join('') === target;
  });
  if (!found) throw new Error(`Missing cubie [${colors.join(',')}]`);
  return found;
}

function getCubieAt(state: CubeState, pos: [number, number, number]): Cubie {
  const found = state.cubies.find((c) => posEquals(c.position, pos));
  if (!found) throw new Error(`Missing cubie at ${pos.join(',')}`);
  return found;
}

function getUEdgeSideIndex(pos: [number, number, number]): number {
  if (pos[2] === 1) return 0;
  if (pos[0] === 1) return 1;
  if (pos[2] === -1) return 2;
  return 3;
}

function getCornerViewIndex(pos: [number, number, number]): number {
  const [x, , z] = pos;
  if (x === 1 && z === 1) return 0;
  if (x === 1 && z === -1) return 1;
  if (x === -1 && z === -1) return 2;
  return 3;
}

function getMiddleEdgeViewIndex(pos: [number, number, number]): number {
  const [x, , z] = pos;
  if (x === 1 && z === 1) return 0;
  if (x === 1 && z === -1) return 1;
  if (x === -1 && z === -1) return 2;
  return 3;
}

function uTurnsToAlign(fromIdx: number, toIdx: number): MoveNotation[] {
  const diff = (toIdx - fromIdx + 4) % 4;
  if (diff === 0) return [];
  if (diff === 1) return ["U'"];
  if (diff === 2) return ['U2'];
  return ['U'];
}

interface NamedAlg {
  name: string;
  moves: MoveNotation[];
  description: string;
}

/** Canonical slot-preserving F2L algorithms (all preserve D cross and the other 3 F2L slots) */
const F2L_ALGS: { name: string; moves: MoveNotation[] }[] = [
  // Basic 3-4 move inserts
  { name: "R U' R'", moves: parseMoveSequence("R U' R'") },
  { name: "F' U F", moves: parseMoveSequence("F' U F") },
  { name: "R U R'", moves: parseMoveSequence("R U R'") },
  { name: "F' U' F", moves: parseMoveSequence("F' U' F") },
  // Split & pair triggers
  { name: "R U2 R' U' R U R'", moves: parseMoveSequence("R U2 R' U' R U R'") },
  { name: "F' U2 F U F' U' F", moves: parseMoveSequence("F' U2 F U F' U' F") },
  { name: "R U2 R' U R U' R'", moves: parseMoveSequence("R U2 R' U R U' R'") },
  { name: "F' U2 F U' F' U F", moves: parseMoveSequence("F' U2 F U' F' U F") },
  { name: "R U' R' U R U' R'", moves: parseMoveSequence("R U' R' U R U' R'") },
  { name: "F' U F U' F' U F", moves: parseMoveSequence("F' U F U' F' U F") },
  { name: "R U R' U' R U R'", moves: parseMoveSequence("R U R' U' R U R'") },
  { name: "F' U' F U F' U' F", moves: parseMoveSequence("F' U' F U F' U' F") },
  { name: "R U' R' U' F' U F", moves: parseMoveSequence("R U' R' U' F' U F") },
  { name: "F' U F U R U' R'", moves: parseMoveSequence("F' U F U R U' R'") },
  { name: "R U R' U' F' U' F", moves: parseMoveSequence("R U R' U' F' U' F") },
  { name: "F' U' F U R U R'", moves: parseMoveSequence("F' U' F U R U R'") },
  { name: "R U' R' U2 F' U' F", moves: parseMoveSequence("R U' R' U2 F' U' F") },
  { name: "F' U F U2 R U R'", moves: parseMoveSequence("F' U F U2 R U R'") },
  { name: "R U R' U2 R U' R'", moves: parseMoveSequence("R U R' U2 R U' R'") },
  { name: "F' U' F U2 F' U F", moves: parseMoveSequence("F' U' F U2 F' U F") },
  { name: "R U' R' U2 R U R'", moves: parseMoveSequence("R U' R' U2 R U R'") },
  { name: "F' U F U2 F' U' F", moves: parseMoveSequence("F' U F U2 F' U' F") },
  { name: "R U2 R' U2 R U' R'", moves: parseMoveSequence("R U2 R' U2 R U' R'") },
  { name: "F' U2 F U2 F' U F", moves: parseMoveSequence("F' U2 F U2 F' U F") },
  { name: "R U' R' U F' U' F", moves: parseMoveSequence("R U' R' U F' U' F") },
  { name: "F' U F U' R U R'", moves: parseMoveSequence("F' U F U' R U R'") },
  { name: "R U2 R' U' F' U' F", moves: parseMoveSequence("R U2 R' U' F' U' F") },
  { name: "F' U2 F U R U R'", moves: parseMoveSequence("F' U2 F U R U R'") },
  { name: "R U' R' U' R U R' U' R U R'", moves: parseMoveSequence("R U' R' U' R U R' U' R U R'") },
  { name: "R U R' U2 R U R' U' R U R'", moves: parseMoveSequence("R U R' U2 R U R' U' R U R'") },
  { name: "F' U' F U2 F' U' F U F' U' F", moves: parseMoveSequence("F' U' F U2 F' U' F U F' U' F") },
];

/** Complete 7-case 2-Look OLL Corner Orientation (OCLL) algorithms */
const OCLL_ALGS: NamedAlg[] = [
  {
    name: 'Sune (OLL 27)',
    moves: parseMoveSequence("R U R' U R U2 R'"),
    description: 'One corner oriented — run Sune to orient the remaining three top corners.',
  },
  {
    name: 'Anti-Sune (OLL 26)',
    moves: parseMoveSequence("R U2 R' U' R U' R'"),
    description: 'One corner oriented — run Anti-Sune to orient the remaining three top corners.',
  },
  {
    name: 'H / Cross (OLL 21)',
    moves: parseMoveSequence("R U R' U R U' R' U R U2 R'"),
    description: 'Zero corners oriented with two pairs of headlights — run Double Sune (OLL 21).',
  },
  {
    name: 'Pi / Bruno (OLL 22)',
    moves: parseMoveSequence("R U2 R2 U' R2 U' R2 U2 R"),
    description: 'Zero corners oriented with one pair of headlights — run Pi (OLL 22).',
  },
  {
    name: 'Headlights (OLL 23)',
    moves: parseMoveSequence("R2 D R' U2 R D' R' U2 R'"),
    description: 'Two adjacent corners oriented with headlights — run Headlights (OLL 23).',
  },
  {
    name: 'Chameleon (OLL 24)',
    moves: parseMoveSequence("L F R' F' L' F R F'"),
    description: 'Two adjacent corners oriented facing outward — run Chameleon (OLL 24).',
  },
  {
    name: 'Bowtie (OLL 25)',
    moves: parseMoveSequence("F' L F R' F' L' F R"),
    description: 'Two diagonal corners oriented — run Bowtie (OLL 25).',
  },
];

/** 2-Look PLL Corner Permutation (CPLL) */
const CPLL_ALGS: NamedAlg[] = [
  {
    name: 'T-Perm (Adjacent Corners)',
    moves: parseMoveSequence("R U R' U' R' F R2 U' R' U' R U R' F'"),
    description: 'Hold the matching corner headlights on the left and run T-Perm to permute all top corners.',
  },
  {
    name: 'Y-Perm (Diagonal Corners)',
    moves: parseMoveSequence("F R U' R' U' R U R' F' R U R' U' R' F R F'"),
    description: 'No adjacent headlights — run Y-Perm to swap diagonal corners into place.',
  },
];

/** Complete 4-case 2-Look PLL Edge Permutation (EPLL) using <R, U> center-safe algs */
const EPLL_ALGS: NamedAlg[] = [
  {
    name: 'Ua-Perm',
    moves: parseMoveSequence("R U' R U R U R U' R' U' R2"),
    description: 'One top edge bar solved — run Ua-Perm to 3-cycle the remaining edges.',
  },
  {
    name: 'Ub-Perm',
    moves: parseMoveSequence("R2 U R U R' U' R' U' R' U R'"),
    description: 'One top edge bar solved — run Ub-Perm to 3-cycle the remaining edges.',
  },
  {
    name: 'H-Perm',
    moves: parseMoveSequence('R2 U2 R U2 R2 U2 R2 U2 R U2 R2'),
    description: 'Opposite edges swapped — run H-Perm to finish the last layer.',
  },
  {
    name: 'Z-Perm',
    moves: parseMoveSequence("R' U' R U' R U R U' R' U R U R2 U' R'"),
    description: 'Adjacent edge pairs swapped — run Z-Perm to finish the last layer.',
  },
];

class CfopBuilder {
  state: CubeState;
  steps: SolverStep[] = [];
  centers: Record<Face, StickerColor>;
  private stepCounter = 0;

  constructor(initialState: CubeState) {
    this.state = cloneCubeState(initialState);
    this.centers = getCenterColors(this.state);
  }

  colorName(color: StickerColor): string {
    return FACE_COLORS[color].name;
  }

  emit(
    stage: string,
    title: string,
    explanation: string,
    rawMoves: MoveNotation[],
    algorithmName?: string
  ) {
    const moves = simplifyMoves(rawMoves);
    if (moves.length === 0) return;
    this.state = applyMoves(this.state, moves);
    this.stepCounter++;
    this.steps.push({
      id: `cfop-${this.stepCounter}`,
      stage,
      title,
      explanation,
      moves,
      algorithmName,
    });
  }

  // =========================================================================
  // 1. Cross (Bottom D Cross)
  // =========================================================================
  solveCross() {
    const dColor = this.centers.D;
    const dName = this.colorName(dColor);
    const stage = `1. Cross (${dName})`;

    const countAligned = (st: CubeState) => {
      let n = 0;
      for (const side of SIDES) {
        const edge = getCubieAt(st, getEdgePos(-1, side));
        if (edge.stickers.D === dColor && edge.stickers[side] === this.centers[side]) n++;
      }
      return n;
    };
    const baseAligned = countAligned(this.state);
    if (baseAligned < 4) {
      let bestMove: MoveNotation | null = null;
      let bestCount = baseAligned;
      for (const m of ['D', "D'", 'D2'] as MoveNotation[]) {
        const c = countAligned(applyMoves(this.state, [m]));
        if (c > bestCount) {
          bestCount = c;
          bestMove = m;
        }
      }
      if (bestMove && bestCount >= 3) {
        this.emit(
          stage,
          `Align ${dName} cross with centers`,
          `Turn the ${dName} face to align your ${dName} cross edges with the matching side centers.`,
          [bestMove],
          'Cross Align'
        );
      }
    }

    for (let viewIdx = 0; viewIdx < 4; viewIdx++) {
      const side = SIDES[viewIdx];
      const sideColor = this.centers[side];
      const targetPos = getEdgePos(-1, side);

      const current = findCubieByColors(this.state, [dColor, sideColor]);
      if (posEquals(current.position, targetPos) && current.stickers.D === dColor) {
        continue;
      }

      const moves: MoveNotation[] = [];
      let sim = this.state;

      if (current.position[1] === -1) {
        const curSideIdx = getUEdgeSideIndex(current.position);
        const lift = mapMovesFromView(['F2'], curSideIdx);
        moves.push(...lift);
        sim = applyMoves(sim, lift);
      } else if (current.position[1] === 0) {
        const midView = getMiddleEdgeViewIndex(current.position);
        const lift = mapMovesFromView(['R', 'U', "R'"], midView);
        moves.push(...lift);
        sim = applyMoves(sim, lift);
      }

      const inU = findCubieByColors(sim, [dColor, sideColor]);
      const alignU = uTurnsToAlign(getUEdgeSideIndex(inU.position), viewIdx);
      moves.push(...alignU);
      sim = applyMoves(sim, alignU);

      const aligned = findCubieByColors(sim, [dColor, sideColor]);
      if (aligned.stickers.U === dColor) {
        moves.push(...mapMovesFromView(['F2'], viewIdx));
      } else {
        moves.push(...mapMovesFromView(["U'", "R'", 'F', 'R'], viewIdx));
      }

      this.emit(
        stage,
        `Solve ${dName}-${this.colorName(sideColor)} cross edge`,
        `Insert the ${dName}-${this.colorName(sideColor)} edge into the bottom cross.`,
        moves
      );
    }
  }

  // =========================================================================
  // 2. F2L (First Two Layers — 4 corner+edge slots)
  // =========================================================================
  private isF2LSlotSolved(s: CubeState, viewIdx: number): boolean {
    const fSide = SIDES[viewIdx];
    const rSide = getRightNeighbor(fSide);
    const dColor = this.centers.D;
    const fColor = this.centers[fSide];
    const rColor = this.centers[rSide];

    const corner = getCubieAt(s, getCornerPos(-1, fSide, rSide));
    const edge = getCubieAt(s, getEdgePos(0, fSide, rSide));
    return (
      corner.stickers.D === dColor &&
      corner.stickers[fSide] === fColor &&
      corner.stickers[rSide] === rColor &&
      edge.stickers[fSide] === fColor &&
      edge.stickers[rSide] === rColor
    );
  }

  solveF2L() {
    const stage = '2. F2L Pairs';
    const dColor = this.centers.D;

    for (let viewIdx = 0; viewIdx < 4; viewIdx++) {
      if (this.isF2LSlotSolved(this.state, viewIdx)) continue;

      const fSide = SIDES[viewIdx];
      const rSide = getRightNeighbor(fSide);
      const fColor = this.centers[fSide];
      const rColor = this.centers[rSide];
      const pairLabel = `${this.colorName(fColor)}-${this.colorName(rColor)}`;

      const moves: MoveNotation[] = [];
      let sim = this.state;

      // 2a. Extract corner and/or edge from lower slots into U if needed (without disturbing prior solved slots!)
      const corner0 = findCubieByColors(sim, [dColor, fColor, rColor]);
      if (corner0.position[1] === -1) {
        const cView = getCornerViewIndex(corner0.position);
        const pop = mapMovesFromView(['R', 'U', "R'"], cView);
        moves.push(...pop);
        sim = applyMoves(sim, pop);
      }

      const edge0 = findCubieByColors(sim, [fColor, rColor]);
      if (edge0.position[1] === 0) {
        const eView = getMiddleEdgeViewIndex(edge0.position);
        // Make sure popping edge doesn't pull our corner back down into D:
        // Pick U setup so our corner isn't sitting at UFR of eView before R U R'
        let chosenPop = mapMovesFromView(['R', 'U', "R'"], eView);
        for (const preU of U_CANDIDATES) {
          const cand = [...preU, ...mapMovesFromView(['R', 'U', "R'"], eView)];
          const test = applyMoves(sim, cand);
          const cAfter = findCubieByColors(test, [dColor, fColor, rColor]);
          const eAfter = findCubieByColors(test, [fColor, rColor]);
          if (cAfter.position[1] === 1 && eAfter.position[1] === 1) {
            chosenPop = cand;
            break;
          }
        }
        moves.push(...chosenPop);
        sim = applyMoves(sim, chosenPop);
      }

      // 2b. Try direct canonical F2L pairing + insert triggers (pre-aligned with U)
      let matchedAlg: { name: string; moves: MoveNotation[] } | null = null;
      for (const f2l of F2L_ALGS) {
        for (const preU of U_CANDIDATES) {
          const seq = [...preU, ...mapMovesFromView(f2l.moves, viewIdx)];
          const test = applyMoves(sim, seq);
          if (this.isF2LSlotSolved(test, viewIdx)) {
            matchedAlg = { name: f2l.name, moves: seq };
            break;
          }
        }
        if (matchedAlg) break;
      }

      if (matchedAlg) {
        moves.push(...matchedAlg.moves);
        this.emit(
          stage,
          `Pair & insert ${pairLabel} F2L slot`,
          `Pair the ${pairLabel} corner and edge in the top layer and slot them together into the First Two Layers.`,
          moves,
          `F2L: ${matchedAlg.name}`
        );
        continue;
      }

      // 2c. Guaranteed slot-safe fallback: solve corner then edge cleanly in one combined F2L step
      const cInU = findCubieByColors(sim, [dColor, fColor, rColor]);
      const alignC = uTurnsToAlign(getCornerViewIndex(cInU.position), viewIdx);
      moves.push(...alignC);
      sim = applyMoves(sim, alignC);

      const cAligned = findCubieByColors(sim, [dColor, fColor, rColor]);
      let cornerInsert: MoveNotation[];
      if (cAligned.stickers[fSide] === dColor) {
        cornerInsert = mapMovesFromView(['U', 'R', "U'", "R'"], viewIdx);
      } else if (cAligned.stickers[rSide] === dColor) {
        cornerInsert = mapMovesFromView(["U'", "F'", 'U', 'F'], viewIdx);
      } else {
        cornerInsert = mapMovesFromView(['R', 'U2', "R'", 'U2', "F'", 'U', 'F'], viewIdx);
      }
      moves.push(...cornerInsert);
      sim = applyMoves(sim, cornerInsert);

      // Edge may have been pulled into FR during corner insert; pop if needed
      let eCur = findCubieByColors(sim, [fColor, rColor]);
      if (
        !(
          posEquals(eCur.position, getEdgePos(0, fSide, rSide)) &&
          eCur.stickers[fSide] === fColor &&
          eCur.stickers[rSide] === rColor
        )
      ) {
        if (eCur.position[1] === 0) {
          const eView = getMiddleEdgeViewIndex(eCur.position);
          const popE = mapMovesFromView(['U', 'R', "U'", "R'", "U'", "F'", 'U', 'F'], eView);
          moves.push(...popE);
          sim = applyMoves(sim, popE);
          eCur = findCubieByColors(sim, [fColor, rColor]);
        }

        const curESide = getUEdgeSideIndex(eCur.position);
        if (eCur.stickers.U === rColor) {
          moves.push(
            ...uTurnsToAlign(curESide, viewIdx),
            ...mapMovesFromView(['U', 'R', "U'", "R'", "U'", "F'", 'U', 'F'], viewIdx)
          );
        } else {
          const rView = (viewIdx + 1) % 4;
          moves.push(
            ...uTurnsToAlign(curESide, rView),
            ...mapMovesFromView(["U'", "L'", 'U', 'L', 'U', 'F', "U'", "F'"], rView)
          );
        }
      }

      this.emit(
        stage,
        `Complete ${pairLabel} F2L slot`,
        `Seat the ${pairLabel} corner and edge into their First Two Layers slot.`,
        moves,
        'F2L Slot'
      );
    }
  }

  // =========================================================================
  // 3. 2-Look OLL (Orient Last Layer)
  // =========================================================================
  private isTopFaceOriented(s: CubeState): boolean {
    const uColor = this.centers.U;
    for (const x of [-1, 0, 1]) {
      for (const z of [-1, 0, 1]) {
        if (getCubieAt(s, [x, 1, z]).stickers.U !== uColor) return false;
      }
    }
    return true;
  }

  solveOLL() {
    const uColor = this.centers.U;
    const uName = this.colorName(uColor);
    const stage = `3. OLL (${uName} Top)`;

    // 3a. Edge OLL (EOLL) -> form top cross
    for (let guard = 0; guard < 3; guard++) {
      const oriented = SIDES.map((s) => getCubieAt(this.state, getEdgePos(1, s)).stickers.U === uColor);
      const count = oriented.filter(Boolean).length;
      if (count === 4) break;

      if (count === 0) {
        this.emit(
          stage,
          'Orient top edges (Dot → L-shape)',
          `No top edges show ${uName} yet — run F R U R' U' F' to orient two adjacent edges.`,
          parseMoveSequence("F R U R' U' F'"),
          'EOLL: Dot'
        );
      } else if (oriented[0] && oriented[2]) {
        this.emit(
          stage,
          'Orient top edges (Line → Cross)',
          `Hold the ${uName} line horizontally and run F R U R' U' F'.`,
          mapMovesFromView(parseMoveSequence("F R U R' U' F'"), 1),
          'EOLL: Line'
        );
      } else if (oriented[1] && oriented[3]) {
        this.emit(
          stage,
          'Orient top edges (Line → Cross)',
          `Hold the ${uName} line horizontally and run F R U R' U' F'.`,
          parseMoveSequence("F R U R' U' F'"),
          'EOLL: Line'
        );
      } else {
        let viewIdx = 0;
        for (let v = 0; v < 4; v++) {
          if (oriented[(v + 2) % 4] && oriented[(v + 3) % 4]) {
            viewIdx = v;
            break;
          }
        }
        this.emit(
          stage,
          'Orient top edges (L-shape → Cross)',
          `Hold the ${uName} L-shape at back-left and run F U R U' R' F'.`,
          mapMovesFromView(parseMoveSequence("F U R U' R' F'"), viewIdx),
          'EOLL: L-Shape'
        );
      }
    }

    if (this.isTopFaceOriented(this.state)) return;

    // 3b. Corner OLL (OCLL) — match exact named case from the 7-case table
    for (const alg of OCLL_ALGS) {
      for (let v = 0; v < 4; v++) {
        const mapped = mapMovesFromView(alg.moves, v);
        if (this.isTopFaceOriented(applyMoves(this.state, mapped))) {
          this.emit(stage, `Orient top corners (${alg.name})`, alg.description, mapped, alg.name);
          return;
        }
      }
    }
  }

  // =========================================================================
  // 4. 2-Look PLL (Permute Last Layer)
  // =========================================================================
  private areTopCornersPermuted(s: CubeState): boolean {
    // Check if there exists a U turn aligning all 4 top corners with their side centers
    for (const auf of U_CANDIDATES) {
      const test = applyMoves(s, auf);
      const ok = SIDES.every((fSide) => {
        const rSide = getRightNeighbor(fSide);
        const c = getCubieAt(test, getCornerPos(1, fSide, rSide));
        return c.stickers[fSide] === this.centers[fSide] && c.stickers[rSide] === this.centers[rSide];
      });
      if (ok) return true;
    }
    return false;
  }

  solvePLL() {
    const stage = '4. PLL (Finish)';

    // 4a. Corner Permutation (CPLL)
    if (!this.areTopCornersPermuted(this.state)) {
      let solvedCpll = false;
      for (const alg of CPLL_ALGS) {
        for (let v = 0; v < 4; v++) {
          const mapped = mapMovesFromView(alg.moves, v);
          if (this.areTopCornersPermuted(applyMoves(this.state, mapped))) {
            this.emit(stage, `Permute top corners (${alg.name})`, alg.description, mapped, alg.name);
            solvedCpll = true;
            break;
          }
        }
        if (solvedCpll) break;
      }
    }

    // 4b. Edge Permutation (EPLL) + AUF check
    const isSolvedWithAuf = (s: CubeState): MoveNotation[] | null => {
      for (const auf of U_CANDIDATES) {
        if (isCubeSolved(applyMoves(s, auf))) return auf;
      }
      return null;
    };

    if (isSolvedWithAuf(this.state) === null) {
      let solvedEpll = false;
      for (const alg of EPLL_ALGS) {
        for (let v = 0; v < 4; v++) {
          const mapped = mapMovesFromView(alg.moves, v);
          if (isSolvedWithAuf(applyMoves(this.state, mapped)) !== null) {
            this.emit(stage, `Permute top edges (${alg.name})`, alg.description, mapped, alg.name);
            solvedEpll = true;
            break;
          }
        }
        if (solvedEpll) break;
      }
    }

    // 4c. Final AUF
    const auf = isSolvedWithAuf(this.state);
    if (auf && auf.length > 0) {
      this.emit(
        stage,
        'Final AUF alignment',
        'Align the top layer with the side centers to complete the CFOP solve!',
        auf,
        'AUF'
      );
    }
  }

  solve(): SolverStep[] {
    if (isCubeSolved(this.state)) return [];
    this.solveCross();
    this.solveF2L();
    this.solveOLL();
    this.solvePLL();
    return this.steps;
  }
}

export const cfopSolver: SolverPlugin = {
  id: 'cfop',
  name: 'CFOP Speedsolve (2-Look)',
  badge: 'Color-neutral',
  description:
    'Color-neutral speedcubing method (Cross → F2L Pairs → 2-Look OLL → 2-Look PLL) that continues from your existing cross/F2L progress.',
  async solve(state: CubeState): Promise<SolverResult> {
    const start = performance.now();

    if (isCubeSolved(state)) {
      return {
        solverId: this.id,
        solverName: this.name,
        steps: [],
        allMoves: [],
        computeTimeMs: Math.round(performance.now() - start),
        summary: 'Cube is already solved!',
      };
    }

    const baseFace = selectBestBaseFace(state);
    const rotated = conjugateCubeToBase(state, baseFace);
    const builder = new CfopBuilder(rotated);
    const steps = unconjugateStepsFromBase(builder.solve(), baseFace);
    const allMoves = steps.flatMap((s) => s.moves);

    return {
      solverId: this.id,
      solverName: this.name,
      steps,
      allMoves,
      computeTimeMs: Math.round(performance.now() - start),
      summary: `Solved via CFOP in ${allMoves.length} moves across ${steps.length} steps.`,
    };
  },
};
