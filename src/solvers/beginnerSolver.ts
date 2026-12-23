import {
  applyMoves,
  cloneCubeState,
  getCenterColors,
  isCubeSolved,
  parseMove,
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

/**
 * Maps a local move written from a front-facing view (`viewIdx`: 0=F, 1=R, 2=B, 3=L)
 * into world Singmaster notation while keeping U on top and D on bottom.
 */
function mapFaceFromView(face: Face, viewIdx: number): Face {
  if (face === 'U' || face === 'D') return face;
  const localIdx = SIDES.indexOf(face);
  return SIDES[(localIdx + viewIdx) % 4];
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
  if (!found) {
    throw new Error(`Could not find cubie with colors [${colors.join(', ')}]`);
  }
  return found;
}

function getCubieAt(state: CubeState, pos: [number, number, number]): Cubie {
  const found = state.cubies.find((c) => posEquals(c.position, pos));
  if (!found) throw new Error(`No cubie at (${pos.join(',')})`);
  return found;
}

/**
 * Returns the U-turn sequence (0, U, U2, or U') needed to bring a cubie in the U layer
 * from its current side index to a target side index.
 * Note: U clockwise moves F -> L -> B -> R -> F (index -1 mod 4 in [F, R, B, L]).
 *       U' moves F -> R -> B -> L -> F (index +1 mod 4 in [F, R, B, L]).
 */
function uTurnsToAlign(fromIdx: number, toIdx: number): MoveNotation[] {
  const diff = (toIdx - fromIdx + 4) % 4;
  if (diff === 0) return [];
  if (diff === 1) return ["U'"];
  if (diff === 2) return ['U2'];
  return ['U'];
}

function getUEdgeSideIndex(pos: [number, number, number]): number {
  if (pos[2] === 1) return 0; // F
  if (pos[0] === 1) return 1; // R
  if (pos[2] === -1) return 2; // B
  return 3; // L
}

/**
 * For a corner in the U layer, returns the view index where that corner sits at UFR:
 * view 0 (F): UFR = (1, 1, 1)
 * view 1 (R): URB = (1, 1, -1)
 * view 2 (B): ULB = (-1, 1, -1)
 * view 3 (L): UFL = (-1, 1, 1)
 */
function getUCornerViewIndex(pos: [number, number, number]): number {
  const [x, , z] = pos;
  if (x === 1 && z === 1) return 0;
  if (x === 1 && z === -1) return 1;
  if (x === -1 && z === -1) return 2;
  return 3;
}

function getDCornerViewIndex(pos: [number, number, number]): number {
  const [x, , z] = pos;
  if (x === 1 && z === 1) return 0;
  if (x === 1 && z === -1) return 1;
  if (x === -1 && z === -1) return 2;
  return 3;
}

function getMiddleEdgeViewIndex(pos: [number, number, number]): number {
  const [x, , z] = pos;
  if (x === 1 && z === 1) return 0; // FR
  if (x === 1 && z === -1) return 1; // RB
  if (x === -1 && z === -1) return 2; // BL
  return 3; // LF
}

class BeginnerBuilder {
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
      id: `lbl-${this.stepCounter}`,
      stage,
      title,
      explanation,
      moves,
      algorithmName,
    });
  }

  // =========================================================================
  // Stage 1: Bottom (D) Cross
  // =========================================================================
  solveBottomCross() {
    const dColor = this.centers.D;
    const dName = this.colorName(dColor);
    const stage = `1. ${dName} Cross`;

    // If a single D turn immediately aligns an offset cross, do that first instead of rebuilding!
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
      const sideName = this.colorName(sideColor);
      const targetPos = getEdgePos(-1, side);

      const current = findCubieByColors(this.state, [dColor, sideColor]);
      if (posEquals(current.position, targetPos) && current.stickers.D === dColor) {
        continue;
      }

      const moves: MoveNotation[] = [];
      let sim = this.state;

      // 1a. Bring edge to U layer if not already there
      if (current.position[1] === -1) {
        // In D layer at some unsolved side
        const curSideIdx = getUEdgeSideIndex(current.position);
        const lift = mapMovesFromView(['F2'], curSideIdx);
        moves.push(...lift);
        sim = applyMoves(sim, lift);
      } else if (current.position[1] === 0) {
        // In middle layer at FR of some view
        const midView = getMiddleEdgeViewIndex(current.position);
        // R U R' lifts FR to U without breaking any D cross edges
        const lift = mapMovesFromView(['R', 'U', "R'"], midView);
        moves.push(...lift);
        sim = applyMoves(sim, lift);
      }

      // 1b. Align above target slot in U layer
      const inU = findCubieByColors(sim, [dColor, sideColor]);
      const curUSideIdx = getUEdgeSideIndex(inU.position);
      const alignU = uTurnsToAlign(curUSideIdx, viewIdx);
      moves.push(...alignU);
      sim = applyMoves(sim, alignU);

      // 1c. Drop into D cross slot with proper orientation
      const aligned = findCubieByColors(sim, [dColor, sideColor]);
      if (aligned.stickers.U === dColor) {
        const drop = mapMovesFromView(['F2'], viewIdx);
        moves.push(...drop);
      } else {
        // Flipped at UF in viewIdx: U' R' F R inserts it cleanly preserving all other D cross edges
        const flipInsert = mapMovesFromView(["U'", "R'", 'F', 'R'], viewIdx);
        moves.push(...flipInsert);
      }

      this.emit(
        stage,
        `Place ${dName}-${sideName} cross edge`,
        `Bring the ${dName}-${sideName} edge into the top layer, line it up over the ${sideName} center, and drop it into the bottom cross.`,
        moves
      );
    }
  }

  // =========================================================================
  // Stage 2: Bottom (D) Corners
  // =========================================================================
  solveBottomCorners() {
    const dColor = this.centers.D;
    const dName = this.colorName(dColor);
    const stage = `2. ${dName} Corners`;

    for (let viewIdx = 0; viewIdx < 4; viewIdx++) {
      const fSide = SIDES[viewIdx];
      const rSide = getRightNeighbor(fSide);
      const fColor = this.centers[fSide];
      const rColor = this.centers[rSide];
      const targetPos = getCornerPos(-1, fSide, rSide);

      const current = findCubieByColors(this.state, [dColor, fColor, rColor]);
      if (posEquals(current.position, targetPos) && current.stickers.D === dColor) {
        continue;
      }

      const moves: MoveNotation[] = [];
      let sim = this.state;

      // 2a. If trapped in D layer, pop out to U layer with R U R'
      if (current.position[1] === -1) {
        const curView = getDCornerViewIndex(current.position);
        const pop = mapMovesFromView(['R', 'U', "R'"], curView);
        moves.push(...pop);
        sim = applyMoves(sim, pop);
      }

      // 2b. Align directly above target slot (UFR in viewIdx)
      const inU = findCubieByColors(sim, [dColor, fColor, rColor]);
      const curUView = getUCornerViewIndex(inU.position);
      const alignU = uTurnsToAlign(curUView, viewIdx);
      moves.push(...alignU);
      sim = applyMoves(sim, alignU);

      // 2c. Insert UFR into DFR based on where dColor is facing
      const aligned = findCubieByColors(sim, [dColor, fColor, rColor]);
      let algName = 'Corner Insert';
      let insertMoves: MoveNotation[];

      if (aligned.stickers[fSide] === dColor) {
        insertMoves = mapMovesFromView(['U', 'R', "U'", "R'"], viewIdx);
        algName = "U R U' R'";
      } else if (aligned.stickers[rSide] === dColor) {
        insertMoves = mapMovesFromView(["U'", "F'", 'U', 'F'], viewIdx);
        algName = "U' F' U F";
      } else {
        // dColor is on U: twist it to R with R U2 R' U', then insert with U' F' U F
        insertMoves = mapMovesFromView(['R', 'U2', "R'", "U'", "U'", "F'", 'U', 'F'], viewIdx);
        algName = "R U2 R' U2 F' U F";
      }

      moves.push(...insertMoves);

      this.emit(
        stage,
        `Insert ${dName}-${this.colorName(fColor)}-${this.colorName(rColor)} corner`,
        `Position the corner above its home slot between ${this.colorName(fColor)} and ${this.colorName(rColor)}, then slot it into the first layer.`,
        moves,
        algName
      );
    }
  }

  // =========================================================================
  // Stage 3: Middle Layer Edges (F2L Edges)
  // =========================================================================
  solveMiddleLayer() {
    const stage = '3. Middle Layer';

    for (let viewIdx = 0; viewIdx < 4; viewIdx++) {
      const fSide = SIDES[viewIdx];
      const rSide = getRightNeighbor(fSide);
      const fColor = this.centers[fSide];
      const rColor = this.centers[rSide];
      const targetPos = getEdgePos(0, fSide, rSide);

      const current = findCubieByColors(this.state, [fColor, rColor]);
      if (
        posEquals(current.position, targetPos) &&
        current.stickers[fSide] === fColor &&
        current.stickers[rSide] === rColor
      ) {
        continue;
      }

      const moves: MoveNotation[] = [];
      let sim = this.state;

      // 3a. If trapped in middle layer (wrong slot or flipped), pop it into U layer
      if (current.position[1] === 0) {
        const curMidView = getMiddleEdgeViewIndex(current.position);
        const pop = mapMovesFromView(['U', 'R', "U'", "R'", "U'", "F'", 'U', 'F'], curMidView);
        moves.push(...pop);
        sim = applyMoves(sim, pop);
      }

      // 3b. Now edge is in U layer; align side sticker with its matching center and insert
      const inU = findCubieByColors(sim, [fColor, rColor]);
      const curUSideIdx = getUEdgeSideIndex(inU.position);

      if (inU.stickers.U === rColor) {
        // Side sticker is fColor -> align to fSide (viewIdx), insert to the RIGHT
        const alignU = uTurnsToAlign(curUSideIdx, viewIdx);
        const insertRight = mapMovesFromView(['U', 'R', "U'", "R'", "U'", "F'", 'U', 'F'], viewIdx);
        moves.push(...alignU, ...insertRight);
        this.emit(
          stage,
          `Insert ${this.colorName(fColor)}-${this.colorName(rColor)} edge (Right)`,
          `Match the ${this.colorName(fColor)} sticker with the ${this.colorName(fColor)} center and use the Right-Insert trigger to drop it into the middle layer.`,
          moves,
          'Right Edge Insert'
        );
      } else {
        // Side sticker is rColor -> align to rSide ((viewIdx + 1) % 4), insert to the LEFT
        const rViewIdx = (viewIdx + 1) % 4;
        const alignU = uTurnsToAlign(curUSideIdx, rViewIdx);
        const insertLeft = mapMovesFromView(["U'", "L'", 'U', 'L', 'U', 'F', "U'", "F'"], rViewIdx);
        moves.push(...alignU, ...insertLeft);
        this.emit(
          stage,
          `Insert ${this.colorName(fColor)}-${this.colorName(rColor)} edge (Left)`,
          `Match the ${this.colorName(rColor)} sticker with the ${this.colorName(rColor)} center and use the Left-Insert trigger to drop it into the middle layer.`,
          moves,
          'Left Edge Insert'
        );
      }
    }
  }

  // =========================================================================
  // Stage 4: Top (U) Cross (OLL Edges)
  // =========================================================================
  solveTopCross() {
    const uColor = this.centers.U;
    const uName = this.colorName(uColor);
    const stage = `4. ${uName} Cross`;

    for (let guard = 0; guard < 4; guard++) {
      const oriented = SIDES.map((s) => getCubieAt(this.state, getEdgePos(1, s)).stickers.U === uColor);
      const count = oriented.filter(Boolean).length;
      if (count === 4) break;

      if (count === 0) {
        // Dot case -> apply F R U R' U' F' to get L-shape
        this.emit(
          stage,
          `Convert dot to ${uName} L-shape`,
          `No top edges show ${uName} yet. Apply F R U R' U' F' to orient two adjacent top edges.`,
          ['F', 'R', 'U', "R'", "U'", "F'"],
          "F R U R' U' F'"
        );
      } else if (count === 2) {
        // Check if opposite (line) or adjacent (L-shape)
        if (oriented[0] && oriented[2]) {
          // Line along F-B -> view from R (viewIdx 1) so line is horizontal L-R
          this.emit(
            stage,
            `Form the ${uName} Cross from line`,
            `Hold the horizontal ${uName} line across left and right, then run F R U R' U' F' to complete the top cross.`,
            mapMovesFromView(['F', 'R', 'U', "R'", "U'", "F'"], 1),
            "F R U R' U' F'"
          );
        } else if (oriented[1] && oriented[3]) {
          // Line already horizontal (R-L) in view 0
          this.emit(
            stage,
            `Form the ${uName} Cross from line`,
            `Hold the horizontal ${uName} line across left and right, then run F R U R' U' F' to complete the top cross.`,
            ['F', 'R', 'U', "R'", "U'", "F'"],
            "F R U R' U' F'"
          );
        } else {
          // Adjacent L-shape: place the two oriented edges at B and L (indices (v+2)%4 and (v+3)%4)
          // Then F U R U' R' F' solves directly into the full cross!
          let viewIdx = 0;
          for (let v = 0; v < 4; v++) {
            if (oriented[(v + 2) % 4] && oriented[(v + 3) % 4]) {
              viewIdx = v;
              break;
            }
          }
          this.emit(
            stage,
            `Form the ${uName} Cross from L-shape`,
            `Place the two oriented ${uName} edges at the back and left (9 o'clock), then run F U R U' R' F' to form the cross.`,
            mapMovesFromView(['F', 'U', 'R', "U'", "R'", "F'"], viewIdx),
            "F U R U' R' F'"
          );
        }
      }
    }
  }

  // =========================================================================
  // Stage 5: Align Top (U) Cross Edges
  // =========================================================================
  alignTopCrossEdges() {
    const stage = '5. Align Top Edges';

    const countMatches = (s: CubeState): boolean[] =>
      SIDES.map((side) => getCubieAt(s, getEdgePos(1, side)).stickers[side] === this.centers[side]);

    // Find a U rotation that maximizes matched edges (at least 2 always exist)
    const alignBestU = () => {
      const candidates: MoveNotation[][] = [[], ['U'], ['U2'], ["U'"]];
      let bestMoves: MoveNotation[] = [];
      let bestCount = -1;
      for (const cand of candidates) {
        const next = applyMoves(this.state, cand);
        const matches = countMatches(next).filter(Boolean).length;
        if (matches > bestCount) {
          bestCount = matches;
          bestMoves = cand;
        }
      }
      if (bestMoves.length > 0) {
        this.emit(
          stage,
          'Line up matching top edges',
          'Rotate the top face so the maximum number of cross edges match their side centers.',
          bestMoves
        );
      }
    };

    for (let guard = 0; guard < 4; guard++) {
      alignBestU();
      const matches = countMatches(this.state);
      const count = matches.filter(Boolean).length;
      if (count === 4) break;

      // Sune (R U R' U R U2 R' U) swaps F and L edges while keeping B and R fixed!
      // Wait: verify which two edges stay fixed under Sune + U:
      // Let's test all 4 views dynamically on a simulation so it is 100% invariant!
      let solvedView = -1;
      for (let v = 0; v < 4; v++) {
        const alg = mapMovesFromView(['R', 'U', "R'", 'U', 'R', 'U2', "R'", 'U'], v);
        const testState = applyMoves(this.state, alg);
        // Check if any U rotation after this solves all 4 edges
        for (const u of [[], ['U'], ['U2'], ["U'"]] as MoveNotation[][]) {
          if (countMatches(applyMoves(testState, u)).every(Boolean)) {
            solvedView = v;
            break;
          }
        }
        if (solvedView !== -1) break;
      }

      const chosenView = solvedView !== -1 ? solvedView : 0;
      this.emit(
        stage,
        solvedView !== -1 ? 'Swap remaining top edges (Sune)' : 'Convert opposite edges to adjacent (Sune)',
        solvedView !== -1
          ? 'Apply the Sune algorithm to swap the two unmatched adjacent edges into their correct sides.'
          : 'Opposite edges match; run Sune once so two adjacent edges can be aligned next.',
        mapMovesFromView(['R', 'U', "R'", 'U', 'R', 'U2', "R'", 'U'], chosenView),
        'Sune'
      );
    }
  }

  // =========================================================================
  // Stage 6: Position Top (U) Corners (Niklas)
  // =========================================================================
  positionTopCorners() {
    const stage = '6. Position Top Corners';

    const isCornerInPlace = (s: CubeState, viewIdx: number): boolean => {
      const fSide = SIDES[viewIdx];
      const rSide = getRightNeighbor(fSide);
      const cubie = getCubieAt(s, getCornerPos(1, fSide, rSide));
      const actual = Object.values(cubie.stickers).sort().join('');
      const expected = [this.centers.U, this.centers[fSide], this.centers[rSide]].sort().join('');
      return actual === expected;
    };

    for (let guard = 0; guard < 5; guard++) {
      const inPlace = [0, 1, 2, 3].map((v) => isCornerInPlace(this.state, v));
      const count = inPlace.filter(Boolean).length;
      if (count === 4) break;

      // Niklas (U R U' L' U R' U' L) keeps UFR (viewIdx) fixed and 3-cycles the other 3 corners
      const anchorView = inPlace.indexOf(true);
      const chosenView = anchorView !== -1 ? anchorView : 0;
      const alg = mapMovesFromView(['U', 'R', "U'", "L'", 'U', "R'", "U'", 'L'], chosenView);

      this.emit(
        stage,
        anchorView !== -1 ? 'Cycle 3 top corners into place' : 'Find a matching top corner',
        anchorView !== -1
          ? 'Keep the correctly positioned corner at Front-Right and run Niklas to cycle the other three corners into their home slots.'
          : 'No top corners are in their home spot yet; run Niklas once to lock one corner in place.',
        alg,
        'Niklas'
      );
    }
  }

  // =========================================================================
  // Stage 7: Orient Top (U) Corners & Finish
  // =========================================================================
  orientTopCorners() {
    const uColor = this.centers.U;
    const uName = this.colorName(uColor);
    const stage = `7. Orient ${uName} Corners`;

    const allTopOriented = () =>
      [0, 1, 2, 3].every((v) => {
        const fSide = SIDES[v];
        const rSide = getRightNeighbor(fSide);
        return getCubieAt(this.state, getCornerPos(1, fSide, rSide)).stickers.U === uColor;
      });

    if (!allTopOriented()) {
      for (let slot = 0; slot < 4; slot++) {
        const cornerAtUFR = () => getCubieAt(this.state, [1, 1, 1]);
        if (cornerAtUFR().stickers.U !== uColor) {
          const twistMoves: MoveNotation[] = [];
          let sim = this.state;
          for (let rep = 0; rep < 6; rep++) {
            const trig: MoveNotation[] = ["R'", "D'", 'R', 'D'];
            twistMoves.push(...trig);
            sim = applyMoves(sim, trig);
            if (getCubieAt(sim, [1, 1, 1]).stickers.U === uColor) break;
          }

          this.emit(
            stage,
            `Twist corner ${slot + 1} so ${uName} faces up`,
            `Repeat R' D' R D until the Front-Right corner's ${uName} sticker faces upward. The bottom layer temporarily scrambles — this is normal and restores itself!`,
            twistMoves,
            "R' D' R D"
          );
        }

        // Bring next top corner to UFR (only if more corners still need orientation)
        if (!allTopOriented()) {
          this.emit(
            stage,
            'Bring next unoriented corner to Front-Right',
            'Turn ONLY the top face (U) to bring the next corner into the Front-Right slot.',
            ['U']
          );
        }
      }
    }

    // Final AUF (Align U Face) to line up top layer with side centers
    const aufCandidates: MoveNotation[][] = [[], ['U'], ['U2'], ["U'"]];
    for (const auf of aufCandidates) {
      if (isCubeSolved(applyMoves(this.state, auf))) {
        if (auf.length > 0) {
          this.emit(
            stage,
            'Final top layer alignment',
            'Turn the top layer into alignment to complete the solve!',
            auf,
            'AUF'
          );
        }
        break;
      }
    }
  }

  solve(): SolverStep[] {
    if (isCubeSolved(this.state)) return [];
    this.solveBottomCross();
    this.solveBottomCorners();
    this.solveMiddleLayer();
    this.solveTopCross();
    this.alignTopCrossEdges();
    this.positionTopCorners();
    this.orientTopCorners();
    return this.steps;
  }
}

export const beginnerSolver: SolverPlugin = {
  id: 'beginner-lbl',
  name: "Beginner's Layer-by-Layer",
  badge: 'Color-neutral',
  description:
    'Color-neutral 7-stage human tutorial method (auto-detects your existing cross & first layer) with step-by-step instructions.',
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
    const builder = new BeginnerBuilder(rotated);
    const steps = unconjugateStepsFromBase(builder.solve(), baseFace);
    const allMoves = steps.flatMap((s) => s.moves);

    return {
      solverId: this.id,
      solverName: this.name,
      steps,
      allMoves,
      computeTimeMs: Math.round(performance.now() - start),
      summary: `Solved in ${allMoves.length} moves across ${steps.length} human-friendly steps.`,
    };
  },
};
