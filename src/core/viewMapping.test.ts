import { describe, expect, it } from 'vitest';
import { getViewRelativeFaces, mapViewMoveToWorld } from './viewMapping';

describe('viewMapping (camera-relative intuitive controls)', () => {
  it('returns identity mapping for standard front-isometric view', () => {
    const map = getViewRelativeFaces([6.6, 5.2, 7.0], [0, 1, 0]);
    expect(map).toEqual({
      F: 'F',
      B: 'B',
      U: 'U',
      D: 'D',
      R: 'R',
      L: 'L',
    });
  });

  it('maps faces accurately when orbiting to the Back (Blue) face', () => {
    const map = getViewRelativeFaces([0, 0.25, -9.5], [0, 1, 0]);
    expect(map).toEqual({
      F: 'B',
      B: 'F',
      U: 'U',
      D: 'D',
      R: 'L',
      L: 'R',
    });
  });

  it('maps faces accurately when orbiting to the Right (Red) face', () => {
    const map = getViewRelativeFaces([9.5, 0.25, 0], [0, 1, 0]);
    expect(map).toEqual({
      F: 'R',
      B: 'L',
      U: 'U',
      D: 'D',
      R: 'B',
      L: 'F',
    });
  });

  it('maps faces accurately when cube is flipped completely upside down (rolled 180 deg around Z)', () => {
    // Camera still in front (+Z), but camera.up is pointing down (0, -1, 0)
    const map = getViewRelativeFaces([0, 0, 9.5], [0, -1, 0]);
    expect(map).toEqual({
      F: 'F',
      B: 'B',
      U: 'D',
      D: 'U',
      R: 'L',
      L: 'R',
    });
  });

  it('maps faces accurately when orbited over the pole to the back upside down', () => {
    // Looking at Back (-Z) with camera up = (0, -1, 0)
    const map = getViewRelativeFaces([0, 0, -9.5], [0, -1, 0]);
    expect(map).toEqual({
      F: 'B',
      B: 'F',
      U: 'D',
      D: 'U',
      R: 'R',
      L: 'L',
    });
  });

  it('maps outer and middle slice moves cleanly across rotated & upside-down views', () => {
    const backView = getViewRelativeFaces([0, 0.25, -9.5], [0, 1, 0]);
    expect(mapViewMoveToWorld('R', backView)).toBe('L');
    expect(mapViewMoveToWorld("R'", backView)).toBe("L'");
    expect(mapViewMoveToWorld('F2', backView)).toBe('B2');
    expect(mapViewMoveToWorld('M', backView)).toBe("M'");
    expect(mapViewMoveToWorld('S', backView)).toBe("S'");

    const upsideDown = getViewRelativeFaces([0, 0, 9.5], [0, -1, 0]);
    expect(mapViewMoveToWorld('U', upsideDown)).toBe('D');
    expect(mapViewMoveToWorld('R', upsideDown)).toBe('L');
    expect(mapViewMoveToWorld('M', upsideDown)).toBe("M'");
    expect(mapViewMoveToWorld('E', upsideDown)).toBe("E'");
  });

  it('always produces 6 distinct faces for arbitrary 3D orientations', () => {
    const cases: [[number, number, number], [number, number, number]][] = [
      [[0, 9.5, 0.01], [0, 0, -1]], // looking straight down at Top
      [[0, -9.5, 0.01], [0, 0, 1]], // looking straight up at Bottom
      [[-5, -4, -6], [0.2, -0.9, 0.3]], // arbitrary upside-down diagonal
      [[3, 7, -4], [-0.5, 0.6, 0.6]],
    ];

    for (const [pos, up] of cases) {
      const map = getViewRelativeFaces(pos, up);
      const unique = new Set(Object.values(map));
      expect(unique.size).toBe(6);
    }
  });
});
