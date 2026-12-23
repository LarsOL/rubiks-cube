declare module 'cubejs' {
  class Cube {
    constructor(other?: Cube);
    static fromString(facelets: string): Cube;
    static initSolver(): void;
    move(alg: string): this;
    solve(maxDepth?: number): string;
    asString(): string;
    isSolved(): boolean;
  }
  export default Cube;
}
