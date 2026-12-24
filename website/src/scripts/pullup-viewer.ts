/**
 * Reusable zero-dependency WebGL pull-up papercraft renderer for the stringfold website.
 * Supports:
 * - Smooth spring-damped pull-up interpolation (t = 0 flat net -> t = 1 upright 3D sculpture)
 * - Scroll-choreographed camera sweep (top-down cutting mat -> sculptural 3/4 view)
 * - Zdog-inspired click/touch drag-to-orbit with smooth velocity inertia
 * - Off-screen pause via IntersectionObserver for silky multi-canvas performance
 */

export interface SimFace {
  face_id: number;
  parent_face_id: number | null;
  dof: number;
  region_id: number | null;
  pts: [number, number][];
  tris: [number, number, number][];
  hinge: [[number, number], [number, number]] | null;
  fold_direction: string;
  status: string;
}

export interface SimEdge {
  face_id: number;
  p0: [number, number];
  p1: [number, number];
  edge_type: string;
  fold_direction: string;
}

export interface SimHole {
  hole_id: number;
  face_id: number;
  x: number;
  y: number;
  diameter_mm: number;
}

export interface SimString {
  string_id: number;
  label: string;
  color: string;
  flat_length_mm: number;
  target_length_mm: number;
  simulated_length_mm: number;
  pull_in_mm: number;
  steps: {
    hole_id: number;
    entry_side: string;
    waypoints?: [number, number, number, number][];
  }[];
}

export interface SimFrame {
  t: number;
  a: number[];
  sl: number[];
  mg: number;
  ag: number;
}

export interface SimData {
  model_name: string;
  root_face_id: number;
  region_count: number;
  is_convex: boolean;
  paper_thickness_mm: number;
  flat_span: number;
  target_span: number;
  target_center: [number, number, number];
  target_center_upright: [number, number, number];
  upright_axis: [number, number, number];
  upright_angle: number;
  upright_trans: [number, number, number];
  region_palette: [number, number, number][];
  faces: SimFace[];
  edges: SimEdge[];
  holes: Record<string, SimHole>;
  strings: SimString[];
  physics_frames: SimFrame[];
  ideal_frames: SimFrame[];
  summary: {
    passed: boolean;
    closed_hinges: number;
    total_hinges: number;
    inverted_hinges: number;
    fk_err_mm: number;
    final_max_gap_mm: number;
    final_mean_gap_mm: number;
    intersections: number;
  };
}

export interface ViewerOptions {
  initialT?: number;
  yaw?: number;
  pitch?: number;
  colorMode?: 'paper' | 'region';
  cameraSweep?: boolean;
  autoSpin?: number;
  showGrid?: boolean;
  onFrame?: (info: { t: number; pulledMm: number; maxGapMm: number }) => void;
}

// ---- Math Helpers ----
type Vec3 = [number, number, number];

function v3Add(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}
function v3Sub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}
function v3Scale(a: Vec3, s: number): Vec3 {
  return [a[0] * s, a[1] * s, a[2] * s];
}
function v3Dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
function v3Cross(a: Vec3, b: Vec3): Vec3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
function v3Len(a: Vec3): number {
  return Math.hypot(a[0], a[1], a[2]);
}
function v3Norm(a: Vec3): Vec3 {
  const l = v3Len(a) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
}
function m3Mul(A: Float64Array, B: Float64Array): Float64Array {
  const C = new Float64Array(9);
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      C[r * 3 + c] = A[r * 3] * B[c] + A[r * 3 + 1] * B[3 + c] + A[r * 3 + 2] * B[6 + c];
    }
  }
  return C;
}
function m3Vec(M: Float64Array, v: Vec3): Vec3 {
  return [
    M[0] * v[0] + M[1] * v[1] + M[2] * v[2],
    M[3] * v[0] + M[4] * v[1] + M[5] * v[2],
    M[6] * v[0] + M[7] * v[1] + M[8] * v[2],
  ];
}
function rodrigues(ax: Vec3, ang: number): Float64Array {
  const c = Math.cos(ang);
  const s = Math.sin(ang);
  const t = 1 - c;
  const [x, y, z] = ax;
  return new Float64Array([
    t * x * x + c,
    t * x * y - s * z,
    t * x * z + s * y,
    t * x * y + s * z,
    t * y * y + c,
    t * y * z - s * x,
    t * x * z - s * y,
    t * y * z + s * x,
    t * z * z + c,
  ]);
}
function mat4Persp(fovRad: number, aspect: number, near: number, far: number): Float32Array {
  const f = 1 / Math.tan(fovRad / 2);
  const nf = 1 / (near - far);
  return new Float32Array([
    f / aspect,
    0,
    0,
    0,
    0,
    f,
    0,
    0,
    0,
    0,
    (far + near) * nf,
    -1,
    0,
    0,
    2 * far * near * nf,
    0,
  ]);
}
function mat4LookAt(eye: Vec3, target: Vec3, up: Vec3): Float32Array {
  const z = v3Norm(v3Sub(eye, target));
  const x = v3Norm(v3Cross(up, z));
  const y = v3Cross(z, x);
  return new Float32Array([
    x[0],
    y[0],
    z[0],
    0,
    x[1],
    y[1],
    z[1],
    0,
    x[2],
    y[2],
    z[2],
    0,
    -v3Dot(x, eye),
    -v3Dot(y, eye),
    -v3Dot(z, eye),
    1,
  ]);
}
function mat4Mul(a: Float32Array, b: Float32Array): Float32Array {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      o[c * 4 + r] =
        a[r] * b[c * 4] +
        a[4 + r] * b[c * 4 + 1] +
        a[8 + r] * b[c * 4 + 2] +
        a[12 + r] * b[c * 4 + 3];
    }
  }
  return o;
}
function hexToRgb(hex: string): Vec3 {
  const v = parseInt(hex.slice(1), 16);
  return [((v >> 16) & 255) / 255, ((v >> 8) & 255) / 255, (v & 255) / 255];
}
function clamp(x: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, x));
}
function smoothstep(x: number): number {
  const s = clamp(x, 0, 1);
  return s * s * (3 - 2 * s);
}

function interpFrame(frames: SimFrame[], t: number): SimFrame {
  if (t <= frames[0].t) return frames[0];
  const last = frames[frames.length - 1];
  if (t >= last.t) return last;
  let lo = 0;
  let hi = frames.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (frames[mid].t <= t) lo = mid;
    else hi = mid;
  }
  const f0 = frames[lo];
  const f1 = frames[hi];
  const u = (t - f0.t) / Math.max(f1.t - f0.t, 1e-9);
  return {
    t,
    a: f0.a.map((v, i) => v + u * (f1.a[i] - v)),
    sl: f0.sl.map((v, i) => v + u * (f1.sl[i] - v)),
    mg: f0.mg + u * (f1.mg - f0.mg),
    ag: f0.ag + u * (f1.ag - f0.ag),
  };
}

function pushTri(arr: number[], p0: Vec3, p1: Vec3, p2: Vec3, n: Vec3, col: number[]): void {
  arr.push(
    p0[0], p0[1], p0[2], n[0], n[1], n[2], col[0], col[1], col[2], col[3],
    p1[0], p1[1], p1[2], n[0], n[1], n[2], col[0], col[1], col[2], col[3],
    p2[0], p2[1], p2[2], n[0], n[1], n[2], col[0], col[1], col[2], col[3]
  );
}

function pushLine(arr: number[], p0: Vec3, p1: Vec3, col: number[]): void {
  arr.push(
    p0[0], p0[1], p0[2], 0, 0, 1, col[0], col[1], col[2], col[3],
    p1[0], p1[1], p1[2], 0, 0, 1, col[0], col[1], col[2], col[3]
  );
}

function pushTube(arr: number[], p0: Vec3, p1: Vec3, rad: number, col: number[]): void {
  const d = v3Sub(p1, p0);
  const len = v3Len(d);
  if (len < 1e-4) return;
  const u = v3Scale(d, 1 / len);
  const uNeg: Vec3 = [-u[0], -u[1], -u[2]];
  const ref: Vec3 = Math.abs(u[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0];
  const e1 = v3Norm(v3Cross(u, ref));
  const e2 = v3Cross(u, e1);
  const sides = 5;
  const ring0: Vec3[] = [];
  const ring1: Vec3[] = [];
  const norms: Vec3[] = [];
  for (let i = 0; i < sides; i++) {
    const a = (i / sides) * Math.PI * 2;
    const n = v3Add(v3Scale(e1, Math.cos(a)), v3Scale(e2, Math.sin(a)));
    norms.push(n);
    ring0.push(v3Add(p0, v3Scale(n, rad)));
    ring1.push(v3Add(p1, v3Scale(n, rad)));
  }
  for (let i = 0; i < sides; i++) {
    const j = (i + 1) % sides;
    const n = v3Norm(v3Add(norms[i], norms[j]));
    pushTri(arr, ring0[i], ring1[i], ring1[j], n, col);
    pushTri(arr, ring0[i], ring1[j], ring0[j], n, col);
  }
  for (let i = 1; i < sides - 1; i++) {
    pushTri(arr, ring0[0], ring0[i + 1], ring0[i], uNeg, col);
    pushTri(arr, ring1[0], ring1[i], ring1[i + 1], u, col);
  }
}

const VS_SRC = `
  attribute vec3 aPos;
  attribute vec3 aNorm;
  attribute vec4 aCol;
  uniform mat4 uMVP;
  varying vec3 vNorm;
  varying vec4 vCol;
  void main(){
    vNorm = aNorm;
    vCol = aCol;
    gl_Position = uMVP * vec4(aPos, 1.0);
  }
`;

const FS_SRC = `
  precision mediump float;
  varying vec3 vNorm;
  varying vec4 vCol;
  uniform float uLit;
  void main(){
    if (uLit > 0.5) {
      vec3 n = normalize(vNorm);
      vec3 keyL = normalize(vec3(0.48, 0.36, 0.80));
      vec3 fillL = normalize(vec3(-0.68, -0.42, 0.45));
      vec3 rimL = normalize(vec3(0.10, -0.85, 0.35));
      float dKey = max(dot(n, keyL), 0.0);
      float dFill = max(dot(n, fillL), 0.0) * 0.36;
      float dRim = max(dot(n, rimL), 0.0) * 0.22;
      float hemi = 0.40 + 0.16 * n.z;
      float shade = clamp(hemi + 0.56 * dKey + dFill + dRim, 0.26, 1.16);
      vec3 tint = vec3(0.98, 0.99, 1.02);
      gl_FragColor = vec4(vCol.rgb * shade * tint, vCol.a);
    } else {
      gl_FragColor = vCol;
    }
  }
`;

export class PullupViewer {
  private canvas: HTMLCanvasElement;
  private gl: WebGLRenderingContext;
  private buf: WebGLBuffer;
  private aPos: number;
  private aNorm: number;
  private aCol: number;
  private uMVP: WebGLUniformLocation;
  private uLit: WebGLUniformLocation;

  private sim: SimData | null = null;
  private gridLines: number[] = [];
  private flatCenter: Vec3 = [0, 0, 0];

  public t: number;
  public targetT: number;
  public playing = false;
  public colorMode: 'paper' | 'region';
  public cameraSweep: boolean;
  public showGrid: boolean;

  private baseYaw: number;
  private basePitch: number;
  private userYawOffset = 0;
  private userPitchOffset = 0;
  private velYaw = 0;
  private velPitch = 0;
  private autoSpin: number;
  private autoSpinAngle = 0;
  private dragging = false;
  private lastX = 0;
  private lastY = 0;
  private visible = true;
  private rafId = 0;
  private prevTs = performance.now();
  private onFrame?: ViewerOptions['onFrame'];
  private io: IntersectionObserver;

  constructor(canvas: HTMLCanvasElement, opts: ViewerOptions = {}) {
    this.canvas = canvas;
    const gl = canvas.getContext('webgl', { antialias: true, alpha: true });
    if (!gl) throw new Error('WebGL not supported');
    this.gl = gl;

    const prog = gl.createProgram()!;
    const compile = (type: number, src: string) => {
      const s = gl.createShader(type)!;
      gl.shaderSource(s, src);
      gl.compileShader(s);
      return s;
    };
    gl.attachShader(prog, compile(gl.VERTEX_SHADER, VS_SRC));
    gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, FS_SRC));
    gl.linkProgram(prog);
    gl.useProgram(prog);

    this.aPos = gl.getAttribLocation(prog, 'aPos');
    this.aNorm = gl.getAttribLocation(prog, 'aNorm');
    this.aCol = gl.getAttribLocation(prog, 'aCol');
    this.uMVP = gl.getUniformLocation(prog, 'uMVP')!;
    this.uLit = gl.getUniformLocation(prog, 'uLit')!;
    this.buf = gl.createBuffer()!;

    this.t = opts.initialT ?? 0;
    this.targetT = this.t;
    this.baseYaw = opts.yaw ?? 0.68;
    this.basePitch = opts.pitch ?? 0.34;
    this.colorMode = opts.colorMode ?? 'paper';
    this.cameraSweep = opts.cameraSweep ?? false;
    this.autoSpin = opts.autoSpin ?? 0.12;
    this.showGrid = opts.showGrid ?? true;
    this.onFrame = opts.onFrame;

    this.bindPointerEvents();

    this.io = new IntersectionObserver(
      (entries) => {
        this.visible = entries[0]?.isIntersecting ?? true;
        if (this.visible && !this.rafId) {
          this.prevTs = performance.now();
          this.rafId = requestAnimationFrame(this.loop);
        }
      },
      { threshold: 0.02 }
    );
    this.io.observe(canvas);
    this.rafId = requestAnimationFrame(this.loop);
  }

  public setData(
    sim: SimData,
    overrides?: { yaw?: number; pitch?: number; colorMode?: 'paper' | 'region' }
  ): void {
    this.sim = sim;
    if (overrides?.yaw !== undefined) this.baseYaw = overrides.yaw;
    if (overrides?.pitch !== undefined) this.basePitch = overrides.pitch;
    if (overrides?.colorMode !== undefined) this.colorMode = overrides.colorMode;
    this.userYawOffset = 0;
    this.userPitchOffset = 0;
    this.velYaw = 0;
    this.velPitch = 0;

    // Compute flat net centroid for smooth camera pan transition from t=0 to t=1
    let minX = Infinity,
      maxX = -Infinity,
      minY = Infinity,
      maxY = -Infinity;
    for (const f of sim.faces) {
      for (const [x, y] of f.pts) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
    this.flatCenter = [0.5 * (minX + maxX), 0.5 * (minY + maxY), 0];

    // Build sleek studio cutting-mat grid
    this.gridLines = [];
    const half = Math.ceil(Math.max(120, sim.flat_span * 0.72) / 20) * 20;
    const step = 20;
    const z = -0.8;
    for (let g = -half; g <= half; g += step) {
      const major = g === 0;
      const col = major ? [0.22, 0.34, 0.48, 0.55] : [0.13, 0.19, 0.28, 0.36];
      pushLine(this.gridLines, [g, -half, z], [g, half, z], col);
      pushLine(this.gridLines, [-half, g, z], [half, g, z], col);
    }
  }

  public setTargetT(nextT: number, immediate = false): void {
    this.targetT = clamp(nextT, 0, 1);
    if (immediate) this.t = this.targetT;
  }

  public setColorMode(mode: 'paper' | 'region'): void {
    this.colorMode = mode;
  }

  public togglePlay(): boolean {
    if (!this.playing && this.targetT >= 0.99) {
      this.targetT = 0;
      this.t = 0;
    }
    this.playing = !this.playing;
    return this.playing;
  }

  public destroy(): void {
    cancelAnimationFrame(this.rafId);
    this.io.disconnect();
  }

  private bindPointerEvents(): void {
    const onDown = (x: number, y: number) => {
      this.dragging = true;
      this.lastX = x;
      this.lastY = y;
      this.velYaw = 0;
      this.velPitch = 0;
    };
    const onMove = (x: number, y: number) => {
      if (!this.dragging) return;
      const dx = x - this.lastX;
      const dy = y - this.lastY;
      this.lastX = x;
      this.lastY = y;
      const dYaw = -dx * 0.0085;
      const dPitch = dy * 0.0075;
      this.userYawOffset += dYaw;
      this.userPitchOffset = clamp(this.userPitchOffset + dPitch, -0.95, 1.15);
      this.velYaw = dYaw;
      this.velPitch = dPitch;
    };
    const onUp = () => {
      this.dragging = false;
    };

    this.canvas.addEventListener('pointerdown', (e) => {
      this.canvas.setPointerCapture(e.pointerId);
      onDown(e.clientX, e.clientY);
    });
    this.canvas.addEventListener('pointermove', (e) => onMove(e.clientX, e.clientY));
    this.canvas.addEventListener('pointerup', onUp);
    this.canvas.addEventListener('pointercancel', onUp);
  }

  private computeFK(angles: number[]): { R: Map<number, Float64Array>; T: Map<number, Vec3> } {
    const sim = this.sim!;
    const R = new Map<number, Float64Array>();
    const T = new Map<number, Vec3>();
    const I3 = new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
    R.set(sim.root_face_id, I3);
    T.set(sim.root_face_id, [0, 0, 0]);
    for (const f of sim.faces) {
      if (f.parent_face_id === null || !f.hinge) continue;
      const Rp = R.get(f.parent_face_id)!;
      const tp = T.get(f.parent_face_id)!;
      const pa = v3Add(m3Vec(Rp, [f.hinge[0][0], f.hinge[0][1], 0]), tp);
      const pb = v3Add(m3Vec(Rp, [f.hinge[1][0], f.hinge[1][1], 0]), tp);
      const ax = v3Norm(v3Sub(pb, pa));
      const dR = rodrigues(ax, angles[f.dof]);
      R.set(f.face_id, m3Mul(dR, Rp));
      T.set(f.face_id, v3Add(pa, m3Vec(dR, v3Sub(tp, pa))));
    }
    return { R, T };
  }

  private faceColors(f: SimFace): [number[], number[]] {
    const sim = this.sim!;
    if (this.colorMode === 'region' && f.region_id !== null) {
      const c = sim.region_palette[f.region_id % sim.region_palette.length];
      return [
        [c[0], c[1], c[2], 1],
        [c[0] * 0.86, c[1] * 0.87, c[2] * 0.9, 1],
      ];
    }
    if (f.face_id === sim.root_face_id) {
      return [
        [0.86, 0.91, 0.98, 1],
        [0.74, 0.81, 0.9, 1],
      ];
    }
    // Warm architectural cardstock against sleek dark studio lighting
    return [
      [0.95, 0.92, 0.87, 1],
      [0.82, 0.79, 0.75, 1],
    ];
  }

  private drawBatch(data: number[], mode: number, lit: boolean): void {
    if (!data.length) return;
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.DYNAMIC_DRAW);
    const stride = 40;
    gl.enableVertexAttribArray(this.aPos);
    gl.vertexAttribPointer(this.aPos, 3, gl.FLOAT, false, stride, 0);
    gl.enableVertexAttribArray(this.aNorm);
    gl.vertexAttribPointer(this.aNorm, 3, gl.FLOAT, false, stride, 12);
    gl.enableVertexAttribArray(this.aCol);
    gl.vertexAttribPointer(this.aCol, 4, gl.FLOAT, false, stride, 24);
    gl.uniform1f(this.uLit, lit ? 1.0 : 0.0);
    gl.drawArrays(mode, 0, data.length / 10);
  }

  private loop = (now: number): void => {
    if (!this.visible) {
      this.rafId = 0;
      return;
    }
    const dt = Math.min(0.05, (now - this.prevTs) / 1000);
    this.prevTs = now;

    if (this.playing) {
      this.targetT += dt * 0.28;
      if (this.targetT >= 1.0) {
        this.targetT = 1.0;
        this.playing = false;
      }
    }

    // Spring-damped t for buttery smooth scroll wheel & slider transitions
    const damp = 1 - Math.exp(-9.5 * dt);
    this.t += (this.targetT - this.t) * damp;
    if (Math.abs(this.targetT - this.t) < 0.0005) this.t = this.targetT;

    // Zdog-like drag inertia + gentle studio turntable spin
    if (!this.dragging) {
      this.userYawOffset += this.velYaw;
      this.userPitchOffset = clamp(this.userPitchOffset + this.velPitch, -0.95, 1.15);
      const decay = Math.exp(-5.5 * dt);
      this.velYaw *= decay;
      this.velPitch *= decay;
      if (this.autoSpin !== 0) {
        this.autoSpinAngle += this.autoSpin * dt;
      }
    }

    if (this.sim) {
      this.renderScene();
    }

    this.rafId = requestAnimationFrame(this.loop);
  };

  private renderScene(): void {
    const sim = this.sim!;
    const gl = this.gl;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = this.canvas.clientWidth;
    const h = this.canvas.clientHeight;
    if (!w || !h) return;

    const pw = Math.floor(w * dpr);
    const ph = Math.floor(h * dpr);
    if (this.canvas.width !== pw || this.canvas.height !== ph) {
      this.canvas.width = pw;
      this.canvas.height = ph;
    }

    gl.viewport(0, 0, pw, ph);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

    const fr = interpFrame(sim.physics_frames, this.t);
    const u = smoothstep(this.t);

    // Camera choreography: sweep smoothly from overhead flat cutting-mat to sculptural 3/4 view
    const targetSpan = sim.target_span || sim.flat_span * 0.45;
    const upCenter = sim.target_center_upright;
    let pan: Vec3;
    let pitch: number;
    let dist: number;
    let yaw: number;

    if (this.cameraSweep) {
      pan = [
        this.flatCenter[0] * (1 - u) + upCenter[0] * u,
        this.flatCenter[1] * (1 - u) + upCenter[1] * u,
        this.flatCenter[2] * (1 - u) + upCenter[2] * u,
      ];
      const flatDist = Math.max(125, sim.flat_span * 1.12);
      const foldedDist = Math.max(105, targetSpan * 1.85);
      dist = flatDist * (1 - u) + foldedDist * u;
      const flatPitch = 1.14;
      pitch = clamp(flatPitch * (1 - u) + this.basePitch * u + this.userPitchOffset, -1.2, 1.5);
      yaw = this.baseYaw + u * 0.65 + this.autoSpinAngle + this.userYawOffset;
    } else {
      pan = [
        this.flatCenter[0] * (1 - u) + upCenter[0] * u,
        this.flatCenter[1] * (1 - u) + upCenter[1] * u,
        this.flatCenter[2] * (1 - u) + upCenter[2] * u,
      ];
      const flatDist = Math.max(120, sim.flat_span * 1.28);
      const foldedDist = Math.max(100, targetSpan * 1.85);
      dist = flatDist * (1 - u) + foldedDist * u;
      pitch = clamp(this.basePitch + (1 - u) * 0.42 + this.userPitchOffset, -1.2, 1.5);
      yaw = this.baseYaw + this.autoSpinAngle + this.userYawOffset;
    }

    const eye: Vec3 = [
      pan[0] + dist * Math.cos(pitch) * Math.sin(yaw),
      pan[1] - dist * Math.cos(pitch) * Math.cos(yaw),
      pan[2] + dist * Math.sin(pitch),
    ];
    const proj = mat4Persp(Math.PI / 4, w / h, 1.0, Math.max(2400, sim.flat_span * 10));
    // On wide screens, frame the hero 3D sculpture to the right of the story overlay
    if (this.cameraSweep && w > 820) {
      proj[8] = -0.24;
    }
    const view = mat4LookAt(eye, pan, [0, 0, 1]);
    gl.uniformMatrix4fv(this.uMVP, false, mat4Mul(proj, view));

    if (this.showGrid) {
      this.drawBatch(this.gridLines, gl.LINES, false);
    }

    const { R, T } = this.computeFK(fr.a);
    if (sim.upright_axis && sim.upright_trans) {
      const Rw = rodrigues(sim.upright_axis, u * sim.upright_angle);
      const tw = v3Scale(sim.upright_trans, u);
      for (const f of sim.faces) {
        const fid = f.face_id;
        R.set(fid, m3Mul(Rw, R.get(fid)!));
        T.set(fid, v3Add(m3Vec(Rw, T.get(fid)!), tw));
      }
    }

    const surfOff = Math.max(0.18, sim.paper_thickness_mm * 0.5);
    const triData: number[] = [];

    // 1. Paper panels (interior +Z and exterior -Z surfaces)
    for (const f of sim.faces) {
      const Rf = R.get(f.face_id)!;
      const tf = T.get(f.face_id)!;
      const nIn: Vec3 = [Rf[2], Rf[5], Rf[8]];
      const nOut: Vec3 = [-nIn[0], -nIn[1], -nIn[2]];
      const [colExt, colInt] = this.faceColors(f);
      const ptsIn = f.pts.map((p) =>
        v3Add(v3Add(m3Vec(Rf, [p[0], p[1], 0]), tf), v3Scale(nIn, surfOff))
      );
      const ptsOut = f.pts.map((p) =>
        v3Add(v3Add(m3Vec(Rf, [p[0], p[1], 0]), tf), v3Scale(nOut, surfOff))
      );
      for (const [a, b, c] of f.tris) {
        pushTri(triData, ptsIn[a], ptsIn[c], ptsIn[b], nIn, colInt);
        pushTri(triData, ptsOut[a], ptsOut[b], ptsOut[c], nOut, colExt);
      }
    }

    // 2. Pull strings (true front/back clearance + crease-wrapping waypoints) & pull tails
    const strRad = Math.max(0.20, Math.min(0.30, targetSpan * 0.0022));
    const strOff = surfOff + strRad + 0.18;
    let totalPulled = 0;

    for (let si = 0; si < sim.strings.length; si++) {
      const s = sim.strings[si];
      const rgb = hexToRgb(s.color);
      const col = [rgb[0], rgb[1], rgb[2], 1.0];
      const n = s.steps.length;
      const curL = fr.sl[si] ?? s.flat_length_mm;
      totalPulled += Math.max(0, s.flat_length_mm - curL);

      for (let i = 0; i < n; i++) {
        const stA = s.steps[i];
        const stB = s.steps[(i + 1) % n];
        const hA = sim.holes[String(stA.hole_id)];
        const hB = sim.holes[String(stB.hole_id)];
        const Ra = R.get(hA.face_id)!;
        const ta = T.get(hA.face_id)!;
        const Rb = R.get(hB.face_id)!;
        const tb = T.get(hB.face_id)!;
        const nA: Vec3 = [Ra[2], Ra[5], Ra[8]];
        const nB: Vec3 = [Rb[2], Rb[5], Rb[8]];
        const midA = v3Add(m3Vec(Ra, [hA.x, hA.y, 0]), ta);
        const midB = v3Add(m3Vec(Rb, [hB.x, hB.y, 0]), tb);
        // Entering from convex (outer/-Z) exits onto concave (inner/+Z); and vice versa.
        const zSign = stA.entry_side === 'convex' ? 1.0 : -1.0;
        const pA = v3Add(midA, v3Scale(nA, zSign * strOff));
        const pB = v3Add(midB, v3Scale(nB, zSign * strOff));
        if (!(n === 2 && i === 1)) {
          const pts: Vec3[] = [pA];
          if (stA.waypoints && stA.waypoints.length) {
            for (const [wx, wy, fa, fb] of stA.waypoints) {
              const Rw1 = R.get(fa)!;
              const tw1 = T.get(fa)!;
              const Rw2 = R.get(fb)!;
              const nw1: Vec3 = [Rw1[2], Rw1[5], Rw1[8]];
              const nw2: Vec3 = [Rw2[2], Rw2[5], Rw2[8]];
              const nBis = v3Norm(v3Add(nw1, nw2));
              const cosH = Math.max(0.35, v3Dot(nBis, nw1));
              const q3 = v3Add(m3Vec(Rw1, [wx, wy, 0]), tw1);
              pts.push(v3Add(q3, v3Scale(nBis, (zSign * strOff) / cosH)));
            }
          } else {
            const diff = v3Sub(pB, pA);
            const dist = v3Len(diff);
            const nDot = v3Dot(nA, nB);
            if (dist > 1e-3 && nDot > -0.5) {
              const dA = -zSign * v3Dot(v3Scale(diff, 0.5), nA);
              const dB = zSign * v3Dot(v3Scale(diff, 0.5), nB);
              if (dA > 0.05 || dB > 0.05) {
                const nBis = v3Norm(v3Add(nA, nB));
                const denom = Math.max(0.35, v3Dot(nBis, nA));
                const k = Math.min(Math.max(dA, dB) / denom, 0.22 * dist, 12.0);
                const midP = v3Scale(v3Add(pA, pB), 0.5);
                pts.push(v3Add(midP, v3Scale(nBis, zSign * k)));
              }
            }
          }
          pts.push(pB);
          for (let k = 0; k < pts.length - 1; k++) {
            pushTube(triData, pts[k], pts[k + 1], strRad, col);
          }
        }
        pushTube(
          triData,
          v3Add(midA, v3Scale(nA, -strOff)),
          v3Add(midA, v3Scale(nA, strOff)),
          strRad * 0.9,
          col
        );
      }

      if (n >= 4) {
        const h0 = sim.holes[String(s.steps[0].hole_id)];
        const R0 = R.get(h0.face_id)!;
        const t0 = T.get(h0.face_id)!;
        const n0: Vec3 = [R0[2], R0[5], R0[8]];
        const mid0 = v3Add(m3Vec(R0, [h0.x, h0.y, 0]), t0);
        const tailLen = 5.0 + Math.min(20.0, Math.max(0, s.flat_length_mm - curL) * 0.045);
        const pStart = v3Add(mid0, v3Scale(n0, -strOff));
        const pEnd = v3Add(pStart, v3Scale(n0, -tailLen));
        pushTube(triData, pStart, pEnd, strRad, col);
        const pKnot = v3Add(pEnd, v3Scale(n0, -strRad * 2.5));
        pushTube(triData, pEnd, pKnot, strRad * 2.1, [0.96, 0.28, 0.34, 1.0]);
      }
    }

    this.drawBatch(triData, gl.TRIANGLES, true);

    // 3. Creases & cut outlines
    const lineData: number[] = [];
    for (const e of sim.edges) {
      const Rf = R.get(e.face_id)!;
      const tf = T.get(e.face_id)!;
      const nIn: Vec3 = [Rf[2], Rf[5], Rf[8]];
      const base0 = v3Add(m3Vec(Rf, [e.p0[0], e.p0[1], 0]), tf);
      const base1 = v3Add(m3Vec(Rf, [e.p1[0], e.p1[1], 0]), tf);
      let col: number[];
      if (e.edge_type === 'cut') col = [0.14, 0.17, 0.22, 0.95];
      else if (e.fold_direction === 'mountain') col = [0.95, 0.24, 0.58, 1.0];
      else col = [0.32, 0.56, 0.82, 0.85];
      pushLine(
        lineData,
        v3Add(base0, v3Scale(nIn, surfOff + 0.04)),
        v3Add(base1, v3Scale(nIn, surfOff + 0.04)),
        col
      );
      pushLine(
        lineData,
        v3Add(base0, v3Scale(nIn, -(surfOff + 0.04))),
        v3Add(base1, v3Scale(nIn, -(surfOff + 0.04))),
        col
      );
    }
    this.drawBatch(lineData, gl.LINES, false);

    if (this.onFrame) {
      this.onFrame({ t: this.t, pulledMm: totalPulled, maxGapMm: fr.mg });
    }
  }
}
