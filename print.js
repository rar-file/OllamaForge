// Prints a picture in four inks: yellow, magenta, cyan, then black.
// Everything is drawn by one small shader, and only while something is moving,
// so the graphics card stays free for making the picture.

const VERTEX = `attribute vec2 a; void main(){ gl_Position = vec4(a, 0., 1.); }`;

const FRAGMENT = `
precision highp float;
uniform sampler2D older, newer;
uniform vec2 size;      // canvas, in real pixels
uniform float margin;   // paper around the picture, in real pixels
uniform float cell;     // distance between two dots
uniform float fade;     // older picture -> newer picture
uniform float slip;     // how far the plates are out of line
uniform float finish;   // dots -> the real picture
uniform vec4 inked;     // how far each plate has printed: yellow, magenta, cyan, black
const vec3 PAPER = vec3(.969, .957, .925), SHEET = vec3(1., .995, .98);

vec3 picture(vec2 p){
  vec2 uv = clamp(p, 0., 1.);
  return mix(texture2D(older, uv).rgb, texture2D(newer, uv).rgb, fade);
}
vec4 separate(vec3 c){                       // colour -> cyan, magenta, yellow, black
  c = min(vec3(1.), pow(c, vec3(.66)) * 1.03);
  float k = 1. - max(c.r, max(c.g, c.b));
  vec3 q = clamp((1. - c - k * .45) / (1. - k * .45), 0., 1.) * vec3(1.12, .94, 1.1);
  return vec4(q, .9 * pow(max(0., (k - .3) / .7), 1.3));
}
float plate(vec2 at, vec2 shift, float angle, float done, int ink){
  vec2 inner = size - 2. * margin, p = (at - margin - shift * slip) / inner;
  if (p.x < 0. || p.x > 1. || p.y < 0. || p.y > 1. || done <= 0.) return 0.;
  vec4 s = separate(picture(p));
  float amount = ink == 0 ? s.x : ink == 1 ? s.y : ink == 2 ? s.z : s.w;
  float edge = 1.12 - done * 1.24;           // the roller moves from right to left
  amount *= smoothstep(edge, edge + .12, p.x);
  float c = cos(angle), n = sin(angle);
  vec2 g = mat2(c, n, -n, c) * (at - size * .5) / cell * 6.2831853;
  float dot_ = .5 + .25 * (cos(g.x) + cos(g.y)), soft = 1.5 / cell;
  float t = mix(1. + soft, -soft, amount);
  return smoothstep(t - soft, t + soft, dot_);
}
void main(){
  vec2 at = vec2(gl_FragCoord.x, size.y - gl_FragCoord.y);
  vec2 p = (at - margin) / (size - 2. * margin);
  float inside = step(0., p.x) * step(p.x, 1.) * step(0., p.y) * step(p.y, 1.);
  vec3 c = mix(PAPER, SHEET, inside);
  c *= mix(vec3(1.), vec3(1., .867, 0.),    plate(at, vec2(-1.6, 1.4), 0., inked.x, 2));
  c *= mix(vec3(1.), vec3(.894, 0., .47),   plate(at, vec2(1.8, 1.), 1.309, inked.y, 1));
  c *= mix(vec3(1.), vec3(0., .62, .859),   plate(at, vec2(-1., -1.8), .2618, inked.z, 0));
  c *= mix(vec3(1.), vec3(.094, .086, .11), plate(at, vec2(.4, 0.), .7854, inked.w, 3));
  c = mix(c, mix(PAPER, picture(p), inside), finish);
  gl_FragColor = vec4(c, 1.);
}`;

const calm = matchMedia('(prefers-reduced-motion: reduce)');
const ease = x => x < 0 ? 0 : x > 1 ? 1 : x * x * (3 - 2 * x);

export class Press {
  constructor(canvas, margin = 8) {
    this.canvas = canvas;
    this.marginCss = margin;
    this.now = { ink: 0, fade: 1, finish: 0, cell: 1, slip: 1 };
    this.want = { ink: 0 };
    this.start();
    canvas.addEventListener('webglcontextlost', e => { e.preventDefault(); this.gl = null; });
    canvas.addEventListener('webglcontextrestored', () => { this.start(); if (this.last) this.load(this.last); this.draw(); });
  }

  start() {
    const gl = this.gl = this.canvas.getContext('webgl', { alpha: false, antialias: false, preserveDrawingBuffer: true });
    if (!gl) { this.plain = this.canvas.getContext('2d'); return; }
    const program = gl.createProgram();
    for (const [type, source] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]]) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) console.error(gl.getShaderInfoLog(shader));
      gl.attachShader(program, shader);
    }
    gl.linkProgram(program);
    gl.useProgram(program);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.bindAttribLocation(program, 0, 'a');
    gl.vertexAttribPointer(gl.getAttribLocation(program, 'a'), 2, gl.FLOAT, false, 0, 0);
    this.at = Object.fromEntries(['older', 'newer', 'size', 'margin', 'cell', 'fade', 'slip', 'finish', 'inked']
      .map(n => [n, gl.getUniformLocation(program, n)]));
    this.textures = [0, 1].map(() => {
      const t = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, 1, 1, 0, gl.RGB, gl.UNSIGNED_BYTE, new Uint8Array([255, 255, 255]));
      for (const [k, v] of [[gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE],
        [gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
      return t;
    });
  }

  // Size in CSS pixels of the picture itself, without the paper margin
  resize(width, height) {
    const dpr = Math.min(devicePixelRatio || 1, 2), m = this.marginCss;
    this.dpr = dpr;
    const w = Math.round((width + 2 * m) * dpr), h = Math.round((height + 2 * m) * dpr);
    if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
    this.width = width;
    this.draw();
  }

  load(image) {
    this.last = image;
    const gl = this.gl;
    if (!gl) { this.now.fade = 1; return; }
    this.textures.reverse();
    gl.bindTexture(gl.TEXTURE_2D, this.textures[1]);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, image);
    this.now.fade = 0;
  }

  // A clean sheet
  blank() {
    this.finishing = 0;
    Object.assign(this.now, { ink: 0, fade: 1, finish: 0, cell: 1, slip: 1 });
    this.want.ink = 0;
    this.fresh = true;
    this.draw();
  }

  // A picture on its way: progress from 0 to 1, and a new preview when there is one
  progress(amount, preview) {
    if (preview) { this.load(preview); if (this.fresh) this.now.fade = 1; this.fresh = false; }
    this.want.ink = amount * .97;
    this.run();
  }

  // The finished picture: the last ink goes on, the dots get finer, and there it is.
  // Resolves when it's done.
  finish(image, { quick = false } = {}) {
    this.load(image);
    if (this.fresh) this.now.fade = 1;
    this.fresh = false;
    if (calm.matches || quick || !this.gl) {
      Object.assign(this.now, { ink: 1, fade: 1, finish: 1, cell: .4, slip: 0 });
      this.want.ink = 1;
      this.finishing = 0;
      this.draw();
      return Promise.resolve();
    }
    this.want.ink = 1;
    this.finishing = 1e-6;
    return new Promise(done => { this.done?.(); this.done = done; this.run(); });
  }

  run() {
    if (this.frame) return;
    let before = performance.now();
    const step = time => {
      const dt = Math.min(.05, (time - before) / 1000), n = this.now;
      before = time;
      const gap = this.want.ink - n.ink;
      n.ink += Math.sign(gap) * Math.min(Math.abs(gap), dt * (this.finishing ? .8 : Math.max(.03, Math.abs(gap) * 3)));
      n.fade = Math.min(1, n.fade + dt * 1.6);
      if (calm.matches) { n.ink = this.want.ink; n.fade = 1; }
      if (this.finishing && n.ink >= .999) {
        this.finishing = Math.min(1, this.finishing + dt / 1.5);
        const f = this.finishing;
        n.slip = 1 - ease(f / .45);
        n.cell = 1 - .62 * ease((f - .15) / .7);
        n.finish = ease((f - .5) / .5);
      }
      this.draw();
      const busy = Math.abs(this.want.ink - n.ink) > .0005 || n.fade < 1 || (this.finishing && this.finishing < 1);
      if (this.finishing >= 1) { this.finishing = 0; this.done?.(); this.done = null; }
      this.frame = busy ? requestAnimationFrame(step) : 0;
    };
    this.frame = requestAnimationFrame(step);
  }

  // How far each ink is, for the four squares under the picture
  get plates() {
    return [0, 1, 2, 3].map(i => Math.max(0, Math.min(1, (this.now.ink - i * .16) / .52)));
  }

  draw() {
    this.onink?.(this.plates);
    const gl = this.gl;
    if (!this.width) return;
    if (!gl) return this.drawPlain();
    const n = this.now, c = this.canvas, u = this.at;
    gl.viewport(0, 0, c.width, c.height);
    this.textures.forEach((t, i) => { gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, t); });
    gl.uniform1i(u.older, 0);
    gl.uniform1i(u.newer, 1);
    gl.uniform2f(u.size, c.width, c.height);
    gl.uniform1f(u.margin, this.marginCss * this.dpr);
    gl.uniform1f(u.cell, Math.max(4.6, Math.min(8, this.width / 105)) * this.dpr * n.cell);
    gl.uniform1f(u.fade, n.fade);
    gl.uniform1f(u.slip, n.slip * this.dpr);
    gl.uniform1f(u.finish, n.finish);
    gl.uniform4f(u.inked, ...this.plates);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  // For browsers without WebGL: the picture rolls out from the right, without dots
  drawPlain() {
    const g = this.plain, { width: w, height: h } = this.canvas, m = this.marginCss * this.dpr;
    if (!g) return;
    g.fillStyle = '#f7f4ec';
    g.fillRect(0, 0, w, h);
    g.fillStyle = '#fffefa';
    g.fillRect(m, m, w - 2 * m, h - 2 * m);
    if (this.fresh || !this.last || !this.now.ink) return;
    g.save();
    g.beginPath();
    g.rect(m + (w - 2 * m) * (1 - this.now.ink), m, w, h - 2 * m);
    g.clip();
    g.drawImage(this.last, m, m, w - 2 * m, h - 2 * m);
    g.restore();
  }
}
