const test = require("node:test");
const assert = require("node:assert");
const D = require("../detect.js");

function fakeOutput(cands, n = 8400) {          // cands: [cx, cy, w, h, score] in 640 letterbox space
  const data = new Float32Array(5 * n);
  cands.forEach((c, i) => c.forEach((v, ch) => { data[ch * n + i] = v; }));
  return { data, dims: [1, 5, n] };
}

test("letterbox: landscape photo is centred with vertical padding", () => {
  const p = D.letterboxParams(1280, 720);
  assert.strictEqual(p.nw, 640); assert.strictEqual(p.nh, 360); assert.strictEqual(p.left, 0); assert.strictEqual(p.top, 140);
});

test("letterbox: portrait photo gets horizontal padding", () => {
  const p = D.letterboxParams(720, 1280);
  assert.strictEqual(p.nh, 640); assert.strictEqual(p.nw, 360); assert.strictEqual(p.top, 0); assert.strictEqual(p.left, 140);
});

test("decode maps a box back to original image pixels", () => {
  const w = 1280, h = 720, p = D.letterboxParams(w, h);
  // a 100x100 box at original (400,200)-(500,300) -> letterbox coords
  const lx = 400 * p.r + p.left, ly = 200 * p.r + p.top, lw = 100 * p.r;
  const { data, dims } = fakeOutput([[lx + lw / 2, ly + lw / 2, lw, lw, 0.9]]);
  const out = D.decode(data, dims, { conf: 0.25, params: p, width: w, height: h });
  assert.strictEqual(out.length, 1);
  assert.ok(Math.abs(out[0].x1 - 400) < 1 && Math.abs(out[0].y1 - 200) < 1 && Math.abs(out[0].x2 - 500) < 1 && Math.abs(out[0].y2 - 300) < 1);
  assert.strictEqual(out[0].confidence.toFixed(2), "0.90");
});

test("NMS keeps the best of overlapping boxes and keeps separate ones", () => {
  const p = D.letterboxParams(640, 640);
  const { data, dims } = fakeOutput([[200, 200, 100, 100, 0.9], [205, 202, 100, 100, 0.6], [500, 500, 80, 80, 0.7]]);
  const out = D.decode(data, dims, { conf: 0.25, iou: 0.5, params: p, width: 640, height: 640 });
  assert.deepStrictEqual(out.map(b => b.confidence.toFixed(1)), ["0.9", "0.7"]);
});

test("confidence threshold filters weak boxes", () => {
  const p = D.letterboxParams(640, 640);
  const { data, dims } = fakeOutput([[200, 200, 100, 100, 0.2]]);
  assert.strictEqual(D.decode(data, dims, { conf: 0.25, params: p, width: 640, height: 640 }).length, 0);
});

test("boxes are clipped to the image", () => {
  const p = D.letterboxParams(640, 640);
  const { data, dims } = fakeOutput([[10, 10, 100, 100, 0.9]]);
  const [b] = D.decode(data, dims, { conf: 0.25, params: p, width: 640, height: 640 });
  assert.strictEqual(b.x1, 0); assert.strictEqual(b.y1, 0);
});

test("no detections gives an empty list", () => {
  const p = D.letterboxParams(640, 640), { data, dims } = fakeOutput([]);
  assert.deepStrictEqual(D.decode(data, dims, { conf: 0.25, params: p, width: 640, height: 640 }), []);
});

test("toCHW orders channels and scales to 0..1", () => {
  const rgba = new Uint8ClampedArray([255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 51, 102, 153, 255]);
  const t = D.toCHW(rgba, 2);
  assert.deepStrictEqual(Array.from(t.slice(0, 4)).map(v => +v.toFixed(2)), [1, 0, 0, 0.2]);      // R plane
  assert.deepStrictEqual(Array.from(t.slice(4, 8)).map(v => +v.toFixed(2)), [0, 1, 0, 0.4]);      // G plane
  assert.deepStrictEqual(Array.from(t.slice(8, 12)).map(v => +v.toFixed(2)), [0, 0, 1, 0.6]);     // B plane
});
