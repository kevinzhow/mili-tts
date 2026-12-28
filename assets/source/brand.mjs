// The look shared by the README's pictures and the demo page: flat colours, and grains of rice (mili, 米粒).
export const C = {
  field: "#1c6b4a", deep: "#124b34", grain: "#fffdf4", ink: "#17231d", sprout: "#a8d672", husk: "#e8b34b", cheek: "#f3b49a",
};

/** A grain of rice standing upright, centred on (x, y): long sides, tapered ends. */
export function grain(x, y, w, h, { fill = C.grain, turn = 0 } = {}) {
  const a = w / 2, b = h / 2, k = Math.min(b, a * 3.4);
  const d = `M0 ${-b} C${a * 0.6} ${-b} ${a} ${k * 0.42 - b} ${a} ${k - b} L${a} ${b - k} C${a} ${b - k * 0.42} ${a * 0.6} ${b} 0 ${b} ` +
    `C${-a * 0.6} ${b} ${-a} ${b - k * 0.42} ${-a} ${b - k} L${-a} ${k - b} C${-a} ${k * 0.42 - b} ${-a * 0.6} ${-b} 0 ${-b} Z`;
  return `<path d="${d}" fill="${fill}" transform="translate(${x} ${y}) rotate(${turn})"/>`;
}

/** Mili: a plump grain with a sprout, speaking. `s` is its height. */
export function mili(x, y, s, { turn = 8 } = {}) {
  const w = s * 0.62;
  return `<g transform="translate(${x} ${y}) rotate(${turn})">
    <path d="M${w * 0.02} ${-s * 0.47} C${w * 0.02} ${-s * 0.55} ${w * 0.02} ${-s * 0.59} ${w * 0.05} ${-s * 0.64}" stroke="${C.sprout}" stroke-width="${s * 0.035}" fill="none" stroke-linecap="round"/>
    <path d="M${w * 0.04} ${-s * 0.62} C${w * 0.1} ${-s * 0.8} ${w * 0.32} ${-s * 0.84} ${w * 0.5} ${-s * 0.78} C${w * 0.42} ${-s * 0.64} ${w * 0.22} ${-s * 0.57} ${w * 0.04} ${-s * 0.62} Z" fill="${C.sprout}"/>
    <path d="M${w * 0.03} ${-s * 0.62} C${-w * 0.04} ${-s * 0.75} ${-w * 0.18} ${-s * 0.79} ${-w * 0.32} ${-s * 0.75} C${-w * 0.27} ${-s * 0.64} ${-w * 0.12} ${-s * 0.59} ${w * 0.03} ${-s * 0.62} Z" fill="${C.sprout}"/>
    <mask id="germ"><rect x="${-s}" y="${-s}" width="${2 * s}" height="${2 * s}" fill="#fff"/><ellipse cx="${-w * 0.45}" cy="${-s * 0.37}" rx="${s * 0.095}" ry="${s * 0.075}" transform="rotate(-48 ${-w * 0.45} ${-s * 0.37})" fill="#000"/></mask>
    <g mask="url(#germ)">${grain(0, 0, w, s)}</g>
    <ellipse cx="${-w * 0.17}" cy="${s * 0.0}" rx="${s * 0.034}" ry="${s * 0.05}" fill="${C.ink}"/>
    <ellipse cx="${w * 0.23}" cy="${s * 0.0}" rx="${s * 0.034}" ry="${s * 0.05}" fill="${C.ink}"/>
    <ellipse cx="${-w * 0.29}" cy="${s * 0.105}" rx="${s * 0.045}" ry="${s * 0.028}" fill="${C.cheek}"/>
    <ellipse cx="${w * 0.35}" cy="${s * 0.105}" rx="${s * 0.045}" ry="${s * 0.028}" fill="${C.cheek}"/>
    <ellipse cx="${w * 0.03}" cy="${s * 0.115}" rx="${s * 0.034}" ry="${s * 0.042}" fill="${C.ink}"/>
  </g>`;
}

/** Loudness of `audio` in `n` equal steps, the loudest 1. */
export function loudness(audio, n) {
  const step = audio.length / n;
  const out = Array.from({ length: n }, (_, i) => {
    const part = audio.slice(Math.floor(i * step), Math.floor((i + 1) * step));
    return Math.sqrt(part.reduce((sum, v) => sum + v * v, 0) / Math.max(1, part.length));
  });
  const top = Math.max(...out);
  return out.map((v) => v / top);
}
