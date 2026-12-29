// The benchmark charts: horizontal bars, every value printed, numbers from results.json.
import { C } from "./brand.mjs";

const INK = C.ink, SOFT = "#5d6b64", LINE = "#dfe5e1";
const SERIES = ["#1f8055", "#b97f12", "#4a6fc4"];

/** A bar from the baseline, its far end rounded. */
const bar = (x, y, w, h, fill) => {
  const r = Math.min(8, w);
  return `<path d="M${x} ${y} h${w - r} q${r} 0 ${r} ${r} v${h - 2 * r} q0 ${r} ${-r} ${r} h${r - w} Z" fill="${fill}"/>`;
};

/** `groups` are {label, note, values: [one a series]}; `show` prints a value; `top` is the value that fills the width. */
export function bars({ title, subtitle, series, groups, show, top, foot }) {
  const width = 1440, height = 960, x0 = 470, full = 790, thick = 46, gap = 6;
  const first = series ? 330 : 280, room = (height - 130 - first) / groups.length;
  const out = [`<rect width="${width}" height="${height}" fill="#fff"/>`,
    `<text x="80" y="118" font-size="56" font-weight="800" fill="${INK}">${title}</text>`,
    `<text x="80" y="176" font-size="32" font-weight="500" fill="${SOFT}">${subtitle}</text>`];
  if (series) {
    let x = 80;
    for (const [i, name] of series.entries()) {
      out.push(`<rect x="${x}" y="226" width="28" height="28" rx="6" fill="${SERIES[i]}"/><text x="${x + 42}" y="250" font-size="30" font-weight="600" fill="${INK}">${name}</text>`);
      x += 42 + name.length * 17 + 60;
    }
  }
  out.push(`<rect x="${x0 - 2}" y="${first - 10}" width="2" height="${groups.length * room - 10}" fill="${LINE}"/>`);
  for (const [g, { label, note, values }] of groups.entries()) {
    const middle = first + room * g + (room - 30) / 2;
    const tall = values.length * thick + (values.length - 1) * gap;
    out.push(`<text x="${x0 - 32}" y="${middle - (note ? 8 : -11)}" font-size="34" font-weight="700" fill="${INK}" text-anchor="end">${label}</text>`);
    if (note) out.push(`<text x="${x0 - 32}" y="${middle + 34}" font-size="27" font-weight="500" fill="${SOFT}" text-anchor="end">${note}</text>`);
    for (const [i, value] of values.entries()) {
      const y = middle - tall / 2 + i * (thick + gap), w = Math.max(3, (value / top) * full);
      out.push(bar(x0, y, w, thick, SERIES[i]));
      out.push(`<text x="${x0 + w + 18}" y="${y + thick / 2 + 13}" font-size="38" font-weight="800" fill="${INK}">${show(value)}</text>`);
    }
  }
  out.push(`<text x="80" y="${height - 56}" font-size="26" font-weight="500" fill="${SOFT}">${foot}</text>`);
  return { width, height, svg: out.join("\n") };
}
