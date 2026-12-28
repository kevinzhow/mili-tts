// The banner and the icon.
import { C, grain, loudness, mili } from "./brand.mjs";

/** Mili says the example sentence; every grain's height is the loudness of the real audio there. */
export function banner({ audio }) {
  const width = 1536, height = 512, n = 25, x0 = 880, x1 = 1444;
  const pitch = (x1 - x0) / (n - 1);
  const row = loudness(audio.slice(2400, 34500), n)
    .map((v, i) => grain(x0 + i * pitch, 296, 18, 24 + 196 * v, { fill: i % 8 === 4 ? C.husk : C.grain })).join("");
  return { width, height, svg: `<rect width="${width}" height="${height}" fill="${C.field}"/>
    <text x="84" y="298" font-size="138" font-weight="900" fill="${C.grain}" letter-spacing="-1">mili-tts</text>
    <text x="92" y="366" font-size="34" font-weight="600" fill="${C.grain}">一粒米大小的中文语音合成</text>
    ${mili(736, 304, 250)}${row}` };
}

export function icon() {
  const s = 1024;
  return { width: s, height: s, clear: true, svg: `<rect width="${s}" height="${s}" rx="228" fill="${C.field}"/>
    ${mili(408, 590, 590)}
    ${[[676, 200], [776, 350], [876, 230]].map(([x, h]) => grain(x, 590, 62, h)).join("")}` };
}
