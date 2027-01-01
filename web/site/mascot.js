// Official mili-tts rice-grain mascot (reconstructed from assets/icon.png & banner.png)
// with pure-JS 6-viseme acoustic lip-sync, natural blinking, sprout sway, and 2-voice duet/canon support.

const SVG_NS = "http://www.w3.org/2000/svg";

export const VISEMES = ["rest", "closed", "oh", "ah", "ee", "fricative"];

// ---------------------------------------------------------------------------
// 1. Pure Acoustic 6-Viseme Analyzer (zero DOM dependencies, unit-testable)
// ---------------------------------------------------------------------------

/**
 * Analyzes mono Float32 PCM into a 50 fps viseme & animation feature track.
 * Returns { fps, hopSamples, durationSec, frames } where each frame is:
 *   { open, width, shape, energy, happy }
 */
export function analyzeVisemes(samples, sampleRate = 24000, fps = 50) {
  const sr = sampleRate > 0 ? sampleRate : 24000;
  const rate = fps > 0 ? fps : 50;
  const hopSamples = Math.max(1, Math.round(sr / rate));

  if (!samples || samples.length === 0) {
    return { fps: rate, hopSamples, durationSec: 0, frames: [] };
  }

  const n = samples.length;
  const numFrames = Math.max(1, Math.ceil(n / hopSamples));
  const durationSec = n / sr;

  // Two cascaded 1-pole lowpass filters (2-pole response) at 700 Hz and 2200 Hz
  // Split signal into low (<700 Hz), mid (700-2200 Hz), high (>2200 Hz).
  const aLow = 1 - Math.exp((-2 * Math.PI * 700) / sr);
  const aMid = 1 - Math.exp((-2 * Math.PI * 2200) / sr);

  let lp1a = 0, lp1b = 0;
  let lp2a = 0, lp2b = 0;
  let prevX = 0;

  const rawRms = new Float32Array(numFrames);
  const rawZcr = new Float32Array(numFrames);
  const rawLow = new Float32Array(numFrames);
  const rawMid = new Float32Array(numFrames);
  const rawHigh = new Float32Array(numFrames);

  for (let f = 0; f < numFrames; f++) {
    const start = f * hopSamples;
    const end = Math.min(n, start + hopSamples);
    const count = Math.max(1, end - start);

    let sumSq = 0;
    let lowSq = 0;
    let midSq = 0;
    let highSq = 0;
    let zc = 0;

    for (let i = start; i < end; i++) {
      const x = Number.isFinite(samples[i]) ? samples[i] : 0;
      sumSq += x * x;

      if ((x >= 0 && prevX < 0) || (x < 0 && prevX >= 0)) zc++;
      prevX = x;

      lp1a += aLow * (x - lp1a);
      lp1b += aLow * (lp1a - lp1b);

      lp2a += aMid * (x - lp2a);
      lp2b += aMid * (lp2a - lp2b);

      const low = lp1b;
      const mid = lp2b - lp1b;
      const high = x - lp2b;

      lowSq += low * low;
      midSq += mid * mid;
      highSq += high * high;
    }

    rawRms[f] = Math.sqrt(sumSq / count);
    rawZcr[f] = zc / count;
    const bandSum = lowSq + midSq + highSq + 1e-12;
    rawLow[f] = lowSq / bandSum;
    rawMid[f] = midSq / bandSum;
    rawHigh[f] = highSq / bandSum;
  }

  // Normalize RMS against 90th percentile of active frames (with absolute floor for true silence)
  const active = [];
  for (let f = 0; f < numFrames; f++) {
    if (rawRms[f] > 0.003) active.push(rawRms[f]);
  }
  active.sort((a, b) => a - b);
  const p90 = active.length > 0 ? active[Math.min(active.length - 1, Math.floor(active.length * 0.9))] : 0;
  const refRms = Math.max(p90, 0.015);

  // Classify each frame and apply gentle attack/release smoothing
  const frames = new Array(numFrames);
  let smoothOpen = 0;
  let smoothWidth = 0.25;
  let smoothEnergy = 0;
  let loudHoldMs = 0;
  const frameMs = 1000 / rate;

  for (let f = 0; f < numFrames; f++) {
    const energy = Math.min(1, rawRms[f] / refRms);
    const zcr = rawZcr[f];
    const lowR = rawLow[f];
    const midR = rawMid[f];
    const highR = rawHigh[f];

    let shape = "rest";
    let targetOpen = 0;
    let targetWidth = 0.25;

    if (rawRms[f] < 0.0035 || energy < 0.04) {
      shape = "rest";
      targetOpen = 0;
      targetWidth = 0.28;
    } else if (energy < 0.14) {
      // Brief low-energy dip / bilabial closure between loud vowels
      shape = "closed";
      targetOpen = 0.08;
      targetWidth = 0.34;
    } else if (zcr > 0.30 || (zcr > 0.22 && lowR < 0.28)) {
      // Unvoiced sibilant / fricative (s, sh, f, x, ch)
      shape = "fricative";
      targetOpen = 0.20 + 0.16 * energy;
      targetWidth = 0.72;
    } else if (highR >= 0.24 && highR >= midR * 0.85) {
      // Front bright vowel (i, e, ei, ü)
      shape = "ee";
      targetOpen = 0.30 + 0.28 * energy;
      targetWidth = 0.88;
    } else if (midR >= 0.34 && midR >= highR * 0.9) {
      // Open vowel (a, aa, ai, ao)
      shape = "ah";
      targetOpen = 0.56 + 0.44 * energy;
      targetWidth = 0.76;
    } else if (lowR >= 0.46) {
      // Rounded vowel (o, u, ou, oo) — the iconic icon.png O-mouth
      shape = "oh";
      targetOpen = 0.48 + 0.42 * energy;
      targetWidth = 0.42;
    } else {
      // Balanced mid-open vowel fallback
      shape = "ah";
      targetOpen = 0.45 + 0.42 * energy;
      targetWidth = 0.68;
    }

    // Attack/release exponential smoothing (alpha 0.45 attack, 0.35 release)
    const aOpen = targetOpen >= smoothOpen ? 0.45 : 0.35;
    const aWidth = targetWidth >= smoothWidth ? 0.45 : 0.35;
    const aEnergy = energy >= smoothEnergy ? 0.45 : 0.35;

    smoothOpen += aOpen * (targetOpen - smoothOpen);
    smoothWidth += aWidth * (targetWidth - smoothWidth);
    smoothEnergy += aEnergy * (energy - smoothEnergy);

    if (energy > 0.65 && shape !== "fricative") {
      loudHoldMs = Math.min(800, loudHoldMs + frameMs);
    } else {
      loudHoldMs = Math.max(0, loudHoldMs - frameMs * 1.8);
    }
    const happy = loudHoldMs > 250 ? Math.min(1, (loudHoldMs - 250) / 220) : 0;

    frames[f] = {
      open: Math.max(0, Math.min(1, Number(smoothOpen.toFixed(4)))),
      width: Math.max(0, Math.min(1, Number(smoothWidth.toFixed(4)))),
      shape,
      energy: Math.max(0, Math.min(1, Number(smoothEnergy.toFixed(4)))),
      happy: Math.max(0, Math.min(1, Number(happy.toFixed(4)))),
    };
  }

  return { fps: rate, hopSamples, durationSec, frames };
}

/** Samples a precomputed viseme track at time `seconds`. */
export function sampleVisemeTrack(track, seconds) {
  if (!track || !track.frames || track.frames.length === 0 || seconds < 0 || seconds > track.durationSec + 0.04) {
    return { open: 0, width: 0.28, shape: "rest", energy: 0, happy: 0 };
  }
  const idx = Math.min(track.frames.length - 1, Math.max(0, Math.floor(seconds * track.fps)));
  return track.frames[idx];
}

// ---------------------------------------------------------------------------
// 2. Faithful Official Rice-Grain SVG Construction & 60fps Controller
// ---------------------------------------------------------------------------

function el(tag, attrs = {}) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  return node;
}

/**
 * Generates SVG path data for the 6 expressive visemes centered at (0, 0).
 * Coordinates live in the mascot's local face space (origin at mouth center).
 */
export function buildMouthPaths(shape, open, width) {
  const o = Math.max(0, Math.min(1, open));
  const w = Math.max(0, Math.min(1, width));

  if (shape === "rest") {
    return {
      mode: "stroke",
      d: "M -4.2 -0.6 Q 0 2.8 4.2 -0.6",
      tongue: "",
      teeth: "",
    };
  }
  if (shape === "closed") {
    return {
      mode: "stroke",
      d: "M -4.8 0.4 Q 0 1.4 4.8 0.4",
      tongue: "",
      teeth: "",
    };
  }
  if (shape === "fricative") {
    const rx = 5.4 + w * 2.2;
    const ry = 1.4 + o * 1.4;
    const d = `M ${(-rx).toFixed(2)} 0 C ${(-rx).toFixed(2)} ${(-ry * 1.2).toFixed(2)}, ${rx.toFixed(2)} ${(-ry * 1.2).toFixed(2)}, ${rx.toFixed(2)} 0 C ${rx.toFixed(2)} ${(ry * 1.2).toFixed(2)}, ${(-rx).toFixed(2)} ${(ry * 1.2).toFixed(2)}, ${(-rx).toFixed(2)} 0 Z`;
    const teeth = `M ${(-rx * 0.72).toFixed(2)} ${(-ry * 0.2).toFixed(2)} L ${(rx * 0.72).toFixed(2)} ${(-ry * 0.2).toFixed(2)}`;
    return { mode: "fill", d, tongue: "", teeth };
  }
  if (shape === "oh") {
    // Iconic icon.png cute rounded vertical O mouth
    const rx = 3.5 + o * 1.7;
    const ry = 4.6 + o * 2.6;
    const d = `M 0 ${(-ry).toFixed(2)} C ${(rx * 1.32).toFixed(2)} ${(-ry).toFixed(2)}, ${(rx * 1.32).toFixed(2)} ${ry.toFixed(2)}, 0 ${ry.toFixed(2)} C ${(-rx * 1.32).toFixed(2)} ${ry.toFixed(2)}, ${(-rx * 1.32).toFixed(2)} ${(-ry).toFixed(2)}, 0 ${(-ry).toFixed(2)} Z`;
    return { mode: "fill", d, tongue: "", teeth: "" };
  }
  if (shape === "ee") {
    const rx = 6.2 + w * 2.4;
    const ry = 2.4 + o * 2.0;
    const d = `M ${(-rx).toFixed(2)} ${(-ry * 0.15).toFixed(2)} Q 0 ${(-ry * 1.35).toFixed(2)} ${rx.toFixed(2)} ${(-ry * 0.15).toFixed(2)} Q 0 ${(ry * 1.55).toFixed(2)} ${(-rx).toFixed(2)} ${(-ry * 0.15).toFixed(2)} Z`;
    const tongue = `M ${(-rx * 0.55).toFixed(2)} ${(ry * 0.55).toFixed(2)} Q 0 ${(ry * 0.05).toFixed(2)} ${(rx * 0.55).toFixed(2)} ${(ry * 0.55).toFixed(2)} Q 0 ${(ry * 1.4).toFixed(2)} ${(-rx * 0.55).toFixed(2)} ${(ry * 0.55).toFixed(2)} Z`;
    return { mode: "fill", d, tongue, teeth: "" };
  }
  // "ah": happy open singing D-mouth / oval with warm coral inner tongue
  const rx = 5.4 + w * 2.4;
  const topY = -(2.4 + o * 2.6);
  const botY = 3.8 + o * 5.2;
  const d = `M ${(-rx).toFixed(2)} ${(topY * 0.55).toFixed(2)} Q 0 ${(topY * 1.35).toFixed(2)} ${rx.toFixed(2)} ${(topY * 0.55).toFixed(2)} C ${(rx * 1.05).toFixed(2)} ${(botY * 0.78).toFixed(2)}, ${(rx * 0.55).toFixed(2)} ${botY.toFixed(2)}, 0 ${botY.toFixed(2)} C ${(-rx * 0.55).toFixed(2)} ${botY.toFixed(2)}, ${(-rx * 1.05).toFixed(2)} ${(botY * 0.78).toFixed(2)}, ${(-rx).toFixed(2)} ${(topY * 0.55).toFixed(2)} Z`;
  const tongue = `M ${(-rx * 0.68).toFixed(2)} ${(botY * 0.45).toFixed(2)} Q 0 ${(botY * 0.08).toFixed(2)} ${(rx * 0.68).toFixed(2)} ${(botY * 0.45).toFixed(2)} Q 0 ${(botY * 1.18).toFixed(2)} ${(-rx * 0.68).toFixed(2)} ${(botY * 0.45).toFixed(2)} Z`;
  return { mode: "fill", d, tongue, teeth: "" };
}

let mascotUid = 0;

/**
 * Creates a single animated official mili-tts rice-grain mascot component.
 * @param {object} opts
 * @param {"linxi"|"suqing"|"classic"} [opts.variant="classic"]
 * @param {string} [opts.label=""]
 * @param {number} [opts.baseTilt=8] Base tilt in degrees (+8 clockwise like icon.png)
 */
export function createMascot({ variant = "classic", label = "", baseTilt = 8 } = {}) {
  const id = ++mascotUid;
  const isSuqing = variant === "suqing";
  const sproutColor = isSuqing ? "#B8DC74" : "#A2D46E";
  const bodyColor = isSuqing ? "#FFFBF0" : "#FFFDF5";

  const root = document.createElement("div");
  root.className = `mili-mascot variant-${variant}`;
  root.dataset.variant = variant;
  root.dataset.viseme = "rest";
  root.dataset.open = "0.00";
  root.dataset.happy = "0";

  const svg = el("svg", {
    viewBox: "0 0 120 156",
    class: "mili-mascot-svg",
    role: "img",
    "aria-label": label || "mili-tts mascot",
  });

  // Clip path for inner tongue inside mouth
  const defs = el("defs");
  const mouthClip = el("clipPath", { id: `mili-mouth-clip-${id}` });
  const mouthClipPath = el("path", { d: "M 0 0" });
  mouthClip.append(mouthClipPath);
  defs.append(mouthClip);
  svg.append(defs);

  // Outer motion group (breathing + bounce + tilt around body center)
  const rig = el("g", { transform: `translate(60 96) rotate(${baseTilt})` });

  // Sprout group anchored at the crown (0, -48) in local un-tilted coordinates
  const sprout = el("g", { transform: "translate(0 -48)" });
  // Curved stem emerging from crown
  const stem = el("path", {
    d: "M 0 4 Q 2 -11 5 -22",
    fill: "none",
    stroke: sproutColor,
    "stroke-width": "4.6",
    "stroke-linecap": "round",
  });
  // Left leaf (smaller, tilted up-left, matching icon.png silhouette)
  const leftLeaf = el("path", {
    d: "M 4 -20 C -9 -19 -20 -28 -22 -41 C -9 -43 2 -34 4 -20 Z",
    fill: sproutColor,
  });
  // Right leaf (slightly fuller, curving up-right, matching icon.png silhouette)
  const rightLeaf = el("path", {
    d: "M 5 -21 C 10 -35 23 -43 37 -37 C 31 -21 17 -14 5 -21 Z",
    fill: sproutColor,
  });
  // Small rounded bud joint
  const bud = el("circle", { cx: "5", cy: "-21", r: "2.8", fill: sproutColor });
  sprout.append(stem, leftLeaf, rightLeaf, bud);

  // Official plump rice-grain body with signature upper-left semicircular hilum/embryo notch!
  // Local bounds: x in [-31, 31], y in [-48, 48]
  const bodyPath = el("path", {
    d: [
      "M 0 -48",
      "C 21 -48 32 -26 32 2",
      "C 32 30 19 48 0 48",
      "C -19 48 -32 30 -32 2",
      "C -32 -12 -29 -24 -23.5 -32.5",
      // Iconic semicircular embryo/hilum notch curving smoothly inward on upper-left shoulder
      "C -17.5 -32.5 -14.5 -36.5 -15 -41.5",
      "C -10.5 -46 -5.5 -48 0 -48 Z",
    ].join(" "),
    fill: bodyColor,
  });

  // Face group positioned in lower-middle of the rice grain (matching icon.png)
  const face = el("g", { transform: "translate(0 7)" });

  // Blush cheeks (soft coral-peach horizontal ovals below/outside eyes)
  const leftCheek = el("ellipse", {
    cx: "-20.5",
    cy: "9.5",
    rx: "5.2",
    ry: "3.1",
    fill: "#F1AE96",
    opacity: "0.88",
  });
  const rightCheek = el("ellipse", {
    cx: "20.5",
    cy: "9.5",
    rx: "5.2",
    ry: "3.1",
    fill: "#F1AE96",
    opacity: "0.88",
  });

  // Eyes (vertical dark-charcoal ovals + happy crescent arcs for sustained singing)
  const leftEyeG = el("g", { transform: "translate(-12.5 -1.5)" });
  const leftEyeOval = el("ellipse", { cx: "0", cy: "0", rx: "3.7", ry: "5.8", fill: "#1B241E" });
  const leftEyeHappy = el("path", {
    d: "M -4.8 1.4 Q 0 -5.6 4.8 1.4",
    fill: "none",
    stroke: "#1B241E",
    "stroke-width": "2.9",
    "stroke-linecap": "round",
    opacity: "0",
  });
  leftEyeG.append(leftEyeOval, leftEyeHappy);

  const rightEyeG = el("g", { transform: "translate(12.5 -1.5)" });
  const rightEyeOval = el("ellipse", { cx: "0", cy: "0", rx: "3.7", ry: "5.8", fill: "#1B241E" });
  const rightEyeHappy = el("path", {
    d: "M -4.8 1.4 Q 0 -5.6 4.8 1.4",
    fill: "none",
    stroke: "#1B241E",
    "stroke-width": "2.9",
    "stroke-linecap": "round",
    opacity: "0",
  });
  rightEyeG.append(rightEyeOval, rightEyeHappy);

  // Expressive mouth centered slightly below eye midpoint
  const mouthG = el("g", { transform: "translate(0 11)" });
  const mouthPath = el("path", {
    d: "M -4.2 -0.6 Q 0 2.8 4.2 -0.6",
    fill: "none",
    stroke: "#1B241E",
    "stroke-width": "2.3",
    "stroke-linecap": "round",
    "stroke-linejoin": "round",
  });
  const tonguePath = el("path", {
    d: "",
    fill: "#E58E7C",
    "clip-path": `url(#mili-mouth-clip-${id})`,
  });
  const teethPath = el("path", {
    d: "",
    fill: "none",
    stroke: "#FFFDF5",
    "stroke-width": "1.1",
    "stroke-linecap": "round",
    opacity: "0.75",
  });
  mouthG.append(mouthPath, tonguePath, teethPath);

  face.append(leftCheek, rightCheek, leftEyeG, rightEyeG, mouthG);
  rig.append(sprout, bodyPath, face);
  svg.append(rig);

  // Optional cute floating golden musical note badge for suqing when singing
  let noteBadge = null;
  if (isSuqing) {
    noteBadge = el("g", { transform: "translate(97 22)", opacity: "0" });
    const noteText = el("text", {
      x: "0",
      y: "0",
      fill: "#F0C062",
      "font-size": "18",
      "font-weight": "900",
      "font-family": "Nunito, sans-serif",
      "text-anchor": "middle",
    });
    noteText.textContent = "♪";
    noteBadge.append(noteText);
    svg.append(noteBadge);
  }

  root.append(svg);

  let labelEl = null;
  if (label) {
    labelEl = document.createElement("span");
    labelEl.className = "mili-mascot-name";
    labelEl.textContent = label;
    root.append(labelEl);
  }

  // Animation state
  let curFrame = { open: 0, width: 0.28, shape: "rest", energy: 0, happy: 0 };
  let isSingingMode = false;
  let bpm = 104;
  let pitchReaction = null; // { shape, open, tiltOffset, untilMs }
  let nextBlinkMs = performance.now() + 1800 + Math.random() * 2400;
  let blinkStartMs = -1;
  const phaseOffset = Math.random() * Math.PI * 2;
  let rafId = 0;

  function applyMouth(shape, open, width) {
    const m = buildMouthPaths(shape, open, width);
    mouthPath.setAttribute("d", m.d);
    mouthClipPath.setAttribute("d", m.d);
    if (m.mode === "stroke") {
      mouthPath.setAttribute("fill", "none");
      mouthPath.setAttribute("stroke", "#1B241E");
      mouthPath.setAttribute("stroke-width", "2.4");
    } else {
      mouthPath.setAttribute("fill", "#1B241E");
      mouthPath.setAttribute("stroke", "none");
    }
    tonguePath.setAttribute("d", m.tongue);
    teethPath.setAttribute("d", m.teeth);
  }

  function renderAt(nowMs) {
    const t = nowMs / 1000;

    // Check active Jianpu drag pitch reaction
    let activeShape = curFrame.shape;
    let activeOpen = curFrame.open;
    let activeWidth = curFrame.width;
    let activeEnergy = curFrame.energy;
    let activeHappy = isSingingMode ? curFrame.happy : 0;
    let extraTilt = 0;

    if (pitchReaction && nowMs < pitchReaction.untilMs) {
      const rem = (pitchReaction.untilMs - nowMs) / 260;
      const ease = Math.min(1, rem * 1.4);
      activeShape = pitchReaction.shape;
      activeOpen = pitchReaction.open * ease;
      activeWidth = pitchReaction.shape === "ah" ? 0.72 : 0.44;
      activeEnergy = 0.65 * ease;
      extraTilt = pitchReaction.tiltOffset * ease;
    } else if (pitchReaction) {
      pitchReaction = null;
    }

    // Update DOM data attributes for accessibility & verification
    root.dataset.viseme = activeShape;
    root.dataset.open = activeOpen.toFixed(2);
    root.dataset.happy = activeHappy > 0.45 ? "1" : "0";
    root.classList.toggle("is-active", activeOpen > 0.08);

    // Mouth morph
    applyMouth(activeShape, activeOpen, activeWidth);

    // Natural blinking (every 2.8 - 5.2s, 140ms blink duration)
    let blinkScaleY = 1;
    if (blinkStartMs < 0 && nowMs >= nextBlinkMs) {
      blinkStartMs = nowMs;
    }
    if (blinkStartMs >= 0) {
      const dt = nowMs - blinkStartMs;
      if (dt < 70) {
        blinkScaleY = 1 - 0.92 * (dt / 70);
      } else if (dt < 140) {
        blinkScaleY = 0.08 + 0.92 * ((dt - 70) / 70);
      } else {
        blinkStartMs = -1;
        nextBlinkMs = nowMs + 2800 + Math.random() * 2400;
      }
    }

    // Happy singing eyes (^ ^) vs normal blinking ovals
    const showHappy = activeHappy > 0.45;
    leftEyeOval.setAttribute("opacity", showHappy ? "0" : "1");
    rightEyeOval.setAttribute("opacity", showHappy ? "0" : "1");
    leftEyeHappy.setAttribute("opacity", showHappy ? "1" : "0");
    rightEyeHappy.setAttribute("opacity", showHappy ? "1" : "0");

    const eyeSy = showHappy ? 1 : blinkScaleY;
    leftEyeG.setAttribute("transform", `translate(-12.5 -1.5) scale(1 ${eyeSy.toFixed(3)})`);
    rightEyeG.setAttribute("transform", `translate(12.5 -1.5) scale(1 ${eyeSy.toFixed(3)})`);

    // Subtle cheek blush boost when singing loudly
    const blushOp = (0.85 + 0.15 * activeEnergy).toFixed(2);
    leftCheek.setAttribute("opacity", blushOp);
    rightCheek.setAttribute("opacity", blushOp);

    // Gentle idle breathing (+/- 1.5%) + energetic vocal bounce + BPM sway
    const breath = 1 + 0.015 * Math.sin(t * 2.3 + phaseOffset);
    const beatHz = bpm / 60;
    const bounceY = activeEnergy > 0.05
      ? -activeEnergy * (2.6 + 1.8 * Math.abs(Math.sin(t * Math.PI * beatHz)))
      : Math.sin(t * 2.3 + phaseOffset) * 1.0;
    const swayDeg = activeEnergy > 0.05
      ? Math.sin(t * Math.PI * beatHz + phaseOffset) * (2.8 * activeEnergy)
      : Math.sin(t * 1.4 + phaseOffset) * 1.1;
    const totalTilt = baseTilt + swayDeg + extraTilt;

    rig.setAttribute(
      "transform",
      `translate(60 ${(96 + bounceY).toFixed(2)}) rotate(${totalTilt.toFixed(2)}) scale(${breath.toFixed(4)} ${(2 - breath + activeEnergy * 0.025).toFixed(4)})`
    );

    // Sprout leaf bobbing
    const sproutRot = Math.sin(t * (activeEnergy > 0.08 ? Math.PI * beatHz * 2 : 2.1) + phaseOffset) * (3.5 + activeEnergy * 8.5);
    sprout.setAttribute("transform", `translate(0 -48) rotate(${sproutRot.toFixed(2)})`);

    // Su Qing's cute floating golden musical note when singing
    if (noteBadge) {
      const noteOp = isSingingMode && activeEnergy > 0.15 ? Math.min(1, activeEnergy * 1.35) : 0;
      const noteY = 22 - Math.sin(t * 4.2) * 3.5;
      const noteX = 97 + Math.cos(t * 2.8) * 2.0;
      noteBadge.setAttribute("opacity", noteOp.toFixed(2));
      noteBadge.setAttribute("transform", `translate(${noteX.toFixed(1)} ${noteY.toFixed(1)})`);
    }
  }

  function loop(nowMs) {
    renderAt(nowMs);
    rafId = requestAnimationFrame(loop);
  }

  function start() {
    if (!rafId && typeof requestAnimationFrame === "function") {
      rafId = requestAnimationFrame(loop);
    }
  }

  function destroy() {
    if (rafId && typeof cancelAnimationFrame === "function") {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
    root.remove();
  }

  function setFrame(frame, opts = {}) {
    curFrame = frame ?? { open: 0, width: 0.28, shape: "rest", energy: 0, happy: 0 };
    if (opts.singing !== undefined) isSingingMode = Boolean(opts.singing);
    if (opts.bpm !== undefined) bpm = opts.bpm;
    // Immediately reflect frame in DOM so synchronous reads / tests see it right away
    renderAt(typeof performance !== "undefined" ? performance.now() : 0);
  }

  function setIdle() {
    setFrame({ open: 0, width: 0.28, shape: "rest", energy: 0, happy: 0 }, { singing: false });
  }

  function setPose(shape, { open = 0.78, width = 0.65, happy = 0, singing = false } = {}) {
    setFrame({ open, width, shape, energy: shape === "rest" ? 0 : 0.8, happy }, { singing });
  }

  function reactToPitch(midi, minMidi = 55, maxMidi = 74) {
    const norm = Math.max(0, Math.min(1, (midi - minMidi) / Math.max(1, maxMidi - minMidi)));
    pitchReaction = {
      shape: norm > 0.55 ? "ah" : "oh",
      open: 0.48 + norm * 0.46,
      tiltOffset: (0.5 - norm) * 11, // higher note tilts slightly up-left, lower down-right
      untilMs: (typeof performance !== "undefined" ? performance.now() : 0) + 260,
    };
    renderAt(typeof performance !== "undefined" ? performance.now() : 0);
  }

  function setLabel(text) {
    if (!text) {
      if (labelEl) { labelEl.remove(); labelEl = null; }
      return;
    }
    if (!labelEl) {
      labelEl = document.createElement("span");
      labelEl.className = "mili-mascot-name";
      root.append(labelEl);
    }
    labelEl.textContent = text;
  }

  start();

  return {
    el: root,
    setFrame,
    setIdle,
    setPose,
    reactToPitch,
    setLabel,
    destroy,
  };
}
