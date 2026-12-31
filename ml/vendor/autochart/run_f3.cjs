#!/usr/bin/env node
"use strict";

/**
 * Fretformer 3 local ONNX runner bridge for CH AI Studio.
 * Powered by dvar0/autochart (AGPL-3.0-or-later) & Dvaro/fretformer-3 (Fretformer 3 Model License 1.0).
 * Built with Autochart — https://github.com/dvar0/autochart
 */

const fs = require("fs");
const path = require("path");
const sl = require("./engine/lib/onnx/sessionLoader.cjs");
const mm = require("./engine/lib/onnx/modelsManifest.cjs");

const PART_FOLDERS = {
  guitar: "f3-guitar-1",
  drums: "f3-drums-1",
  bass: "f3-bass-1",
};

function parseArgs(argv) {
  const out = {
    modelsDir: "",
    pcmF32: "",
    samples: 0,
    channels: 2,
    sampleRate: 22050,
    stemsDir: "",
    beatsJson: "",
    instruments: ["guitar", "drums", "bass"],
    difficulty: "expert",
    device: "auto",
    style: "standard",
    seed: 20260609,
    title: "Untitled",
    artist: "Unknown",
    outJson: "",
    useMelsplit: true,
  };
  for (let i = 0; i < argv.length; i++) {
    const k = argv[i];
    const next = () => argv[++i];
    if (k === "--models-dir") out.modelsDir = path.resolve(next());
    else if (k === "--pcm-f32") out.pcmF32 = path.resolve(next());
    else if (k === "--samples") out.samples = parseInt(next(), 10);
    else if (k === "--channels") out.channels = parseInt(next(), 10);
    else if (k === "--sample-rate") out.sampleRate = parseInt(next(), 10);
    else if (k === "--stems-dir") out.stemsDir = path.resolve(next());
    else if (k === "--beats-json") out.beatsJson = path.resolve(next());
    else if (k === "--instruments") out.instruments = next().split(",").map((s) => s.trim().toLowerCase()).filter(Boolean);
    else if (k === "--difficulty") out.difficulty = next().trim().toLowerCase();
    else if (k === "--device") out.device = next().trim().toLowerCase();
    else if (k === "--style") out.style = next().trim().toLowerCase();
    else if (k === "--seed") out.seed = parseInt(next(), 10) || 20260609;
    else if (k === "--title") out.title = next();
    else if (k === "--artist") out.artist = next();
    else if (k === "--out-json") out.outJson = path.resolve(next());
    else if (k === "--no-melsplit") out.useMelsplit = false;
  }
  return out;
}

function readFloat32File(filePath) {
  const buf = fs.readFileSync(filePath);
  const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
  return new Float32Array(ab);
}

function progress(stage, pct, message) {
  process.stderr.write(`CHB_F3_PROG ${JSON.stringify({ stage, pct, message })}\n`);
}

function styleSampling(style) {
  if (style === "safe") return { temperature: 0.75, topP: 0.92, greedy: false };
  if (style === "greedy") return { temperature: 0.0, topP: 1.0, greedy: true };
  if (style === "wild") return { temperature: 1.08, topP: 0.99, greedy: false };
  return { temperature: 0.95, topP: 0.98, greedy: false };
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  if (!args.modelsDir || !args.pcmF32 || !args.outJson) {
    throw new Error("Required: --models-dir, --pcm-f32, --out-json");
  }

  const pl = await import("./engine/lib/onnx/pipeline.mjs");
  const tsMod = await import("./engine/lib/transcriberSettings.mjs");
  const { resampleChannel } = await import("./engine/lib/onnx/resample.mjs");

  const tStart = Date.now();
  const resolvedDevice = args.device === "auto" ? await sl.resolveDevice("auto") : sl.normalizeDevice(args.device);
  progress("init", 5, `Fretformer 3 (${resolvedDevice.toUpperCase()}) iniciando...`);

  // Read planar float32 PCM: [left (N), right (N)] or mono [N]
  const raw = readFloat32File(args.pcmF32);
  let left, right;
  if (args.channels === 2) {
    const n = args.samples > 0 ? args.samples : Math.floor(raw.length / 2);
    left = raw.subarray(0, n);
    right = raw.subarray(n, 2 * n);
  } else {
    left = raw;
    right = raw;
  }
  const sr = args.sampleRate || 22050;
  const audioDuration = left.length / sr;

  // Resample to 22050 Hz if caller passed 44100 Hz
  let left22 = left;
  let right22 = right;
  if (sr !== pl.TRANSCRIBER_RATE) {
    left22 = resampleChannel(left, sr, pl.TRANSCRIBER_RATE);
    right22 = resampleChannel(right, sr, pl.TRANSCRIBER_RATE);
  }

  // Load manifests for all requested instruments
  const manifests = {};
  for (const inst of args.instruments) {
    const folder = PART_FOLDERS[inst];
    if (!folder) continue;
    const jobSpec = {
      engine: { modelsFolder: args.modelsDir },
      generator: { models: { onnxFolder: folder } },
    };
    manifests[inst] = await mm.loadModelsManifest(args.modelsDir, jobSpec);
  }
  const firstInst = Object.keys(manifests)[0];
  if (!firstInst) throw new Error("No valid Fretformer 3 instruments requested.");
  const primaryManifest = manifests[firstInst];

  // Step 1: Build mel tables ONCE (either from pre-separated 6 stems OR via melsplit-1)
  let melTables = null;
  let fullMono = null;
  const tMel = Date.now();
  if (args.stemsDir && !args.useMelsplit) {
    progress("melsplit", 14, "Fretformer 3: extrayendo espectrogramas desde stems BS-Roformer...");
    fullMono = new Float32Array(left22.length);
    for (let i = 0; i < left22.length; i++) fullMono[i] = 0.5 * (left22[i] + right22[i]);
    const stemMonos = {};
    for (const sName of ["drums", "bass", "vocals", "guitar", "piano", "other"]) {
      const p = path.join(args.stemsDir, `${sName}.f32`);
      if (fs.existsSync(p)) stemMonos[sName] = readFloat32File(p);
    }
    melTables = await pl.makeMelTables({
      manifest: primaryManifest,
      fullMono,
      stemMonos,
      log: (m) => process.stderr.write(`[f3:mel] ${m}\n`),
    });
  } else {
    progress("melsplit", 12, "Fretformer 3: separando espectrogramas (Melsplit)...");
    const sep = await pl.separateWithMelStems({
      manifest: primaryManifest,
      device: resolvedDevice,
      left: left22,
      right: right22,
      log: (m) => process.stderr.write(`[f3:melsplit] ${m}\n`),
      onProgress: ({ index, total }) => {
        if (total > 0) {
          const p = 12 + Math.round((index / total) * 18);
          progress("melsplit", p, `Fretformer 3 Melsplit (${index}/${total})...`);
        }
      },
    });
    melTables = sep.melTables;
    fullMono = sep.fullMono;
  }
  const melSeconds = (Date.now() - tMel) / 1000;

  // Step 2: Beat grid (external locked grid OR md-beat-1)
  let beatTimes, syncLines, resolution = 192, bpm = 120;
  if (args.beatsJson && fs.existsSync(args.beatsJson)) {
    const bj = JSON.parse(fs.readFileSync(args.beatsJson, "utf8"));
    beatTimes = Float64Array.from(bj.beats || []);
    syncLines = Array.isArray(bj.syncLines) && bj.syncLines.length ? bj.syncLines : null;
    resolution = Number(bj.resolution) || 192;
    bpm = Number(bj.bpm) || 120;
  } else {
    progress("beats", 32, "Fretformer 3: detectando mapa de tempo (md-beat-1)...");
    const det = pl.beatDetectorFor(primaryManifest);
    const td = await pl.detectTiming({
      manifest: primaryManifest,
      device: resolvedDevice,
      mono: fullMono,
      smooth: true,
      detector: det,
      log: (m) => process.stderr.write(`[f3:beat] ${m}\n`),
    });
    beatTimes = td.beats.beatTimes;
    syncLines = td.beats.syncLines;
    bpm = td.beats.tempoBpm || 120;
  }

  // Step 3: Transcribe each requested instrument reusing melTables + beatTimes
  const samp = styleSampling(args.style);
  const instKeys = Object.keys(manifests);
  const results = {};
  const span = 62 / Math.max(1, instKeys.length);

  for (let idx = 0; idx < instKeys.length; idx++) {
    const inst = instKeys[idx];
    const manifest = manifests[inst];
    const basePct = 35 + Math.round(idx * span);
    const labelMap = { guitar: "Guitarra", drums: "Pro Drums", bass: "Bajo" };
    progress(`f3_${inst}`, basePct, `Fretformer 3: generando ${labelMap[inst] || inst}...`);

    const stageVocab = manifest?.stages?.transcriber?.vocab || {};
    const knobNames = Array.isArray(stageVocab.DESCRIPTOR_NAMES) ? stageVocab.DESCRIPTOR_NAMES.map(String) : [];
    const settings = {
      ...tsMod.DEFAULT_TRANSCRIBER_SETTINGS,
      difficulty: args.difficulty,
      temperature: samp.temperature,
      topP: samp.topP,
      greedy: samp.greedy,
      seed: args.seed,
      guidanceScale: 1.0,
      solos: inst === "guitar" ? "auto" : "off",
      nps: null,
      drumFlags: { dyn: "auto", fill: "auto", roll: "auto" },
      knobs: {},
    };

    const tInst = Date.now();
    const tr = await pl.transcribe({
      manifest,
      device: resolvedDevice,
      settings,
      knobNames,
      fullMono,
      melTables,
      audioDuration,
      beatTimes,
      resolution,
      syncLines,
      log: (m) => process.stderr.write(`[f3:${inst}] ${m}\n`),
      onPartial: (ev) => {
        if (ev && ev.totalBeats > 0) {
          const frac = Math.min(1, (ev.committedBeats || 0) / ev.totalBeats);
          const p = Math.min(96, basePct + Math.round(frac * span));
          progress(`f3_${inst}`, p, `Fretformer 3 ${labelMap[inst] || inst} (${Math.round(frac * 100)}%)...`);
        }
      },
    });

    const chart = pl.chartFromTokens({
      tokens: tr.tokens,
      structure: tr.structure,
      nBeats: tr.nBeats,
      resolution,
      syncLines: tr.syncLines,
      offset: 0,
      metadata: { title: args.title, artist: args.artist, charter: "CH AI Studio (Built with Autochart · Fretformer 3)" },
      difficulty: args.difficulty,
      chartFormat: pl.chartFormatOf(manifest),
      instrument: pl.instrumentOf(manifest),
      tokenFormat: pl.drumTokenFormatOf(manifest),
    });

    results[inst] = {
      seconds: Math.round((Date.now() - tInst) / 10) / 100,
      device: tr.device || resolvedDevice,
      nBeats: tr.nBeats,
      noteLineCount: chart.noteLineCount || 0,
      syncLines: tr.syncLines || syncLines || [],
      chartText: chart.text,
      structureMarks: chart.structureMarks || null,
    };

    // Release sessions between instruments to keep RAM/VRAM bounded
    await sl.releaseAllSessions();
  }

  const payload = {
    engine: "fretformer_v3",
    attribution: "Built with Autochart (https://github.com/dvar0/autochart)",
    device: resolvedDevice,
    bpm: Number(bpm),
    resolution,
    audioDuration: Number(audioDuration.toFixed(4)),
    beats: Array.from(beatTimes),
    syncLines: syncLines || results[firstInst]?.syncLines || [],
    melSeconds: Math.round(melSeconds * 100) / 100,
    totalSeconds: Math.round((Date.now() - tStart) / 10) / 100,
    instruments: results,
  };

  fs.writeFileSync(args.outJson, JSON.stringify(payload), "utf8");
  progress("done", 100, `Fretformer 3 completado en ${payload.totalSeconds}s`);
}

main().catch((err) => {
  process.stderr.write(`CHB_F3_ERROR ${err && err.stack ? err.stack : String(err)}\n`);
  process.exit(1);
});
