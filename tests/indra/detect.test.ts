import { readFileSync } from "fs";
import { join } from "path";

import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import * as ort from "onnxruntime-node";
import { ImageProcessor, cv } from "ppu-ocv";

import { opencvImageOps } from "../../src/core/opencv-image-ops.js";
import { decode, pageToInput } from "../../src/indra/det-post.js";
import type { ImageOps } from "../../src/indra/image.js";
import type { IndraPipeline } from "../../src/indra/pipeline.js";
import { readTurn } from "../../src/indra/turn-check.js";
import { estimateSkew, preview } from "../../src/indra/upright.js";
import { floats, item, output } from "../../src/indra/util.js";
import type { ModelPreset } from "../../src/model-catalogue.js";
import {
  GOLDEN_DIR,
  PRESET_CASES,
  event,
  events,
  field,
  finalRead,
  loadCase,
  loadGray,
  makePipeline,
  releaseSessions,
  session,
  sha256,
} from "./golden.js";

let ops: ImageOps;
const det = new Map<ModelPreset, ort.InferenceSession>();

beforeAll(async () => {
  await ImageProcessor.initRuntime();
  ops = opencvImageOps(cv);
  det.set("v1.2", await session("det", "v1.2"));
  det.set("v1.1", await session("det", "v1.1"));
  det.set("v3.1", await session("det", "v3.1"));
});

// Cases whose page reaches detection unrotated and unskewed, so the golden
// gray page is the detector's page.
const UPRIGHT = PRESET_CASES.filter(([preset, name]) => {
  const turn = events(finalRead(loadCase(name, preset)), "turn")[0];
  return turn !== undefined && turn["k"] === 0 && turn["skew"] === 0;
});

describe("detection matches the reference", () => {
  test.each(UPRIGHT)("%s %s", async (preset, name) => {
    const c = finalRead(loadCase(name, preset));
    const session = det.get(preset);
    if (!session) throw new Error(`no detector for ${preset}`);
    const gray = await loadGray(item(c.gray, 0));
    const passes = events(c, "detect_at");
    expect(events(c, "det.run").length).toBe(passes.length);
    for (const [i, pass] of passes.entries()) {
      const { input, scale } = pageToInput(gray, field<number>(pass, "long_side"), ops);
      // Detector input is byte-exact: INTER_AREA downscale takes no platform HAL path.
      expect(sha256(input.data)).toBe(field<string>(event(c, "det.run", i), "input_sha"));
      expect(scale).toBeCloseTo(field<number>(pass, "scale"), 7);

      const x = new ort.Tensor("float32", input.data, [1, 1, input.height, input.width]);
      const out = output(await session.run({ x }), "out");
      const [, , h = 0, w = 0] = out.dims;
      const boxes = decode(floats(out), h, w);
      const want = field<number[][]>(pass, "boxes");
      expect(boxes.length).toBe(want.length);
      for (const [j, box] of boxes.entries()) {
        const [x0, y0, x1, y1, score] = item(want, j);
        expect(box[0]).toBeCloseTo(x0 ?? NaN, 2);
        expect(box[1]).toBeCloseTo(y0 ?? NaN, 2);
        expect(box[2]).toBeCloseTo(x1 ?? NaN, 2);
        expect(box[3]).toBeCloseTo(y1 ?? NaN, 2);
        expect(box[4]).toBeCloseTo(score ?? NaN, 3);
      }
    }
  });
});

afterAll(releaseSessions);

describe("tiled detection matches the reference", () => {
  test("a 4400 px plan sheet with small labels is detected in tiles", async () => {
    // SAFETY: scripts/golden/tiled.py writes this shape.
    const want = JSON.parse(readFileSync(join(GOLDEN_DIR, "tiled.json"), "utf8")) as {
      boxes: number[][];
    };
    const pipeline = await makePipeline(false, "opencv", "v1.2");
    const boxes = await pipeline.detect(await loadGray("tiled.gray.png"));
    expect(boxes.length).toBe(want.boxes.length);
    for (const [i, b] of boxes.entries()) {
      for (let k = 0; k < 4; k++) expect(b[k]).toBeCloseTo(item(item(want.boxes, i), k), 2);
    }
  }, 60_000);
});

describe("a detector long side per call", () => {
  const sides: number[] = [];
  let p: IndraPipeline;

  beforeAll(async () => {
    const s = await session("det", "v1.2");
    const run = s.run.bind(s);
    // SAFETY: the real session's run, recording the long side of each detector input.
    s.run = (async (feeds: ort.InferenceSession.FeedsType) => {
      const [, , h = 0, w = 0] = feeds["x"]?.dims ?? [];
      sides.push(Math.max(h, w));
      return run(feeds);
    }) as typeof s.run;
    p = await makePipeline(false, "opencv", "v1.2", s);
  });

  test("page() detects at the side given, and at det_long_side without one", async () => {
    const gray = await loadGray("two-column.p0.gray.png");
    sides.length = 0;
    await p.page(gray, true, 1536);
    expect(sides).toEqual([1536]);
    sides.length = 0;
    const page = await p.page(gray);
    expect(sides).toEqual([p.longSide]);
    expect(page.markdown).toBe(item(loadCase("two-column").pages, 0).markdown);
  }, 60_000);

  test("the turn check reads its lines at the side given", async () => {
    const gray = await loadGray("rotated-90.p0.gray.png");
    const small = preview(gray, ops);
    sides.length = 0;
    await readTurn(p, gray, estimateSkew(small, ops), small, [0.05, 0.45, 0, 0.45, 0.05], 1536);
    expect(sides.length).toBeGreaterThan(0);
    expect(new Set(sides)).toEqual(new Set([1536]));
  }, 60_000);

  test("two pages at once keep their own sides", async () => {
    const gray = await loadGray("two-column.p0.gray.png");
    const [, page] = await Promise.all([p.page(gray, true, 1536), p.page(gray)]);
    expect(page.markdown).toBe(item(loadCase("two-column").pages, 0).markdown);
  }, 60_000);

  test("a side that is not a whole number above 0 throws", async () => {
    const gray = await loadGray("two-column.p0.gray.png");
    await expect(p.detect(gray, 0)).rejects.toThrow("detLongSide must be a whole number above 0");
    await expect(p.detect(gray, 1.5)).rejects.toThrow(RangeError);
  });
});
