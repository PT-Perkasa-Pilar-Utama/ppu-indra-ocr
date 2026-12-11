// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 PT Perkasa Pilar Utama

import type { InferenceSession } from "onnxruntime-common";

import type { DetBox } from "../indra/det-post.js";
import type { Gray } from "../indra/image.js";
import { grayFromRgba } from "../indra/image.js";
import { NgramLM } from "../indra/lm.js";
import type { MathReading } from "../indra/math.js";
import type { TsrSessions } from "../indra/table-rel.js";
import { tsrRelInfo } from "../indra/table-rel.js";
import type { VerifyFile } from "../indra/table-verify.js";
import { IndraPipeline } from "../indra/pipeline.js";
import type { Box } from "../indra/rec-preproc.js";
import { tsImageOps } from "../indra/ts-image-ops.js";
import type {
  IndraMeta,
  Orientation,
  Page,
  ReadingOrder,
  RecLine,
  Straightened,
} from "../indra/types.js";
import type { BatchOptions, ConvertOptions, IndraOptions, ProcessingEngine } from "../interface.js";
import type { ModelFile, ModelPreset } from "../model-catalogue.js";
import {
  BASE_FILES,
  DEFAULT_PRESET,
  GROUP_FILES,
  LM_FILES,
  MATH_FILES,
  MODEL_FILES,
  MODEL_PRESETS,
  defaultModelUrl,
} from "../model-catalogue.js";
import type { BatchItemResult, RunPoolOptions } from "./batch.js";
import { createAsyncQueue, runPool } from "./batch.js";
import { loadMathReader } from "./load-math.js";
import { opencvImageOps } from "./opencv-image-ops.js";
import type { CoreCanvas, PlatformProvider } from "./platform.js";
import { createSessionWithFallback } from "./session-factory.js";

/** An image to read: encoded bytes (PNG, JPEG, ...), a platform canvas, or 8-bit gray pixels. */
export type ImageInput<TCanvas = CoreCanvas> = ArrayBuffer | Uint8Array | TCanvas | Gray;

function isGray<T>(image: ImageInput<T>): image is Gray {
  return (
    typeof image === "object" &&
    image !== null &&
    "data" in image &&
    image.data instanceof Uint8Array &&
    "width" in image &&
    "height" in image &&
    image.data.length === Number(image.width) * Number(image.height)
  );
}

/**
 * Indra OCR on one platform. Call `initialize()` once, then `convert()` a page,
 * or run the stages yourself: `orient`, `straighten`, `detect`, `recognize`,
 * `order`, `readMath`. Call `destroy()` to release the models.
 */
export abstract class BaseIndraOcrService<TCanvas = CoreCanvas> {
  protected readonly options: IndraOptions;
  private indra: IndraPipeline | null = null;
  private sessions: InferenceSession[] = [];
  private engineInUse: ProcessingEngine | null = null;

  protected constructor(
    protected readonly platform: PlatformProvider<TCanvas>,
    options: IndraOptions = {}
  ) {
    this.options = { ...options };
  }

  protected log(message: string): void {
    if (this.options.verbose) console.log(`[IndraOcrService] ${message}`);
  }

  public isInitialized(): boolean {
    return this.indra !== null;
  }

  /** The engine in use after initialize(). */
  public get engine(): ProcessingEngine | null {
    return this.engineInUse;
  }

  /** The stage pipeline. Throws before initialize(). */
  public get pipeline(): IndraPipeline {
    if (!this.indra) throw new Error("IndraOcrService is not initialized: call initialize() first");
    return this.indra;
  }

  /** The model preset in use. */
  public get preset(): ModelPreset {
    return this.options.model ?? DEFAULT_PRESET;
  }

  /** Whether a model file comes from the options or the preset. */
  private has(role: ModelFile): boolean {
    return (
      this.options.models?.[role] !== undefined || MODEL_PRESETS[this.preset].files.includes(role)
    );
  }

  /**
   * Load the models (and OpenCV for the opencv engine). Safe to call twice.
   * The script groups' recognizers and the language models load later, on
   * the first line that needs them.
   */
  public async initialize(): Promise<void> {
    if (this.indra) return;
    const math = this.options.math ?? this.platform.defaultMath;
    // Loaded now: the base models, hw.onnx (it classifies every page's lines),
    // the false-table verifier's weights and the math files the preset has.
    // The script groups' recognizers, rec_hw.onnx and the language models load
    // on the first line that needs them, the table models on the first table.
    const eager: ModelFile[] = [
      ...BASE_FILES,
      ...(this.has("recHw") && this.has("hw") ? ["hw" as const] : []),
    ];
    const roles = math ? [...eager, ...MATH_FILES.filter((r) => this.has(r))] : eager;
    const bytes = new Map(
      await Promise.all(
        roles.map(async (role): Promise<[ModelFile, ArrayBuffer]> => [role, await this.load(role)])
      )
    );
    const text = (role: ModelFile): string => new TextDecoder().decode(bytes.get(role));
    const session = async (role: ModelFile): Promise<InferenceSession> => {
      const s = await createSessionWithFallback(
        this.platform.ort,
        new Uint8Array(bytes.get(role) ?? (await this.load(role))),
        this.options.session,
        (msg) => this.log(msg),
        (next) => (this.options.session = next)
      );
      this.sessions.push(s);
      return s;
    };
    const ops = await this.imageOps();
    // SAFETY: meta.json ships with the models in this shape.
    const meta = JSON.parse(text("meta")) as IndraMeta;
    const reader = math
      ? await loadMathReader(this.platform.ort.Tensor, (r) => this.has(r), session, text, ops)
      : undefined;
    const lazy =
      <T>(role: ModelFile, open: () => Promise<T>) =>
      async (): Promise<T> => {
        this.log(`loading ${MODEL_FILES[role]} on first use`);
        return open();
      };
    const groups = Object.fromEntries(
      Object.entries(GROUP_FILES).flatMap(([name, role]) =>
        this.has(role) ? [[name, lazy(role, () => session(role))]] : []
      )
    );
    const lm = this.options.lm ?? this.platform.defaultLm;
    const lms = Object.fromEntries(
      Object.entries(LM_FILES).flatMap(([name, role]) =>
        lm && this.has(role)
          ? [[name, lazy(role, async () => NgramLM.fromNpz(new Uint8Array(await this.load(role))))]]
          : []
      )
    );
    const hw = eager.includes("hw")
      ? { hw: { cls: await session("hw"), rec: lazy("recHw", () => session("recHw")) } }
      : {};
    const tables = this.has("tsrRel")
      ? { tables: lazy("tsrRel", () => this.tsrSessions(session, bytes)) }
      : {};
    // SAFETY: table_verify.json ships with the models in this shape.
    const verify = eager.includes("tableVerify")
      ? { tableVerify: JSON.parse(text("tableVerify")) as VerifyFile }
      : {};
    this.indra = new IndraPipeline(
      this.platform.ort.Tensor,
      {
        det: await session("det"),
        rec: await session("rec"),
        script: await session("script"),
        orient: await session("orient"),
        order: await session("order"),
        groups,
        lms,
        ...hw,
        ...tables,
        ...verify,
      },
      meta,
      ops,
      { furniture: this.options.furniture, adaptive: this.options.adaptive, math: reader, lm }
    );
    this.log(
      `ready: model ${this.preset}, ${roles.length} model files, engine ${this.engineInUse}`
    );
  }

  /** tsr_rel.onnx (its feature width and word buckets read from its bytes), with tsr_split and tsr_refine when the preset has them. */
  private async tsrSessions(
    session: (role: ModelFile) => Promise<InferenceSession>,
    loaded: Map<ModelFile, ArrayBuffer>
  ): Promise<TsrSessions> {
    const buf = await this.load("tsrRel");
    loaded.set("tsrRel", buf); // the session reads the same bytes
    const bytes = new Uint8Array(buf);
    const rel = await session("tsrRel");
    const split = this.has("tsrSplit") ? { split: await session("tsrSplit") } : {};
    const refine = this.has("tsrRefine") ? { refine: await session("tsrRefine") } : {};
    return { ...tsrRelInfo(rel, bytes), rel, ...split, ...refine };
  }

  private async load(role: ModelFile): Promise<ArrayBuffer> {
    const source = this.options.models?.[role];
    const url = source === undefined ? defaultModelUrl(role, this.preset) : "";
    try {
      return await this.platform.loadResource(source, url);
    } catch (err) {
      const from = source instanceof ArrayBuffer ? "the given bytes" : (source ?? url);
      const msg = err instanceof Error ? err.message : String(err);
      throw new Error(`could not load ${MODEL_FILES[role]} from ${from}: ${msg}`, { cause: err });
    }
  }

  private async imageOps(): Promise<typeof tsImageOps> {
    const opencv = this.platform.opencv;
    const engine = this.options.engine ?? this.platform.defaultEngine;
    this.engineInUse = engine;
    if (engine === "canvas-native") return tsImageOps;
    if (!opencv) throw new Error('the "opencv" engine is not available on this platform');
    return opencvImageOps(await opencv());
  }

  /** Release the models. The service can be initialized again. */
  public async destroy(): Promise<void> {
    await Promise.all(this.sessions.map((s) => s.release()));
    this.sessions = [];
    this.indra = null;
  }

  /** 8-bit gray pixels of an image (OpenCV's BT.601 weights for color). */
  public async toGray(image: ImageInput<TCanvas>): Promise<Gray> {
    if (isGray(image)) return image;
    if (this.platform.isCanvas(image)) return grayFromRgba(this.platform.pixels(image));
    if (image instanceof ArrayBuffer || image instanceof Uint8Array) {
      const buf =
        image instanceof Uint8Array
          ? image.buffer.slice(image.byteOffset, image.byteOffset + image.byteLength)
          : image;
      // SAFETY: slice() of a Uint8Array's buffer is an ArrayBuffer, never shared.
      const canvas = await this.platform.decodeImage(buf as ArrayBuffer);
      return grayFromRgba(this.platform.pixels(canvas));
    }
    throw new TypeError(
      "image must be encoded bytes, a canvas, or { data, width, height } gray pixels"
    );
  }

  /** OCR of one page image: markdown, text, lines and layout blocks. */
  public async convert(image: ImageInput<TCanvas>, options: ConvertOptions = {}): Promise<Page> {
    return this.pipeline.page(await this.toGray(image), true, options.detLongSide);
  }

  /** Convert many images. Results keep the input order. */
  public async convertBatch(
    images: Iterable<ImageInput<TCanvas>> | AsyncIterable<ImageInput<TCanvas>>,
    options: BatchOptions & { settle: true }
  ): Promise<BatchItemResult<Page>[]>;
  public async convertBatch(
    images: Iterable<ImageInput<TCanvas>> | AsyncIterable<ImageInput<TCanvas>>,
    options?: BatchOptions
  ): Promise<Page[]>;
  public async convertBatch(
    images: Iterable<ImageInput<TCanvas>> | AsyncIterable<ImageInput<TCanvas>>,
    options: BatchOptions = {}
  ): Promise<Page[] | BatchItemResult<Page>[]> {
    const collected: BatchItemResult<Page>[] = [];
    await runPool(
      images,
      this.poolOptions(images, options),
      (image) => this.convert(image),
      (r) => {
        collected[r.index] = r;
      }
    );
    if (options.settle) return collected;
    // Without settle, runPool rethrows the first failure, so every item here is fulfilled.
    return collected.flatMap((r) => (r.status === "fulfilled" ? [r.value] : []));
  }

  /** Convert many images, yielding each result as it finishes (completion order). */
  public async *convertStream(
    images: Iterable<ImageInput<TCanvas>> | AsyncIterable<ImageInput<TCanvas>>,
    options: BatchOptions = {}
  ): AsyncGenerator<BatchItemResult<Page>> {
    const queue = createAsyncQueue<BatchItemResult<Page>>();
    const pump = (async (): Promise<void> => {
      try {
        await runPool(
          images,
          this.poolOptions(images, options),
          (image) => this.convert(image),
          (r) => queue.push(r)
        );
        queue.close();
      } catch (error) {
        queue.fail(error);
      }
    })();
    yield* queue.drain();
    await pump;
  }

  private poolOptions(images: unknown, options: BatchOptions): RunPoolOptions {
    return {
      concurrency: options.concurrency ?? 1,
      settle: options.settle ?? false,
      signal: options.signal,
      onProgress: options.onProgress,
      total: Array.isArray(images) ? images.length : undefined,
    };
  }

  /** Quarter turns (counter-clockwise) the content is turned by, or 4 for vertical writing, from orient.onnx. */
  public async orient(image: ImageInput<TCanvas>): Promise<Orientation> {
    return this.pipeline.orient(await this.toGray(image));
  }

  /** The page turned upright by `turns` quarter turns (4: vertical writing, columns become lines) and deskewed. */
  public async straighten(image: ImageInput<TCanvas>, turns = 0): Promise<Straightened> {
    return this.pipeline.straighten(await this.toGray(image), turns);
  }

  /** Line boxes (x0, y0, x1, y1, score) in image pixels. */
  public async detect(image: ImageInput<TCanvas>): Promise<DetBox[]> {
    return this.pipeline.detect(await this.toGray(image));
  }

  /**
   * Text, confidence and character positions of each box, one line per box.
   * Boxes should hug the text: the recognizer crops 0.3 x the box height on
   * each side and 0.2 x above and below (v1.1's main recognizer also sees
   * 1.6 x the height above and below as context). A box from another detector
   * that carries its own padding shrinks the text and reads worse; trim it
   * first. `vertical`: the image is a vertical page turned a quarter turn
   * counter-clockwise, every line a column of CJK characters.
   */
  public async recognize(
    image: ImageInput<TCanvas>,
    boxes: readonly Box[],
    vertical = false
  ): Promise<RecLine[]> {
    return this.pipeline.recognize(await this.toGray(image), boxes, 64, vertical);
  }

  /** Reading order of lines, with the layout heads' class and same-block logits. */
  public async order(
    boxes: readonly Box[],
    texts: readonly string[],
    width: number,
    height: number
  ): Promise<ReadingOrder> {
    return this.pipeline.readingOrder(boxes, texts, width, height);
  }

  /** Math readings (text with inline LaTeX, mean token probability) of the boxes. Needs `math: true`. */
  public async readMath(image: ImageInput<TCanvas>, boxes: readonly Box[]): Promise<MathReading[]> {
    const math = this.pipeline.mathReader;
    if (!math) throw new Error("readMath needs the service created with { math: true }");
    return math.read(await this.toGray(image), boxes);
  }
}
