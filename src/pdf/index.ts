// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 PT Perkasa Pilar Utama

/**
 * @module
 *
 * PDF input for Indra OCR: the PDF's own text layer where it can be trusted,
 * OCR elsewhere. Needs the optional peer dependency `@embedpdf/pdfium`.
 *
 * @example
 * ```ts
 * import { IndraOcrService } from "ppu-indra-ocr";
 * import { convertPdf } from "ppu-indra-ocr/pdf";
 *
 * const service = new IndraOcrService();
 * await service.initialize();
 * const pages = await convertPdf(service, pdfBytes);
 * console.log(pages.map((p) => p.markdown).join("\n\n"));
 * ```
 *
 * @example Several processes share one PDF: each reads its own pages.
 * ```ts
 * // Worker 2 of 3 reads pages 2, 5, 8, ...
 * const count = await countPdfPages(pdfBytes);
 * const mine = Array.from({ length: count }, (_, i) => i + 1).filter((n) => n % 3 === 2);
 * const pages = await convertPdf(service, pdfBytes, { pages: mine });
 * ```
 */

import { init } from "@embedpdf/pdfium";
import type { WrappedPdfiumModule } from "@embedpdf/pdfium";

import type { PdfPageOptions } from "../indra/document.js";
import { isPdf, pdfPage } from "../indra/document.js";
import type { IndraPipeline } from "../indra/pipeline.js";
import type { Page } from "../indra/types.js";
import { PdfiumDocument } from "./pdfium.js";

export type { PdfMode, PdfPageOptions } from "../indra/document.js";
export { isPdf } from "../indra/document.js";
export { PdfiumDocument, PdfiumPage } from "./pdfium.js";

/** The @embedpdf/pdfium release this package is tested with (its wasm is fetched from a CDN in browsers). */
export const PDFIUM_VERSION = "2.15.1";

export type ConvertPdfOptions = PdfPageOptions & {
  /**
   * Page numbers to read, from 1, in the order given, each once. Other pages
   * are not rendered, so several processes can split one PDF (see
   * countPdfPages) and merge their pages by `pageNumber`. An empty list reads
   * no page. Default: every page.
   */
  pages?: readonly number[];
  /** Read at most this many pages (0: all); with `pages`, the first this many of the list. */
  maxPages?: number;
  /** Password of an encrypted PDF. */
  password?: string;
  /** A pdfium module from loadPdfium(); loaded once and reused when omitted. */
  pdfium?: WrappedPdfiumModule;
};

/** One page of a PDF. */
export type PdfPage = Page & {
  /** Page number in the PDF, from 1. */
  pageNumber: number;
};

let shared: Promise<WrappedPdfiumModule> | undefined;

/**
 * Load pdfium (WebAssembly). `wasm` is the pdfium.wasm bytes or URL; by
 * default Node reads it from the installed package and a browser fetches it
 * from jsDelivr.
 */
export async function loadPdfium(wasm?: ArrayBuffer | string): Promise<WrappedPdfiumModule> {
  const bytes = wasm instanceof ArrayBuffer ? wasm : await fetchWasm(wasm);
  const module = await init({ wasmBinary: bytes });
  module.PDFiumExt_Init();
  return module;
}

async function fetchWasm(url?: string): Promise<ArrayBuffer> {
  if (!url && globalThis.process?.versions?.node) {
    const { createRequire } = await import("module");
    const { readFile } = await import("fs/promises");
    // The standalone binaries embed pdfium.wasm and point here; node_modules is not there.
    const file = await readFile(
      process.env.PPU_INDRA_OCR_PDFIUM_WASM ||
        createRequire(import.meta.url).resolve("@embedpdf/pdfium/pdfium.wasm")
    );
    return file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength);
  }
  const src =
    url ?? `https://cdn.jsdelivr.net/npm/@embedpdf/pdfium@${PDFIUM_VERSION}/dist/pdfium.wasm`;
  const res = await fetch(src);
  if (!res.ok) throw new Error(`could not fetch pdfium.wasm from ${src}: HTTP ${res.status}`);
  return res.arrayBuffer();
}

/** An empty page for one that failed, so one bad page does not end the document. */
function errorPage(err: unknown, pageNumber: number): PdfPage {
  const name = err instanceof Error ? err.name : "Error";
  const message = err instanceof Error ? err.message : String(err);
  return {
    pageNumber,
    lines: [],
    text: "",
    markdown: "",
    blocks: [],
    source: "error",
    note: `${name}: ${message}`,
    rotation: 0,
    skew: 0,
    vertical: false,
    timings: { total_ms: 0 },
  };
}

type OpenOptions = Pick<ConvertPdfOptions, "password" | "pdfium">;

/** Open a PDF; throws when the bytes are not a PDF, are corrupt, or are locked. Close it after use. */
async function openPdf(
  bytes: ArrayBuffer | Uint8Array,
  options: OpenOptions
): Promise<PdfiumDocument> {
  if (!isPdf(bytes)) throw new Error("not a PDF: no %PDF- header in the first 1024 bytes");
  const pdfium = options.pdfium ?? (await (shared ??= loadPdfium()));
  return new PdfiumDocument(
    pdfium,
    bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes),
    options.password
  );
}

/** The number of pages of a PDF; throws as convertPdf does on a file it cannot open. */
export async function countPdfPages(
  bytes: ArrayBuffer | Uint8Array,
  options: OpenOptions = {}
): Promise<number> {
  const doc = await openPdf(bytes, options);
  try {
    return doc.pageCount;
  } finally {
    doc.close();
  }
}

/** A `pages` list or `maxPages` that does not fit the PDF: the caller's input, not a failure reading it. */
export class PageSelectionError extends RangeError {
  public override readonly name = "PageSelectionError";
}

/**
 * The 1-based page numbers to read, in order. Throws PageSelectionError on a
 * list that does not name pages of the PDF once each, or a maxPages that is
 * not a whole number from 0.
 */
function pageNumbers(
  pages: readonly number[] | undefined,
  maxPages: number | undefined,
  count: number
): number[] {
  if (maxPages !== undefined && !(Number.isInteger(maxPages) && maxPages >= 0))
    throw new PageSelectionError(`maxPages must be a whole number from 0, got ${maxPages}`);
  const bad = pages?.find((n) => !Number.isInteger(n) || n < 1 || n > count);
  if (bad !== undefined)
    throw new PageSelectionError(`pages must be whole numbers from 1 to ${count}, got ${bad}`);
  // A split that lists a page twice would repeat it in the merged document.
  const seen = new Set<number>();
  const twice = pages?.find((n) => {
    if (seen.has(n)) return true;
    seen.add(n);
    return false;
  });
  if (twice !== undefined) throw new PageSelectionError(`pages lists page ${twice} more than once`);
  const all = pages ?? Array.from({ length: count }, (_, i) => i + 1);
  return maxPages ? all.slice(0, maxPages) : [...all];
}

/**
 * The pages of a PDF: every page in order, or the `pages` listed. A page that
 * fails comes back with `source: "error"` and the reason in `note`; a file
 * that cannot be opened (not a PDF, corrupt, or locked) throws, and a `pages`
 * list that does not fit the PDF or a bad `maxPages` throws PageSelectionError.
 */
export async function convertPdf(
  service: { readonly pipeline: IndraPipeline },
  bytes: ArrayBuffer | Uint8Array,
  options: ConvertPdfOptions = {}
): Promise<PdfPage[]> {
  const doc = await openPdf(bytes, options);
  try {
    const pages: PdfPage[] = [];
    for (const pageNumber of pageNumbers(options.pages, options.maxPages, doc.pageCount)) {
      try {
        const page = doc.page(pageNumber - 1);
        try {
          pages.push({ pageNumber, ...(await pdfPage(service.pipeline, page, options)) });
        } finally {
          page.close();
        }
      } catch (err) {
        pages.push(errorPage(err, pageNumber));
      }
    }
    return pages;
  } finally {
    doc.close();
  }
}
