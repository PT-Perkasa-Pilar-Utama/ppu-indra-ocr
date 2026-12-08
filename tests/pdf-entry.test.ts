import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { readFileSync } from "fs";
import { join } from "path";

import type { WrappedPdfiumModule } from "@embedpdf/pdfium";

import { IndraOcrService } from "../src/index.js";
import type { IndraPipeline } from "../src/indra/pipeline.js";
import { item } from "../src/indra/util.js";
import { convertPdf, countPdfPages, isPdf, loadPdfium } from "../src/pdf/index.js";
import { loadCase, testModelSources } from "./indra/golden.js";

const PAGES = join(import.meta.dir, "fixtures", "pages");
const pdf = (name: string): Uint8Array => readFileSync(join(PAGES, name));

let service: IndraOcrService;

beforeAll(async () => {
  service = new IndraOcrService({ models: testModelSources() });
  await service.initialize();
});

afterAll(async () => {
  await service.destroy();
});

describe("convertPdf", () => {
  test("reads a digital PDF's text layer", async () => {
    const pages = await convertPdf(service, pdf("digital.pdf"));
    expect(pages.length).toBe(1);
    const want = item(loadCase("digital.auto").pages, 0);
    expect(item(pages, 0).source).toBe("text");
    expect(item(pages, 0).markdown).toBe(want.markdown);
  });

  test("OCRs a scanned PDF, with a shared pdfium module", async () => {
    const pdfium = await loadPdfium();
    const pages = await convertPdf(service, new Uint8Array(pdf("scanned.pdf")).buffer, {
      pdfium,
      maxPages: 1,
    });
    expect(item(pages, 0).note).toBe(item(loadCase("scanned.auto").pages, 0).note);
  });

  test("opens an encrypted PDF only with its password", async () => {
    await expect(convertPdf(service, pdf("locked.pdf"))).rejects.toThrow("password-protected");
    const pages = await convertPdf(service, pdf("locked.pdf"), { password: "secret" });
    expect(item(pages, 0).text).toContain("locked with a password");
  });

  test("throws on bytes that are not a PDF, or a broken one", async () => {
    expect(isPdf(readFileSync(join(PAGES, "table.png")))).toBe(false);
    await expect(convertPdf(service, readFileSync(join(PAGES, "table.png")))).rejects.toThrow(
      "not a PDF"
    );
    await expect(convertPdf(service, new TextEncoder().encode("%PDF-1.7 broken"))).rejects.toThrow(
      "cannot open the PDF"
    );
  });

  test("a page that fails comes back as an error page", async () => {
    const failing = new Proxy(
      {},
      {
        get: (): never => {
          throw new Error("pipeline down");
        },
      }
    );
    // SAFETY: a stand-in whose every member throws, to reach the per-page catch.
    const pages = await convertPdf({ pipeline: failing as IndraPipeline }, pdf("digital.pdf"));
    expect(item(pages, 0).source).toBe("error");
    expect(item(pages, 0).note).toBe("Error: pipeline down");
    expect(item(pages, 0).pageNumber).toBe(1);
  });
});

describe("convertPdf with a page list", () => {
  const three = pdf("three-pages.pdf");
  const texts = (pages: { text: string }[]): string[] => pages.map((p) => p.text.trim());

  /** The real pdfium module, with FPDF_LoadPage recording the pages it loads. */
  async function recording(): Promise<{ pdfium: WrappedPdfiumModule; loaded: number[] }> {
    const real = await loadPdfium();
    const loaded: number[] = [];
    const pdfium: WrappedPdfiumModule = {
      ...real,
      FPDF_LoadPage: (doc, index) => {
        loaded.push(index);
        return real.FPDF_LoadPage(doc, index);
      },
    };
    return { pdfium, loaded };
  }

  test("countPdfPages counts the pages", async () => {
    expect(await countPdfPages(three)).toBe(3);
  });

  test("renders only the listed pages, in the order given, with their numbers", async () => {
    const { pdfium, loaded } = await recording();
    const pages = await convertPdf(service, three, { pages: [3, 1], mode: "text", pdfium });
    expect(loaded).toEqual([2, 0]);
    expect(pages.map((p) => p.pageNumber)).toEqual([3, 1]);
    expect(texts(pages)).toEqual([
      "This is page three of the survey.",
      "This is page one of the survey.",
    ]);
  });

  test("every page carries its number without a list, and maxPages limits a list", async () => {
    const all = await convertPdf(service, three, { mode: "text" });
    expect(all.map((p) => p.pageNumber)).toEqual([1, 2, 3]);
    const capped = await convertPdf(service, three, { pages: [2, 3], maxPages: 1, mode: "text" });
    expect(capped.map((p) => p.pageNumber)).toEqual([2]);
    expect(await convertPdf(service, three, { pages: [] })).toEqual([]);
  });

  test("a list that does not fit the PDF, or a bad maxPages, throws before any page is read", async () => {
    const { pdfium, loaded } = await recording();
    await expect(convertPdf(service, three, { pages: [1, 4], pdfium })).rejects.toThrow(
      "pages must be whole numbers from 1 to 3, got 4"
    );
    await expect(convertPdf(service, three, { pages: [1.5], pdfium })).rejects.toThrow("got 1.5");
    await expect(convertPdf(service, three, { pages: [2, 2], pdfium })).rejects.toThrow(
      "pages lists page 2 more than once"
    );
    await expect(convertPdf(service, three, { maxPages: -1, pdfium })).rejects.toThrow(
      "maxPages must be a whole number from 0, got -1"
    );
    expect(loaded).toEqual([]);
  });
});
