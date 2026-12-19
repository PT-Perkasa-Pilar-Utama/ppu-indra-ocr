# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- **Tooling moved to Bun 1.5.0.** `bun check`, `bun lint` and `bun fmt` replace
  `tsc --noEmit`, oxlint and oxfmt in the scripts and the commit hook, with the
  same rules and format options. The published `.d.ts` files still come from
  `tsc`. CI and the serve images pin Bun 1.5.0.

## [0.3.2] - 2026-12-11

### Added

- `convert(image, { detLongSide })`: the long side the detector reads the
  page at, for one call (#35). Dense print whose lines merge into one box at
  the default 1024 px can read better larger. The turn checks detect at the
  same side. Callers no longer need to change `pipeline.longSide`, which
  concurrent `convert()` calls share. `IndraPipeline.page`, `detect` and
  `pageTurns` take the side as an argument, and `detect` throws a
  `RangeError` on a side that is not a whole number above 0.

### Changed

- Docs: `page.rotation` names its direction. It is how far the page as given
  is turned counter-clockwise (a quarter turn clockwise gives 270), the
  opposite of ppu-paddle-ocr's `rotation`.

### Security

- `bun.lock`: `protobufjs` 7.6.5 -> 7.6.6 (GHSA-85hq-9rm8-3w8q,
  GHSA-vr58-973w-rrxh), pulled in by `onnxruntime-web`. Only this repo's
  lockfile changes: `onnxruntime-web` asks for `^7.2.4`, so an install
  resolves 7.6.6 on its own.

## [0.3.1] - 2026-12-08

### Added

- `convertPdf` option `pages`: the page numbers to read, from 1, in the
  order given. Other pages are not rendered, so several processes can share
  one PDF. `maxPages` limits the list. A number outside the PDF or a page
  listed twice throws (#31).
- `countPdfPages(bytes, { password, pdfium })` in `ppu-indra-ocr/pdf`.
- Every page `convertPdf` returns carries `pageNumber`, its PDF page number
  from 1 (type `PdfPage`), so `convert --format json` prints it for PDF pages.
  A `pages` list or `maxPages` that does not fit the PDF throws
  `PageSelectionError`.
- CLI flag `--pages 3,1`: read only these PDF pages.
- `apps/serve`: `POST /v1/ocr` takes `pages` (a JSON array, or a form field
  `3,1`), returns `pageNumber` on PDF pages, and answers a list that does not
  fit the PDF with a `400`.

### Changed

- `convertPdf` throws on a `maxPages` that is not a whole number from 0. A
  negative value read no page before, and a fraction was rounded up.

## [0.3.0] - 2026-11-25

Indra OCR 1.2: new models (Hugging Face tag v1.2.0) and the default code path
of `indra-ocr` 1.2.0. **The v1.2 weights' license lowers the revenue and
funding limits in Attachment A 2(a) and 2(b) from USD 20,000,000 to USD
5,000,000**; clause 2(c) is unchanged. See LICENSE-STATUS.md.

### Added

- Model preset `v1.2` (Indra OCR 1.2, commit `a04fa10`), now the default.
  `v1.1` and `v3.1` stay; one pipeline runs all three, and a stage whose
  model a preset lacks stays off. The CLI takes `--model v1.2|v1.1|v3.1`;
  `apps/serve` takes `MODEL=v1.2`.
- Handwriting (v1.2): `hw.onnx` classifies each main-script line as printed
  or handwritten, and `rec_hw.onnx` reads the handwritten ones. It loads on
  the first such line.
- Table structure (v1.2): `tsr_rel.onnx`, with `tsr_split.onnx` and
  `tsr_refine.onnx`, reads which words of a Table block share a cell, a row
  or a column, and writes the table's HTML; a false-table check
  (`table_verify.json`) relabels charts and prose the layout took for
  tables. The table models load on the first table.
- Math (v1.2): a learned read gate, a learned accept head that also weighs
  whether a line sits in a table, prose that keeps the recognizer's accents
  and letters of other scripts around a formula, inline formulas in lines
  the decoder does not read whole (`math_span_img.onnx`), and the per-layer
  decoder step `math_dec_step_kv.onnx`. Decoding stops early on a LaTeX
  command outside `$...$`, and finished lines leave the decoding batch.
- Turn checks: a half turn, and a page `orient.onnx` is unsure of but sees as
  likely sideways, are settled by reading up to eight of the longest lines
  each way.
- Tiled detection for pages over 4096 px whose lines stay under 9 px after
  the adaptive pass (plans, posters).
- Text-layer check by forced CTC alignment: the start of up to six layer
  lines is read from the page image, and a logistic page score over how
  much less likely each recognizer finds the layer's text decides whether
  OCR reads the page. It replaces the 0.2.1 script check and also catches
  broken ToUnicode maps. Runs with bad codes in an otherwise sound layer are
  read from pixels, and digits a symbol font stores for a minus or a
  plus-minus are checked against the page (`symbolDigitBoxes`).
- `--no-math` in the CLI.

### Changed

- **Math is on by default in Node and Bun** (upstream 1.2.0 turns it on);
  it stays off on the web and React Native. `math: false` or `--no-math`
  skips the math models (about 25 MB on v1.2). `--math` is still accepted.
  `IndraOcrService.downloadModels()` fetches the math models unless
  `math: false`. `apps/serve` defaults to `MATH=true`.
- The order model of v1.2 reads a thumbnail of each line.
- Lines a recognizer with a `logits` output reads (all v1.2 recognizers)
  get their confidence and beam-search inputs from the logits; the
  right-to-left recognizer of v1.2 reads lines widened 1.5 times.
- The skew search's coarse pass runs on a thumbnail of 3/16 of the side.
- A text-layer pixel counts as ink below gray 224 (was 160): a thin glyph
  at the 72 dpi check render is anti-aliased gray.
- The `onnxruntime-react-native` peer floor is 1.24.1: v1.2 reads model
  input shapes (the order model's thumbnails, the table model's features),
  which earlier releases do not report. A runtime without input metadata
  (also the WebGL backend of `onnxruntime-web`) now fails with an error that
  says so.
- `service.pipeline.assemble(gray, boxes, rec, t, vertical, fromLayer)`
  takes the page image instead of its width and height. `pipeline.boxGroups`
  is gone (the text-layer check no longer uses it). `ImageOps` gains
  `resizeFloat`.
- The v1.1 and v3.1 presets run the 1.2 pipeline too, so their output can
  change where the 1.2 code changed (turn checks, skew, text-layer check,
  math accept rules).

### Not ported

- Upstream's opt-in options `words`, `math_spans`, `math_rescore`,
  `rot_gate` and `orient_min`, the `rotation` argument of `convert`, the
  native C++ kernels and the CUDA session settings. See
  docs/decisions/2026-11-25-indra-ocr-1.2.md.

## [0.2.2] - 2026-11-17

### Changed

- Skew estimation no longer warps the thumbnail when it scores 0 degrees
  (or a float error away from 0, as the 0.1 degree pass gives). Up to two
  of its warps per page are skipped; the angles it returns are unchanged.
- `ppu-ocv` floor raised from 4.0.0 to 4.0.1, which frees OpenCV.js memory
  that 4.0.0 leaked in contour, morphology and deskew helpers and when an
  OpenCV call throws. This library calls none of those helpers, so its
  output is unchanged; the floor keeps installs that also use them on the
  fixed release.

### Security

- `apps/serve`: `hono` 4.13.13 -> 4.13.19 (GHSA-3gg2-335m-rxc6,
  GHSA-46wx-v44x-9hh2, GHSA-4h7h-rv7c-7m2v, GHSA-4m76-xfj5-7975 and
  GHSA-h7mg-cq63-vhpq, all fixed in 4.13.16). The library itself does not
  depend on `hono`.

## [0.2.1] - 2026-10-20

### Fixed

- PDFs with a legacy-font text layer (Kruti Dev and DevLys for Hindi, Bijoy
  for Bangla) read as Latin garbage: the layer stores Latin codes while the
  page shows another script. Before trusting a layer in `auto` mode, the
  script model now checks up to six of its lines against their images, and
  when almost none agree, OCR reads the page (note "text layer does not
  match the page"). Upstream `indra-ocr` 1.1.2; same models. Upstream measures
  about 5 ms more per text-layer page.

## [0.2.0] - 2026-10-20

Indra OCR 1.1: new models and the inference code of `indra-ocr` 1.1.1.
Datalab's weights license is the same file as in 1.0.

### Added

- Model presets: `model: "v1.1"` (Indra OCR 1.1, Hugging Face tag v1.1.0,
  the default) and `model: "v3.1"` (the 1.0 weights, tag v3.1). Both run on
  the 1.1 pipeline. `MODEL_PRESETS`, `DEFAULT_PRESET`, `presetFiles()` and
  `defaultModelUrl(role, preset)` describe them; the CLI takes
  `--model v1.1|v3.1`.
- Script groups: recognizers for CJK (`recCjk`), right-to-left scripts
  (`recRtl`: Arabic, Persian, Urdu, Pashto, Hebrew) and other scripts
  (`recWorld`: Indic, Thai, Lao, Khmer, Myanmar, Sinhala, Georgian,
  Armenian, Ethiopic). A line the script model is unsure of is read by the
  main recognizer too, and the more confident reading wins. Each recognizer
  loads on the first line routed to it.
- Language models: `lm` (default on in Node and Bun, off on web and React
  Native) re-reads unsure lines with a CTC beam search scored by an n-gram
  model (`lm.npz`, `lm_cjk.npz`, `lm_world.npz`, read without a new
  dependency). Each loads on the first unsure line. The CLI takes `--no-lm`.
- Right-to-left text comes out in logical order, and a right-to-left page
  reads its right column first.
- Vertical writing: a page set in vertical columns is read turned, columns
  as lines, with `page.vertical` set. `orient()` returns 4 for it, and
  `straighten(image, 4)` and `recognize(image, boxes, true)` read it by hand.
- Light text on a dark ground (banners, dark table heads) reads.
- PDF text layers: a table set sideways and a page turned by its `/Rotate`
  read upright, vertical writing reads in column order, sideways labels
  become their own lines, and right-to-left letters stored in visual order
  send the page to OCR. Characters above U+FFFF read as one character.
- `models/v1.1/`: an unmodified mirror of the 1.1 files, used by
  `PPU_INDRA_OCR_MODEL_MIRROR`.

### Changed

- **Breaking:** the default models are Indra OCR 1.1. `MODEL_REVISION` and
  `MODEL_BASE_URL` name the v1.1 preset. Pass `model: "v3.1"` for the 1.0
  weights.
- Deskew covers tilts up to 45 degrees (was 5), measured on a page preview
  before orientation. On the 8 degree test page, 0.1.2 found 4.5 degrees and
  read "1 am slightly tiltod hehe"; the 1.0 weights now read it exactly.
- Lone list markers join their item, and lines of dot leaders or fill-in
  rules are dropped (upstream `tidy_lines`).
- The order model counts a CJK character as two letters wide and knows CJK
  sentence ends.
- `IndraOcrService.downloadModels()` takes `model` and `lm` and fetches
  every file the preset can load. `ppu-indra-ocr models` lists the presets.
- `initialize()` loads about 9 MB on v1.1: the script recognizers and the
  language models load later, when a page needs them. That can be the first
  page: on the test receipt one line goes to the right-to-left recognizer
  and one through the language model, about 20 MB in the middle of
  `convert()`. Run `downloadModels()` first to avoid it.
- Pages take 50 to 180 ms longer than in 0.1.2 (Apple M1): the skew search
  covers 45 degrees, and the main recognizer reads a window three lines
  tall. The canvas-native warp now writes bytes directly to keep that down.
- Playground: a model set select and a language models switch.
- Playground: PDF pages render with their line boxes and layout blocks, like
  images (they showed text output only), and page 1 shows as soon as a PDF
  loads. The page view zooms (buttons, or Ctrl/Cmd + wheel and trackpad
  pinch) and pans by dragging when zoomed.

### Removed

- **Breaking:** `pdfOrder` and `--model-order`. Upstream 1.1 removed the
  PDF content order: the order model orders text-layer lines too.

## [0.1.2] - 2026-10-17

### Changed

- The playground now has the ppu-paddle-ocr playground's design and
  workflow: drag and drop, sample files, a model download progress bar with
  an in-browser model cache, mobile views, a retry card, and a settings
  sidebar. Indra additions: pipeline and PDF settings, layout block overlays
  with a legend, Markdown, Text, Lines, Blocks and JSON tabs, per-stage
  timings, a page pager for PDFs, and a license bar.

### Fixed

- The standalone CLI binaries could not read PDFs: `pdfium.wasm` was not
  embedded. It is now, and the binary smoke test converts a PDF.
- The Linux and macOS binary archives extracted a file without the
  executable bit, so `./ppu-indra-ocr-<target>` failed with "permission
  denied". The release job now restores the bit before packing. For 0.1.1,
  run `chmod +x` on the extracted binary.

### Security

- `apps/serve`: `adm-zip` 0.6.0 -> 0.6.1 (seven advisories, among them
  GHSA-vwc7-r8mq-g2x9 and GHSA-j5f4-cc29-5x44) and `nanoid` 5.1.11 -> 5.1.16
  (GHSA-28wg-ghj8-5hjv), both transitive. The CI dependency scan now reads the
  serve lockfile too; it read only the root one.

## [0.1.1] - 2026-10-17

### Fixed

- The npm upload of 0.1.0 was published from the repository root instead of
  the built package: it could not be imported and it contained the model
  weights. It is unpublished. 0.1.1 is the first working npm release; its
  code is the same as the 0.1.0 tag.

## [0.1.0] - 2026-10-17

First release: a TypeScript port of [Indra OCR](https://github.com/datalab-to/indra)
by Datalab, built on the ppu-paddle-ocr library scaffold.

### Added

- `IndraOcrService` for Node.js and Bun (`ppu-indra-ocr`), browsers
  (`ppu-indra-ocr/web`) and React Native (`ppu-indra-ocr/mobile`).
  `convert(image)` returns a `Page`: markdown, text, line boxes, layout
  blocks, rotation, skew and stage timings.
- Each stage as a method: `orient`, `straighten`, `detect`, `recognize`,
  `order`, `readMath` and `toGray`. `toMarkdown`, `joinLines` and
  `orderXYCut` as plain functions.
- `convertBatch` and `convertStream`, one page in flight by default, with
  `settle`, `signal` and `onProgress`.
- Math lines as inline LaTeX with `math: true`.
- PDF input through pdfium WebAssembly (`ppu-indra-ocr/pdf`): the text layer
  where it passes the checks, OCR elsewhere. `isPdf` from every entry.
- The `opencv` engine (matches the Python reference) and the
  `canvas-native` engine (no OpenCV, within token-F1 0.98).
- One-shot `ocr()` and `detect()`.
- Models from Datalab's Hugging Face repository pinned to commit `d7c839c`
  (tag v3.1), cached in `~/.cache/ppu-indra-ocr`, with an opt-in GitHub
  mirror (`PPU_INDRA_OCR_MODEL_MIRROR=1`). `models` reads files from paths,
  URLs or bytes.
- CLI: `convert`, `detect`, `download-models`, `clear-cache`, `models`.
- `apps/serve`: a REST server for images and PDFs with batch, stream and
  async endpoints.
- A small browser playground: images and PDFs to markdown, line boxes and
  layout blocks, with an engine switch.
- Parity tests against stage goldens from the Python `indra-ocr` 0.3.1.

### Known limits

- The web entry has automated tests only in Bun with a canvas polyfill; the
  playground was checked by hand in headless Chromium. The mobile entry is
  type-checked and has not run on a device.
- Not ported: two Python code paths the reference never runs (the table
  header heads and `balance_math`).
- The model weights are under Datalab's modified OpenRAIL-M license, not
  Apache-2.0. `LICENSE-STATUS.md` explains the terms, records our
  unanswered 2026-10-14 request to Datalab, and lists what may change.
