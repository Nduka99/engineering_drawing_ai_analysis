# Engineering Drawing Intelligence

Reads a mechanical engineering drawing (PDF) into the requirements a quotation needs: title-block
fields, dimensions with their tolerances, geometric tolerance frames, threads, materials and the
numbered notes. Every value is tied to the place on the sheet where it is printed and checked
there in code, and each one comes with a crop of the drawing as its evidence. A person confirms
every item before anything is used.

Try it on a synthetic drawing at https://drawing-reader.nduka-nwagbo.workers.dev.

## What it reads, and what it does not

- **Proven: drawings whose text is selectable.** The reader takes the characters from the PDF's
  text layer, groups them into elements and decides each element's kind with grammars written from
  the drafting standards (ISO 965-1 and FED-STD-H28 threads, ISO 2768 general tolerances,
  ISO 1302 surface texture, ISO 6506/6507 and IS 1586 hardness, the US and UK export control
  lists, DOD-STD-100 revision rules). A value is kept only when the visible characters inside its
  box spell it.
- **Not proven: text drawn as outlines, and scans.** An optical character recognition route
  exists (a text detector, two readers that must agree, and two symbol readers on scans), but it
  missed its recall target on outlined text and gives readings for review only on scans. The web
  service refuses such pages in plain words instead of guessing.
- **Not proven on real drawings.** On the public real drawings below the reader missed its
  targets. Treat every result as a draft for a person to check against the drawing.

## Measured results

Each set was read once, after the reader was frozen, by drawings never opened while it was
built. Precision counts kept items that are right; recall counts the drawing's requirements that
were found. The targets were fixed before the run: precision with a 95% Wilson lower bound of at
least 0.90 and recall of at least 0.80 on synthetic drawings (0.60 on real ones).

| Drawings | Text stored as | Precision | Recall | Verdict |
|---|---|---:|---:|---|
| Synthetic, an unseen layout (20 sheets) | selectable text | 701 / 701 | 584 / 636 | passed |
| Synthetic, the same 20 sheets | outlines | 339 / 359 | 312 / 636 | missed recall |
| Synthetic, the same 20 sheets | scanned image | readings only | readings only | for review |
| Synthetic, a second unseen layout (20 sheets) | selectable text | 770 / 770 | 655 / 707 | reported |
| NIST tolerancing test drawings (3 parts) | mixed | 11 / 20 | 10 / 71 | missed both |
| NASA Goddard sample drawings (13 sheets) | selectable text | 86 / 250 | 79 / 139 | reported |

The evaluation records, answer keys and plans are kept private with the development notes, as
they hold the held-out keys; the figures above are copied from them.

In follow-up separation testing that supplies ground-truth text lines directly to the drafting
rules (no model in the loop), the vector reader returned 0 wrong items and found 13,076 of 13,080
requirements (99.97%) across 400 unseen synthetic sheets across five layouts. On 50 fresh scanned
sheets, skewed-cell levelling, enclosed-flag outline detection and inline symbol reading reached
99.5% recall on ground-truth lines (with 0 misses and 0 wrong items on two layouts), showing that
122 of the 130 remaining misses on those scans come from the OCR text detector rather than the
drafting rules. Evidence cropping also handles rotated PDFs (verified across rotated NIST test
drawings), and the readers now join separated lowercase diameter symbols (`ø`), recognise `JPR`
citations and `PRC-6504` / `PRC-6506` inspection specs, and classify spanning revision-block
headers as sheet text.

In follow-up local model studies using `Qwen4-35B-A3B` (opt-in reasoning support in `llm.py` that
omits server-side grammar constraints during reasoning and validates returned JSON in Python),
extended reasoning broke past the prior non-thinking note-topic ceiling (`42 / 50`, `84.0%`,
missed gate across `Gemma 4 26B-A4B`, `Qwen3.6-35B-A3B`, and `Bonsai 2.5 27B`; `30 / 50` on
`Qwen4-35B-A3B` with reasoning off) to clear the development note-topic gate (`46 / 50`, `92.0%`,
`0` schema failures; `Gemma 4 26B-A4B` with reasoning also reached `46 / 50` but missed one
finish-precision bar) and reached `77 / 83` (`92.8%`, `69 / 72` non-borderline, `32 / 32`
inspection recall and precision, `24 / 24` finish recall, single-labeller key pending independent
second-labeller confirmation) on held-out NASA JSC notes. On the separate local OCR route,
replacing `GLM-OCR` (`99.47%` precision, `95.56%` kept on development strokes) with
`Qwen4-35B-A3B`'s native vision reader paired with `PP-OCRv6` reached `344 / 345` (`99.71%`)
precision and `344 / 349` (`98.57%`) kept on a six-sheet synthetic stroke set (rising to
`348 / 349`, `99.71%` kept with reasoning fallback), and `338 / 339` (`99.71%`, `0` wrong text
kept) on a fresh four-sheet unseen layout, where the opt-in reasoning fallback rescued `22 / 26`
disagreed crops with `0` wrong text kept (`360 / 364` kept, `98.90%`, paired exact McNemar
`p = 4.77e-7`). For scanned geometric tolerance symbols, the primary pixel-and-classifier
(`symbol_net`) agreement pair kept `610 / 647` (`94.3%`) right with `0` wrong on 30 unseen scan
sheets; a `Qwen4-35B-A3B` vision-reasoning fallback was rejected on that fresh test (`6` right,
`2` wrong fallback agreements and `1 / 36` `'O' -> ○` letter-attack false positive), so the scan
symbol path keeps its proven zero-wrong pair. The web service's proven scope remains
selectable-text PDFs with no language model in the loop.

## Run the web service

Needs Python 3.13 with [uv](https://docs.astral.sh/uv/), and Node 24 for the interface.

```sh
uv sync
cd web && npm ci && npx astro build && cd ..
uv run uvicorn drawing_reader.app:app --host 127.0.0.1 --port 8000
```

The pages at http://127.0.0.1:8000 show the worked example and the measured results. A drawing is
read by posting it to the service; an upload page is not part of this release yet.

```sh
curl -F file=@drawing.pdf http://127.0.0.1:8000/api/read
```

The answer is JSON: each page's coverage in plain words, each item with its page, label, printed
text and evidence crop (a PNG data address), and the items grouped by topic for review. The
service reads selectable pages only, needs no model and makes no outbound network call, so it can
run inside a department's own network.

What it guards, each with an attack test in `tests/test_app.py`:

- an upload must declare its length and is refused above 25 MB before it is received;
- only PDFs are read, inside the file limits (50 pages, A0 sheets, 5,000 text objects a page,
  2,000 straight edges a page); malformed and password-protected files are refused in plain words;
- each read runs in its own process under a 90 second budget, one at a time with two waiting;
  further requests are asked to retry;
- nothing is stored, and the log holds each drawing's SHA-256 and the outcome, never its name or
  its text;
- drawing text comes back as data, for the page to show as text; responses carry `nosniff`,
  `frame-ancestors 'none'` and `no-referrer`; there are no API documentation routes, and every
  error answers with the service's own page or a plain message.

Settings: `DRAWING_READER_UI` (the built interface folder, default `web/dist`),
`DRAWING_READER_CATALOGUE` (the export classification catalogue, default the one shipped in the
package) and `DRAWING_READER_INDEX` (a specification index in JSON, optional).

## Read a drawing from the command line

```sh
uv run python scripts/read_drawing.py drawing.pdf --mode selectable --out checklist.json
```

The `ocr` mode needs model files that are not in this repository; `models.json` lists each one
with its source, licence and SHA-256, and the reader checks every file against its pin before
starting it.

## Tests

```sh
uv run python -m pytest
cd web && npx playwright test
```

Tests that need the local model files are skipped when the files are absent.

## Data and licences

- Code: MIT, see `LICENSE`.
- NIST MBE PMI test drawings: US Government work, public domain (17 U.S.C. 105). Acknowledged as
  the source; NIST does not endorse this project.
- NASA Goddard drafting manual X-673-64-1F sample drawings: US Government work.
- Synthetic drawings: made by this repository's generator (`src/drawing_reader/synthetic.py`) and
  marked SYNTHETIC; they show no real part.
- Export classification catalogue (`src/drawing_reader/export-catalogue.json`): the US Commerce
  Control List headings (public domain) and the UK Strategic Export Control Lists' dual-use entry
  numbers, which contain public sector information licensed under the Open Government Licence
  v3.0.
- Interface design based on LatentFolio Free (MIT); fonts Schibsted Grotesk and Newsreader (SIL
  Open Font License), listed in `web/public/licenses.txt`.

## How it was made

Some modules adapt the author's earlier public projects, each named in its module's docstring:
[care-inspection-reader](https://github.com/Nduka99/care-inspection-reader),
[homecare_intelligence](https://github.com/Nduka99/homecare_intelligence),
[nnpc_ai_assistant](https://github.com/Nduka99/nnpc_ai_assistant) and
[lime_green_ai_assistant](https://github.com/Nduka99/lime_green_ai_assistant). Local open models
(PP-OCRv6 for text detection and recognition, GLM-OCR as the second reader) serve only the
unproven OCR route; no model decides a value on the proven route.

## Security

Report a vulnerability privately, as `SECURITY.md` describes.
