# LensFind

[![Verify LensFind](https://github.com/sashwattrital01-lgtm/lensfind/actions/workflows/ci.yml/badge.svg)](https://github.com/sashwattrital01-lgtm/lensfind/actions/workflows/ci.yml)

**Which works look alike, and does color alone explain the match?** LensFind ranks objects from [The Metropolitan Museum of Art Open Access collection](https://www.metmuseum.org/hubs/open-access). Start with a reference, compare three retrieval methods and open a result to inspect the scores, palette and original catalog entry.

On 42 held-out queries, a pretrained visual embedding achieved **0.8921 mean average precision** against a gallery of 102 works. The color-only baseline reached **0.4148**. Relevance means membership in the same one of six curated categories. This small benchmark cannot establish performance on arbitrary uploads or aesthetic preferences.

![LensFind desktop dashboard showing the default analysis](docs/desktop.png)

[Phone layout](docs/phone.png) · [Methods and source contract](CONTEXT.md) · [Architecture](ARCHITECTURE.md)

## Run the interactive dashboard

Use Python 3.11, uv and Node.js 24 or newer. Run these commands from a terminal.

```sh
git clone https://github.com/sashwattrital01-lgtm/lensfind.git
cd lensfind
uv sync --frozen --python 3.11
npm ci --ignore-scripts
npm run build
uv run --frozen uvicorn serve:app --host 127.0.0.1 --port 8000
```

Open [the dashboard](http://127.0.0.1:8000) or [the API reference](http://127.0.0.1:8000/docs). The dashboard and API share one origin. This is a local app with a public source repository. No hosted demo is configured.

**Search** accepts any of the 42 held-out references or a JPEG, PNG or WebP up to 5 MiB. The local API receives uploads in memory again when settings change. Uploaded images and filenames are excluded from exports. **Collection** lets you inspect the two sets and **Evaluation** compares the methods and random ranking. The combined app serves the dashboard at `/` and the service description at `/service`.

Retrieval compares unit-length vectors by dot product, ranks the candidates by decreasing similarity and returns the first K. Each query has 17 same-category candidates. This sets the maximum possible Recall@5 at 5/17. Mean average precision averages precision at the ranks of relevant results and then across queries.

Each object links to the museum's record. See [attribution](data/gallery/attribution.csv) and the [model and software notices](THIRD_PARTY_NOTICES.md).

### Docker

```sh
docker build -t lensfind .
docker run --rm -p 127.0.0.1:8000:8000 lensfind
```

## Data flow

```mermaid
flowchart LR
  M[Met Open Access objects] --> C[CC0 subset and attribution]
  C --> E[MobileNet and two color descriptors]
  E --> D[Normalized gallery vectors]
  Q[Held-out reference or local upload] --> S[Exact cosine search]
  D --> S
  S --> A
  E --> B[Held-out evaluation]
  B --> A
  A[FastAPI] --> U[React and TypeScript]
  U --> X[CSV and PDF]
```

## Verification

After building the dashboard, run the offline analysis tests and the browser suite. The first Playwright install downloads Chromium.

```sh
uv run --frozen ruff check src tests serve.py
uv run --frozen pytest -v
npx playwright install chromium
npm test
```

GitHub Actions repeats the application checks and launches a separate Docker build to verify the production page, health endpoint and a real result.

## Analytical service

Offline content-based image retrieval over a curated, visually verified **CC0 1.0** collection of 144 nonfigurative objects from **The Metropolitan Museum of Art Open Access** (`6` classes × `24` objects: `ceramics`, `botanical`, `landscape`, `textiles`, `timepieces`, `instruments`).

Compares a compact pretrained `MobileNetV3-Large` ONNX FP16 visual embedding (`960-d`, `5.69 MiB`, see [model notices](THIRD_PARTY_NOTICES.md)) against a spatial color + Sobel gradient descriptor (`448-d`), a global HSV+RGB color histogram baseline (`256-d`), and an exact analytical random baseline on a strictly disjoint split (`102` searchable gallery / `42` held-out queries).

## Headline Results (`run_id=lf-e54226945136`)

| Model | Dim | mAP | Recall@5 (max `0.2941`) | Recall@10 (max `0.5882`) | Hit@1 | Hit@5 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `neural` (`MobileNetV3-Large` FP16 ONNX) | 960 | **0.8921** | **0.2801** | **0.5392** | **1.0000** | **1.0000** | **1.0000** |
| `color_texture` | 448 | 0.4841 | 0.1919 | 0.3221 | 0.6905 | 0.9762 | 0.8083 |
| `color_hist` | 256 | 0.4148 | 0.1499 | 0.2605 | 0.6667 | 0.8810 | 0.7673 |
| `random_expected` | 0 | 0.2014 | 0.0490 | 0.0980 | 0.1667 | 0.6062 | 0.3610 |

5-fold stratified CV confirms stability: `neural mAP = 0.8812 ± 0.0325` (`Hit@1 = 0.9700 ± 0.0341`) vs `color_hist mAP = 0.4058 ± 0.0263`.

## Quickstart (100% Offline)

Requires Python 3.11 and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync --frozen
uv run --offline lensfind verify
uv run --offline pytest -v
uv run --offline ruff check .
uv run --offline uvicorn lensfind.service:app --host 127.0.0.1 --port 8000
```

Interactive OpenAPI schema is served at `http://127.0.0.1:8000/docs`.

## Documentation

- [CONTEXT.md](CONTEXT.md) — Sources, licenses, run identity, cohort, full evaluation tables, API contract, examples, limitations, and handoff.
- [ARCHITECTURE.md](ARCHITECTURE.md) — Data flow, module layout, SHA-256 integrity chain, failure behavior, upload safety, and test gates.
- [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) — CC0 dataset and model/library licenses.
