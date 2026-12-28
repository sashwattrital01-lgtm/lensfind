# LensFind

Offline content-based image retrieval over a curated, visually verified **CC0 1.0** collection of 144 nonfigurative objects from **The Metropolitan Museum of Art Open Access** (`6` classes × `24` objects: `ceramics`, `botanical`, `landscape`, `textiles`, `timepieces`, `instruments`).

Compares a compact pretrained `MobileNetV3-Large` ONNX FP16 visual embedding (`960-d`, `5.69 MiB`, BSD-3-Clause) against a spatial color + Sobel gradient descriptor (`448-d`), a global HSV+RGB color histogram baseline (`256-d`), and an exact analytical random baseline on a strictly disjoint split (`102` searchable gallery / `42` held-out queries).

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
