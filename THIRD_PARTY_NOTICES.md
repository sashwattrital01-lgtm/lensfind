# Third-Party Notices

## Curated Gallery Images and Metadata

- **Source:** The Metropolitan Museum of Art Open Access Collection API (`https://collectionapi.metmuseum.org/public/collection`)
- **License:** Creative Commons Zero 1.0 Universal (CC0 1.0) Public Domain Dedication
- **License URL:** https://creativecommons.org/publicdomain/zero/1.0/
- **Verification:** Every curated object included in `data/gallery/manifest.json` was verified to have `isPublicDomain: true` in the Met API response. Although CC0 waives legal attribution requirements, full object-level attribution, credit lines, and canonical `objectURL` links are retained in `data/gallery/manifest.json` and `data/gallery/attribution.csv`.

## Pretrained Visual Embedding Backbone

- **Model:** torchvision `MobileNetV3-Large` (`MobileNet_V3_Large_Weights.IMAGENET1K_V2`), convolutional feature trunk up to global average pooling (`960`-d embedding; classification head removed).
- **Source:** PyTorch `torchvision` (`https://github.com/pytorch/vision`)
- **Software license** — [BSD 3-Clause](TORCHVISION-LICENSE.txt). See the [pretrained model notice](https://docs.pytorch.org/vision/stable/models.html) for possible separate terms for pretrained weights and training data. Check suitability for your use. The Met's CC0 dedication applies to the selected collection objects.
- **License URL:** https://github.com/pytorch/vision/blob/main/LICENSE
- **Distribution:** Exported once to ONNX (`artifacts/models/mobilenet_v3_large_emb_fp16.onnx`) with FP32 I/O and FP16 internal weights; SHA-256 and preprocessing details are recorded in `artifacts/models/model_card.json`.

## Core Python Dependencies

- `fastapi` (MIT), `pydantic` (MIT), `uvicorn` (BSD-3-Clause), `numpy` (BSD-3-Clause), `pillow` (MIT-CMU), `onnxruntime` (MIT), `python-multipart` (Apache-2.0), `requests` (Apache-2.0). Exact locked versions are recorded in `uv.lock`.
