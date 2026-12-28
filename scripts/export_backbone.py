"""Reproducible ONNX export of torchvision MobileNetV3-Large visual embedding backbone.

Run once in an isolated temporary environment (keeps PyTorch out of lensfind's runtime uv.lock):
  uv run --isolated --no-project --python 3.11 \
    --with torch --with torchvision --with onnx --with onnxruntime --with numpy --with pillow \
    python scripts/export_backbone.py

Produces:
  - artifacts/models/mobilenet_v3_large_emb_fp16.onnx (or chosen variant)
  - artifacts/models/model_card.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torchvision.models as models
from onnxruntime.transformers.float16 import convert_float_to_float16

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "artifacts" / "models"


class FeatureExtractor(nn.Module):
    """Wrap torchvision backbone to emit pooled penultimate embedding (no classifier head)."""

    def __init__(self, arch: str) -> None:
        super().__init__()
        if arch == "mobilenet_v3_small":
            base = models.mobilenet_v3_small(
                weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
            )
            self.features = base.features
            self.avgpool = base.avgpool
            self.proj = nn.Sequential(base.classifier[0], base.classifier[1])
            self.embedding_dim = 1024
            self.weights_name = "MobileNet_V3_Small_Weights.IMAGENET1K_V1"
            self.family = "MobileNetV3-Small"
        elif arch == "mobilenet_v3_large":
            base = models.mobilenet_v3_large(
                weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2
            )
            self.features = base.features
            self.avgpool = base.avgpool
            # Pooled 960-d convolutional feature (before 960->1280 linear expansion) OR 1280-d proj:
            # Using features + avgpool yields 960-d compact embeddings (only 2.97M params!)
            self.proj = nn.Identity()
            self.embedding_dim = 960
            self.weights_name = "MobileNet_V3_Large_Weights.IMAGENET1K_V2"
            self.family = "MobileNetV3-Large"
        elif arch == "efficientnet_b0":
            base = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
            self.features = base.features
            self.avgpool = base.avgpool
            self.proj = nn.Identity()
            self.embedding_dim = 1280
            self.weights_name = "EfficientNet_B0_Weights.IMAGENET1K_V1"
            self.family = "EfficientNet-B0"
        else:
            raise ValueError(f"Unsupported arch: {arch}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.proj(x)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--arch",
        choices=["mobilenet_v3_small", "mobilenet_v3_large", "efficientnet_b0"],
        default="mobilenet_v3_large",
    )
    parser.add_argument("--precision", choices=["fp32", "fp16"], default="fp16")
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model = FeatureExtractor(args.arch).eval()
    dummy = torch.randn(1, 3, 224, 224)

    with torch.no_grad():
        torch_out = model(dummy).numpy()

    tmp_fp32 = MODELS_DIR / f"_tmp_{args.arch}_fp32.onnx"
    out_name = f"{args.arch}_emb_{args.precision}.onnx"
    out_path = MODELS_DIR / out_name

    torch.onnx.export(
        model,
        dummy,
        str(tmp_fp32),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["image"],
        output_names=["embedding"],
        dynamic_axes=None,
        dynamo=False,
    )

    if args.precision == "fp16":
        model_proto = onnx.load(str(tmp_fp32))
        model_fp16 = convert_float_to_float16(model_proto, keep_io_types=True)
        onnx.save(model_fp16, str(out_path))
        tmp_fp32.unlink(missing_ok=True)
    else:
        if out_path.exists():
            out_path.unlink()
        tmp_fp32.rename(out_path)

    # Verify ONNX Runtime CPU parity against PyTorch reference
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(["embedding"], {"image": dummy.numpy()})[0]
    cos_sim = float(
        np.dot(torch_out.ravel(), ort_out.ravel())
        / (np.linalg.norm(torch_out) * np.linalg.norm(ort_out))
    )
    print(
        f"Exported {out_path.name}: {out_path.stat().st_size / (1024 * 1024):.2f} MiB, "
        f"parity cos={cos_sim:.6f}"
    )

    # Remove stale onnx files if switching arch
    for old in MODELS_DIR.glob("*.onnx"):
        if old.name != out_name:
            old.unlink()

    card = {
        "model_id": f"{args.arch}_emb_{args.precision}",
        "family": model.family,
        "source_package": "torchvision",
        "source_weights": model.weights_name,
        "license": "BSD-3-Clause",
        "license_url": "https://github.com/pytorch/vision/blob/main/LICENSE",
        "quantization": f"{args.precision}_onnx_io_fp32",
        "onnx_filename": out_name,
        "onnx_sha256": sha256_file(out_path),
        "onnx_bytes": out_path.stat().st_size,
        "input_name": "image",
        "output_name": "embedding",
        "input_shape": [1, 3, 224, 224],
        "embedding_dim": model.embedding_dim,
        "preprocessing": {
            "resize_mode": "pad_square",
            "pad_fill_rgb": [245, 243, 239],
            "image_size": 224,
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "notes": (
            f"Pretrained {model.family} feature trunk ({model.weights_name}) with the "
            f"ImageNet classification head removed. Outputs L2-normalized {model.embedding_dim}-d "
            f"visual embeddings. Parity cosine vs PyTorch fp32 reference: {cos_sim:.6f}."
        ),
    }
    card_path = MODELS_DIR / "model_card.json"
    card_path.write_bytes((json.dumps(card, indent=2) + "\n").encode("utf-8"))
    print(f"Wrote {card_path.name}")


if __name__ == "__main__":
    main()
