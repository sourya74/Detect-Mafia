"""Export the trained model to ONNX for edge / IoT devices (no PyTorch needed at runtime).

    python export_onnx.py                  # 384px (default, fast)
    python export_onnx.py --size 320       # faster, weaker on small objects
    python export_onnx.py --size 512 --model models/custom

Output: edge/model_<size>.onnx + edge/labels.json
"""
import argparse
import json
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch
from transformers import AutoModelForObjectDetection

ROOT = Path(__file__).parent


class Wrapper(torch.nn.Module):
    """Only the outputs we need: class scores (sigmoid) and boxes (cx, cy, w, h, normalised)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values):
        out = self.model(pixel_values=pixel_values)
        return out.logits.sigmoid(), out.pred_boxes


def main():
    ap = argparse.ArgumentParser(description="Export a trained model to ONNX")
    ap.add_argument("--model", default=str(ROOT / "models" / "custom"), help="model folder")
    ap.add_argument("--size", type=int, default=384, help="square input size in pixels")
    ap.add_argument("--out", default=str(ROOT / "edge"), help="output folder")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = AutoModelForObjectDetection.from_pretrained(args.model, local_files_only=True).eval()
    wrapper = Wrapper(model).eval()
    dummy = torch.rand(1, 3, args.size, args.size)
    onnx_path = out_dir / f"model_{args.size}.onnx"

    print(f"Exporting {args.model} @ {args.size}px -> {onnx_path}")
    with torch.inference_mode():
        torch.onnx.export(wrapper, (dummy,), str(onnx_path), input_names=["pixel_values"],
                          output_names=["scores", "boxes"], opset_version=17, dynamo=False)

    labels = {int(k): v for k, v in model.config.id2label.items()}
    (out_dir / "labels.json").write_text(json.dumps(labels, indent=2, ensure_ascii=False), encoding="utf-8")

    # verify: ONNX vs PyTorch
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        ref_s, ref_b = wrapper(dummy)
    s, b = sess.run(None, {"pixel_values": dummy.numpy()})
    print(f"max diff  scores {np.abs(s - ref_s.numpy()).max():.2e}  boxes {np.abs(b - ref_b.numpy()).max():.2e}")
    print(f"Saved: {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB), labels: {list(labels.values())}")


if __name__ == "__main__":
    main()
