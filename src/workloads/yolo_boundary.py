"""Extract a real Conv+BN workload without changing the YOLO model.

Rows are dot products: z[j] = sum(W[j, :] * x[j, :]) + b[j].
They are NOT compatible with the old elementwise-affine runner without a
homomorphic convolution/dot-product adapter. All saved tensors are public
benchmark data, never protocol shares or cryptographic randomness.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCALE = 1 << 12
HALF = 1 << 31


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def quantize(values: np.ndarray) -> np.ndarray:
    """Q12, signed int64 storage of a k=32 integer; reject input overflow."""
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Input contains NaN or infinity")
    scaled = values * SCALE
    absolute = np.abs(scaled)
    whole = np.floor(absolute)
    # Avoid double rounding when abs(scaled) lies immediately below a half.
    rounded = np.copysign(whole + (absolute - whole >= 0.5), scaled)
    if np.any(rounded < -HALF) or np.any(rounded >= HALF):
        raise ValueError("Q12 input is outside signed k=32 range; no silent wrap")
    return rounded.astype(np.int64)


def round_divide(values: np.ndarray, divisor: int) -> np.ndarray:
    """Exact integer nearest rounding, ties away from zero."""
    if divisor <= 0:
        raise ValueError("divisor must be positive")
    # Object integers avoid abs(INT64_MIN) and intermediate overflow.
    a = np.asarray(values, dtype=object)
    result = np.where(a < 0, -1, 1) * ((2 * np.abs(a) + divisor) // (2 * divisor))
    if any(v < -(1 << 63) or v >= (1 << 63) for v in result.flat):
        raise OverflowError("Reference output does not fit int64")
    return np.asarray(result, dtype=np.int64)


def fixed_affine(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact Q24 accumulation, bias alignment, then one Q12 rounding."""
    if x.shape != w.shape or x.ndim != 2 or b.shape != (len(x),):
        raise ValueError("Expected x,W:[d,K] and b:[d]")
    accum = (x.astype(object) * w.astype(object)).sum(axis=1) + b.astype(object) * SCALE
    return round_divide(accum, SCALE)


def fold_batch_norm(conv, bn):
    """Fuse copied values in float64; never call model.fuse() or mutate weights."""
    import torch

    w = conv.weight.detach().cpu().double()
    b = (conv.bias.detach().cpu().double() if conv.bias is not None
         else torch.zeros(conv.out_channels, dtype=torch.float64))
    if bn is None:
        return w, b
    if not bn.track_running_stats or bn.running_mean is None:
        raise ValueError("BN requires stored inference running statistics")
    gamma = bn.weight.detach().cpu().double() if bn.affine else torch.ones_like(b)
    beta = bn.bias.detach().cpu().double() if bn.affine else torch.zeros_like(b)
    factor = gamma / torch.sqrt(bn.running_var.detach().cpu().double() + bn.eps)
    return w * factor[:, None, None, None], (b - bn.running_mean.detach().cpu().double()) * factor + beta


def dot_rows(x, w, b, conv, max_outputs: int):
    """NCHW output selection, including stride/padding/dilation/groups."""
    import torch.nn.functional as F

    if x.shape[0] != 1 or max_outputs < 0 or conv.padding_mode != "zeros":
        raise ValueError("One image, nonnegative batch size and zero padding required")
    x = x.detach().cpu().double()
    full = F.conv2d(x, w, b, conv.stride, conv.padding, conv.dilation, conv.groups)
    _, cout, oh, ow = full.shape
    total = full.numel()
    d = total if max_outputs == 0 else min(max_outputs, total)
    # Fixed evenly spaced positions; independent of values or prediction quality.
    indices = (np.arange(d, dtype=np.int64) * total) // d
    channels = indices // (oh * ow)
    positions = indices % (oh * ow)
    groups = channels // (cout // conv.groups)
    patches = F.unfold(x, conv.kernel_size, dilation=conv.dilation,
                       padding=conv.padding, stride=conv.stride)[0].numpy()
    k = w[0].numel()
    columns = groups[:, None] * k + np.arange(k, dtype=np.int64)[None, :]
    xr = patches[columns, positions[:, None]]
    wr = w.numpy().reshape(cout, k)[channels]
    br = b.numpy()[channels]
    z = np.sum(xr * wr, axis=1) + br
    reference = full.numpy().reshape(-1)[indices]
    error = float(np.max(np.abs(z - reference)))
    if not np.allclose(z, reference, rtol=1e-11, atol=1e-11):
        raise RuntimeError(f"Patch mapping does not match conv2d: {error}")
    coords = np.column_stack((np.zeros(d, dtype=np.int64), channels, positions // ow, positions % ow))
    return xr, wr, br, z, full, indices, coords, error


def model_digest(model) -> str:
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def extract(args):
    # Keep Ultralytics housekeeping within the workspace.
    config_dir = Path(os.environ.get("HEFSS_HOME", str(ROOT.parent / (ROOT.name + "-local")))) / "ultralytics"
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(config_dir))
    import cv2
    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox

    weights = args.weights.resolve()
    image = (args.image or Path(ultralytics.__file__).parent / "assets/bus.jpg").resolve()
    if not weights.is_file() or not image.is_file():
        raise FileNotFoundError(f"Existing local weights/image required: {weights}, {image}")
    output = args.output.resolve()
    if output.suffix.lower() != ".npz":
        raise ValueError("--output must end in .npz")
    sidecar = output.with_suffix(".json")
    if output.exists() or sidecar.exists():
        raise FileExistsError("Output already exists; choose a new --output path")
    torch.set_num_threads(args.threads)
    torch.manual_seed(20261020)
    torch.use_deterministic_algorithms(True)
    checkpoint_hash, image_hash = sha256(weights), sha256(image)
    # Direct PyTorch forward avoids Predictor's automatic model fusion.
    model = YOLO(str(weights)).model.cpu().float().eval()
    before = model_digest(model)
    modules = dict(model.named_modules())
    if args.layer not in modules:
        raise ValueError(f"Unknown layer {args.layer}; use e.g. model.0")
    layer = modules[args.layer]
    conv, bn = getattr(layer, "conv", None), getattr(layer, "bn", None)
    if not isinstance(conv, torch.nn.Conv2d):
        raise TypeError("Target must be a Conv block containing nn.Conv2d")
    if bn is not None and not isinstance(bn, torch.nn.BatchNorm2d):
        raise TypeError("Unsupported BN module")
    captured = {}
    def capture_input(_module, inputs):
        if "x" in captured:
            raise RuntimeError("Target called more than once; choose a unique layer")
        captured["x"] = inputs[0].detach().clone()
    def capture_affine(_module, _inputs, result):
        captured["affine"] = result.detach().clone()
    handles = [layer.register_forward_pre_hook(capture_input),
               (bn if bn is not None else conv).register_forward_hook(capture_affine)]
    source_image = cv2.imread(str(image))
    if source_image is None:
        raise ValueError(f"Cannot decode image: {image}")
    prepared = LetterBox(new_shape=(args.imgsz, args.imgsz), auto=False,
                         scale_fill=False, scaleup=True, stride=32)(image=source_image)
    rgb_chw = np.ascontiguousarray(prepared[:, :, ::-1].transpose(2, 0, 1))
    tensor = torch.from_numpy(rgb_chw).float().unsqueeze(0) / 255.0
    try:
        with torch.inference_mode():
            model(tensor)
    finally:
        for handle in handles:
            handle.remove()
    if model_digest(model) != before:
        raise RuntimeError("Model parameters or running buffers changed")
    w, b = fold_batch_norm(conv, bn)
    xr, wr, br, z, full, indices, coords, mapping_error = dot_rows(
        captured["x"], w, b, conv, args.batch_size)
    observed = captured["affine"].cpu().double().numpy()
    bn_error = float(np.max(np.abs(full.numpy() - observed)))
    if not np.allclose(full.numpy(), observed, rtol=1e-4, atol=1e-4):
        raise RuntimeError(f"BN fold differs from actual model forward: {bn_error}")
    xi, wi, bi = quantize(xr), quantize(wr), quantize(br)
    zi = fixed_affine(xi, wi, bi)
    z_quantized_inputs = np.sum((xi / SCALE) * (wi / SCALE), axis=1) + bi / SCALE
    z_fixed = zi / SCALE
    ranges = {key: {"min": int(a.min()), "max": int(a.max())}
              for key, a in [("x_int", xi), ("W_int", wi), ("b_int", bi), ("z_int", zi)]}
    domain = bool(np.all(zi >= -HALF) and np.all(zi < HALF))
    if sha256(weights) != checkpoint_hash or sha256(image) != image_hash:
        raise RuntimeError("Source file changed during extraction")
    meta = {
        "schema_version": 1, "created_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "category": "Measured", "scope": "CPU plaintext extraction and exact fixed-point reference only",
        "cryptographic_execution": "Not measured", "model_structure_modified": False,
        "weights_path": str(weights), "weights_sha256": checkpoint_hash,
        "weights_origin": "user/local checkpoint; hash recorded, no remote authenticity claim",
        "image_path": str(image), "image_sha256": image_hash,
        "image_origin": "ultralytics package assets/bus.jpg" if args.image is None else "user-provided",
        "layer_name": args.layer, "original_activation": type(getattr(layer, "act", None)).__name__,
        "reference_activation": "ReLU (separate boundary reference; original model unchanged)",
        "model_state_sha256_before_after": before, "batch_norm_folded": bn is not None,
        "bn_eps": bn.eps if bn is not None else None,
        "input_tensor_shape": list(captured["x"].shape), "weight_tensor_shape": list(w.shape),
        "bias_tensor_shape": list(b.shape), "output_tensor_shape": list(full.shape),
        "kernel_size": list(conv.kernel_size), "stride": list(conv.stride),
        "padding": list(conv.padding), "dilation": list(conv.dilation), "groups": conv.groups,
        "source_input_elements": captured["x"].numel(), "source_weight_elements": w.numel(),
        "layer_output_elements": full.numel(), "selected_output_elements": len(xr),
        "reduction_length": xr.shape[1], "requested_batch_size": args.batch_size,
        "selection_rule": "floor(arange(d)*total_output_elements/d), flattened NCHW; 0 selects all",
        "batch_semantics": "d independent K-term dot products; x_float,W_float:[d,K], b_float:[d]",
        "legacy_elementwise_runner_compatible": False,
        "integer_storage": "int64 signed representatives; *_ring are uint32 modulo 2^32",
        "f": 12, "k": 32, "rounding": "nearest, exact ties away from zero",
        "fixed_affine_rule": "RN_away((sum(W_int*x_int) + b_int*4096)/4096); no per-product rounding",
        "preprocessing": {"imgsz": args.imgsz, "letterbox": True, "auto": False,
                          "color": "RGB", "normalization": "uint8/255", "layout": "NCHW"},
        "ranges": ranges, "signed_output_domain_ok": domain,
        "ckks_domain_validated": False,
        "max_abs_error_input_parameter_quantization": float(np.max(np.abs(z-z_quantized_inputs))),
        "max_abs_error_after_output_rounding": float(np.max(np.abs(z-z_fixed))),
        "max_abs_error_relu": float(np.max(np.abs(np.maximum(z, 0)-np.maximum(z_fixed, 0)))),
        "bn_fold_vs_forward_max_abs_error": bn_error, "patch_vs_conv2d_max_abs_error": mapping_error,
        "environment": {"python": sys.version, "platform": platform.platform(), "threads": args.threads,
                        "packages": {m: importlib.metadata.version(m) for m in ["torch", "ultralytics", "numpy"]}},
        "source_sha256": {str(Path(__file__).resolve()): sha256(Path(__file__))},
        "limitation": "Selected outputs of one layer; not full YOLO private inference or a trained ReLU-model accuracy result",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(x_int=xi, W_int=wi, b_int=bi, x_float=xr, W_float=wr, b_float=br,
                   x_ring=(xi & 0xffffffff).astype(np.uint32),
                   W_ring=(wi & 0xffffffff).astype(np.uint32),
                   b_ring=(bi & 0xffffffff).astype(np.uint32),
                   z_float=z, z_int=zi, z_fixed_float=z_fixed,
                   relu_float=np.maximum(z, 0), relu_int=np.maximum(zi, 0),
                   output_flat_indices=indices, output_coordinates_nchw=coords,
                   input_tensor_float=captured["x"].cpu().numpy(),
                   W_conv_float=w.numpy(), b_conv_float=b.numpy(),
                   layer_name=np.array(args.layer),
                   metadata_json=np.array(json.dumps(meta, ensure_ascii=False)))
    with output.open("xb") as stream:
        np.savez_compressed(stream, **payload)
    meta["npz_sha256"] = sha256(output)
    with sidecar.open("x", encoding="utf-8") as stream:
        json.dump(meta, stream, ensure_ascii=False, indent=2)
    print(json.dumps({"output": str(output), "layer": args.layer,
                      "input_shape": meta["input_tensor_shape"],
                      "weight_shape": meta["weight_tensor_shape"],
                      "output_shape": meta["output_tensor_shape"],
                      "layer_output_elements": full.numel(), "selected": len(xr),
                      "dot_product_length": xr.shape[1], "integer_ranges": ranges,
                      "max_abs_error": meta["max_abs_error_after_output_rounding"],
                      "signed_output_domain_ok": domain,
                      "ckks_domain_validated": False}, ensure_ascii=False, indent=2))
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--image", type=Path, help="Default: installed Ultralytics bus.jpg")
    p.add_argument("--layer", default="model.0", help="Name in model.named_modules()")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch-size", type=int, default=4096, help="Selected output elements; 0 means entire layer")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.imgsz <= 0 or args.imgsz % 32 or args.threads < 1 or args.batch_size < 0:
        p.error("imgsz must be a positive multiple of 32; threads>=1; batch-size>=0")
    extract(args)


if __name__ == "__main__":
    main()
