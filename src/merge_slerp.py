import shutil
import time
from pathlib import Path
import torch
import yaml
from safetensors.torch import load_file, save_file

BASE_DIR = Path(__file__).resolve().parent.parent


def slerp(t: float, v0: torch.Tensor, v1: torch.Tensor, dot_threshold: float = 0.9995) -> torch.Tensor:
    """Spherical Linear Interpolation between two tensors."""
    if t <= 0.0:
        return v0
    if t >= 1.0:
        return v1

    orig_dtype = v0.dtype
    v0_f = v0.detach().to(torch.float32)
    v1_f = v1.detach().to(torch.float32)

    v0_norm = torch.norm(v0_f)
    v1_norm = torch.norm(v1_f)

    if v0_norm < 1e-8 or v1_norm < 1e-8:
        return ((1.0 - t) * v0_f + t * v1_f).to(orig_dtype)

    v0_u = v0_f / v0_norm
    v1_u = v1_f / v1_norm
    dot = torch.clamp(torch.sum(v0_u * v1_u), -1.0, 1.0)

    if torch.abs(dot) > dot_threshold:
        # Collinear: fall back to LERP
        res = (1.0 - t) * v0_f + t * v1_f
        return res.to(orig_dtype)

    theta_0 = torch.acos(dot)
    sin_theta_0 = torch.sin(theta_0)
    theta_t = theta_0 * t
    sin_theta_t = torch.sin(theta_t)

    s0 = torch.sin(theta_0 - theta_t) / sin_theta_0
    s1 = sin_theta_t / sin_theta_0

    # Interpolate direction on hypersphere and magnitude linearly
    mag = (1.0 - t) * v0_norm + t * v1_norm
    res = (s0 * v0_u + s1 * v1_u) * mag
    return res.to(orig_dtype)


def interpolate_curve(values: list[float], layer_idx: int, num_layers: int) -> float:
    if len(values) == 1:
        return values[0]
    pos = (layer_idx / max(1, num_layers - 1)) * (len(values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    frac = pos - lo
    return values[lo] * (1.0 - frac) + values[hi] * frac


def get_t_for_key(key: str, params: dict, num_layers: int = 24) -> float:
    # Extract layer index if present
    layer_idx = None
    if "model.layers." in key:
        parts = key.split(".")
        for i, p in enumerate(parts):
            if p == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
                layer_idx = int(parts[i + 1])
                break

    default_t = 0.45
    for rule in params.get("t", []):
        if isinstance(rule, dict):
            flt = rule.get("filter")
            val = rule.get("value")
            if flt is None:
                default_t = float(val) if not isinstance(val, list) else float(val[0])
            elif flt in key:
                if isinstance(val, list):
                    idx = layer_idx if layer_idx is not None else 0
                    return interpolate_curve(val, idx, num_layers)
                return float(val)
    return default_t


def main():
    t0 = time.perf_counter()
    cfg_path = BASE_DIR / "configs" / "slerp_qwen05b.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    sources = cfg["slices"][0]["sources"]
    m0_dir = BASE_DIR / sources[0]["model"]
    m1_dir = BASE_DIR / sources[1]["model"]
    out_dir = BASE_DIR / "models" / "merged" / "Chimera-0.5B-SLERP"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading model 0: {m0_dir}")
    w0 = load_file(str(m0_dir / "model.safetensors"))
    print(f"Loading model 1: {m1_dir}")
    w1 = load_file(str(m1_dir / "model.safetensors"))

    merged = {}
    params = cfg.get("parameters", {})
    keys = list(w0.keys())
    print(f"Merging {len(keys)} tensors via layer-wise SLERP...")

    for k in keys:
        if k not in w1:
            merged[k] = w0[k]
            continue
        t_val = get_t_for_key(k, params, num_layers=24)
        merged[k] = slerp(t_val, w0[k], w1[k]).to(torch.bfloat16)

    save_file(merged, str(out_dir / "model.safetensors"), metadata={"format": "pt"})

    # Copy tokenizer & config files from base model
    for fname in [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
    ]:
        src_f = m0_dir / fname
        if src_f.exists():
            shutil.copy2(src_f, out_dir / fname)

    elapsed = time.perf_counter() - t0
    print(f"Merged model saved to: {out_dir} in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
