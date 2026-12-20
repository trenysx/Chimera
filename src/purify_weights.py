import json
import time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent.parent
BASE_MODEL_DIR = BASE_DIR / "models" / "raw" / "Qwen2.5-0.5B-Instruct"
GOLD_MODEL_DIR = BASE_DIR / "models" / "merged" / "Chimera-Gold-0.5B"
DATA_PATH = BASE_DIR / "data" / "golden_dataset.jsonl"


def load_golden(path: Path) -> list[dict]:
    items = []
    if not path.exists():
        return items
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if obj.get("prompt") and obj.get("response"):
                items.append(obj)
        except Exception:
            continue
    return items


def purify_model(
    base_dir: Path = BASE_MODEL_DIR,
    target_dir: Path = GOLD_MODEL_DIR,
    data_path: Path = DATA_PATH,
    energy_keep: float = 0.98,
    prune_bottom_pct: float = 0.10,
) -> dict:
    """
    Purifies target_dir weights relative to base_dir:
    1. Gradient-Guided Pruning on golden_dataset.jsonl:
       Any delta weight (W_gold - W_base) whose gradient increases golden loss
       (negative alignment: delta * grad > 0) is zeroed back to W_base.
    2. SVD Low-Rank Denoising on remaining 2D delta matrices:
       Keeps top singular components holding `energy_keep` (90%) of spectral energy,
       stripping noisy tail singular values that cause repetition/hallucination.
    """
    t0 = time.perf_counter()
    samples = load_golden(data_path)
    if not samples:
        return {"ok": False, "error": "Không có mẫu trong golden_dataset.jsonl"}

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32

    print(f"[Purify] Loading base & target models on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(str(target_dir), trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        str(base_dir), dtype=dtype, use_kernels=False, trust_remote_code=True
    )
    gold_model = AutoModelForCausalLM.from_pretrained(
        str(target_dir), dtype=dtype, use_kernels=False, trust_remote_code=True
    ).to(device)

    gold_model.eval()
    for p in gold_model.parameters():
        p.requires_grad_(True)

    # 1. Accumulate gradients over the 100%-verified golden dataset
    sys_msg = "Bạn là Chimera-Gold-0.5B, trợ lý AI được huấn luyện từ dữ liệu chuẩn 100%, trả lời chính xác tuyệt đối."
    gold_model.zero_grad(set_to_none=True)
    total_loss = 0.0

    for s in samples:
        full_msgs = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": s["prompt"]},
            {"role": "assistant", "content": s["response"]},
        ]
        prompt_only = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": s["prompt"]},
        ]
        full_txt = tokenizer.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
        prompt_txt = tokenizer.apply_chat_template(prompt_only, tokenize=False, add_generation_prompt=True)

        full_ids = tokenizer(full_txt, return_tensors="pt", truncation=True, max_length=512)["input_ids"].to(device)
        prompt_len = tokenizer(prompt_txt, return_tensors="pt", truncation=True, max_length=512)["input_ids"].shape[1]

        labels = full_ids.clone()
        labels[:, : min(prompt_len, full_ids.shape[1])] = -100

        out = gold_model(input_ids=full_ids, labels=labels)
        loss = out.loss / len(samples)
        loss.backward()
        total_loss += float(loss.detach().item())

    print(f"[Purify] Golden Loss before purification: {total_loss:.4f}")

    # 2. Gradient-Guided Masking + SVD Spectral Denoising
    base_params = dict(base_model.named_parameters())
    total_delta_elems = 0
    pruned_wrong_elems = 0
    svd_cleaned_layers = 0

    with torch.no_grad():
        for name, param in gold_model.named_parameters():
            if name not in base_params:
                continue
            w_base = base_params[name].to(device=device, dtype=torch.float32)
            w_gold = param.data.to(torch.float32)
            delta = w_gold - w_base

            nonzero_mask = delta.abs() > 1e-7
            nz_count = int(nonzero_mask.sum().item())
            if nz_count == 0:
                continue
            total_delta_elems += nz_count

            # Gentle Gradient-Guided Magnitude Pruning:
            # Only zero out the bottom `prune_bottom_pct` (10%) smallest noisy deltas that oppose loss reduction
            if param.grad is not None:
                grad = param.grad.to(torch.float32)
                opposing = (delta * grad) > 0
                if opposing.any():
                    opp_vals = delta[opposing].abs()
                    thresh = torch.quantile(opp_vals, min(0.95, prune_bottom_pct * 2.0))
                    bad_mask = opposing & (delta.abs() <= thresh)
                    bad_count = int((bad_mask & nonzero_mask).sum().item())
                    pruned_wrong_elems += bad_count
                    delta[bad_mask] = 0.0

            # SVD Low-Rank Denoising on 2D matrices (attention & MLP projections)
            if delta.ndim == 2 and min(delta.shape) >= 32:
                try:
                    U, S, Vh = torch.linalg.svd(delta, full_matrices=False)
                    s_energy = torch.cumsum(S ** 2, dim=0)
                    total_e = s_energy[-1]
                    if total_e > 1e-10:
                        k = int(torch.searchsorted(s_energy, energy_keep * total_e).item()) + 1
                        k = max(1, min(k, len(S)))
                        if k < len(S):
                            delta = (U[:, :k] * S[:k]) @ Vh[:k, :]
                            svd_cleaned_layers += 1
                except Exception:
                    pass

            param.data.copy_((w_base + delta).to(dtype))

    # Measure post-purification golden loss
    gold_model.zero_grad(set_to_none=True)
    post_loss = 0.0
    with torch.no_grad():
        for s in samples:
            full_msgs = [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": s["prompt"]},
                {"role": "assistant", "content": s["response"]},
            ]
            prompt_only = [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": s["prompt"]},
            ]
            full_txt = tokenizer.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
            prompt_txt = tokenizer.apply_chat_template(prompt_only, tokenize=False, add_generation_prompt=True)

            full_ids = tokenizer(full_txt, return_tensors="pt", truncation=True, max_length=512)["input_ids"].to(device)
            prompt_len = tokenizer(prompt_txt, return_tensors="pt", truncation=True, max_length=512)["input_ids"].shape[1]

            labels = full_ids.clone()
            labels[:, : min(prompt_len, full_ids.shape[1])] = -100
            out = gold_model(input_ids=full_ids, labels=labels)
            post_loss += float(out.loss.item()) / len(samples)

    # Save purified model only if golden loss did not degrade significantly (Safety Gate)
    accepted = post_loss <= (total_loss * 1.25 + 0.05)
    if accepted:
        gold_model.save_pretrained(str(target_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(target_dir))
    else:
        print(f"[Purify] REJECTED purification (post_loss {post_loss:.4f} > pre_loss {total_loss:.4f}); keeping clean weights.")

    pruned_pct = (pruned_wrong_elems / max(1, total_delta_elems)) * 100.0
    elapsed = round(time.perf_counter() - t0, 2)

    del base_model, gold_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    stats = {
        "ok": True,
        "accepted": accepted,
        "pre_loss": round(total_loss, 4),
        "post_loss": round(post_loss, 4),
        "total_delta_params": total_delta_elems,
        "pruned_wrong_params": pruned_wrong_elems,
        "pruned_pct": round(pruned_pct, 2),
        "svd_denoised_layers": svd_cleaned_layers,
        "duration_s": elapsed,
    }
    print(f"[Purify] Done in {elapsed}s | Pruned wrong params: {pruned_pct:.2f}% | Post-Loss: {post_loss:.4f}")
    return stats


if __name__ == "__main__":
    res = purify_model()
    print(json.dumps(res, indent=2, ensure_ascii=False))
