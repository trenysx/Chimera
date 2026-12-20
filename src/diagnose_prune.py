import json
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent.parent
BASE_MODEL_DIR = BASE_DIR / "models" / "raw" / "Qwen2.5-0.5B-Instruct"
GOLD_MODEL_DIR = BASE_DIR / "models" / "merged" / "Chimera-Gold-0.5B"
DATA_PATH = BASE_DIR / "data" / "golden_dataset.jsonl"
REPORT_PATH = BASE_DIR / "benchmarks" / "layer_diagnosis.json"


def diagnose_layers(
    base_dir: Path = BASE_MODEL_DIR,
    target_dir: Path = GOLD_MODEL_DIR,
    data_path: Path = DATA_PATH,
) -> dict:
    t0 = time.perf_counter()
    samples = []
    for line in data_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            samples.append(json.loads(line))

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32

    tok = AutoTokenizer.from_pretrained(str(target_dir), trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(str(base_dir), dtype=dtype, use_kernels=False, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(str(target_dir), dtype=dtype, use_kernels=False, trust_remote_code=True).to(device)
    model.eval()

    num_layers = model.config.num_hidden_layers
    cos_sims = [[] for _ in range(num_layers)]

    # 1. Measure hidden-state cosine similarity per layer (Layer Redundancy)
    with torch.no_grad():
        for s in samples[:8]:
            txt = tok.apply_chat_template(
                [{"role": "user", "content": s["prompt"]}, {"role": "assistant", "content": s["response"]}],
                tokenize=False,
            )
            inp = tok([txt], return_tensors="pt", truncation=True, max_length=256).to(device)
            out = model(**inp, output_hidden_states=True)
            hs = out.hidden_states  # tuple of (num_layers + 1) tensors [1, seq, dim]
            for l in range(num_layers):
                h_in = hs[l].float().reshape(-1, hs[l].shape[-1])
                h_out = hs[l + 1].float().reshape(-1, hs[l + 1].shape[-1])
                sim = float(F.cosine_similarity(h_in, h_out, dim=-1).mean().item())
                cos_sims[l].append(sim)

    # 2. Measure delta noise & gradient opposition per layer
    for p in model.parameters():
        p.requires_grad_(True)
    model.zero_grad(set_to_none=True)
    for s in samples[:8]:
        txt = tok.apply_chat_template(
            [{"role": "user", "content": s["prompt"]}, {"role": "assistant", "content": s["response"]}],
            tokenize=False,
        )
        inp = tok([txt], return_tensors="pt", truncation=True, max_length=256)["input_ids"].to(device)
        loss = model(input_ids=inp, labels=inp).loss / min(8, len(samples))
        loss.backward()

    base_params = dict(base_model.named_parameters())
    layer_stats = []
    for l in range(num_layers):
        prefix = f"model.layers.{l}."
        nz_total = 0
        opp_total = 0
        dead_total = 0
        elem_total = 0

        for name, param in model.named_parameters():
            if not name.startswith(prefix) or name not in base_params:
                continue
            w_b = base_params[name].to(device=device, dtype=torch.float32)
            w_g = param.data.to(torch.float32)
            delta = w_g - w_b
            elem_total += delta.numel()
            dead_total += int((w_g.abs() < 1e-4).sum().item())

            nz = delta.abs() > 1e-7
            nz_total += int(nz.sum().item())
            if param.grad is not None:
                opp = ((delta * param.grad.to(torch.float32)) > 0) & nz
                opp_total += int(opp.sum().item())

        avg_sim = sum(cos_sims[l]) / max(1, len(cos_sims[l]))
        opp_pct = (opp_total / max(1, nz_total)) * 100.0
        dead_pct = (dead_total / max(1, elem_total)) * 100.0
        status = "DROP_CANDIDATE" if avg_sim >= 0.96 else ("PRUNE_NOISE" if opp_pct >= 45.0 else "HEALTHY")

        layer_stats.append({
            "layer": l,
            "io_cosine_sim": round(avg_sim, 4),
            "opposing_delta_pct": round(opp_pct, 2),
            "near_zero_weight_pct": round(dead_pct, 2),
            "recommendation": status,
        })

    drop_candidates = [x["layer"] for x in sorted(layer_stats, key=lambda r: -r["io_cosine_sim"])[:3]]
    noisy_layers = [x["layer"] for x in sorted(layer_stats, key=lambda r: -r["opposing_delta_pct"])[:3]]

    report = {
        "model": str(target_dir),
        "num_layers": num_layers,
        "duration_s": round(time.perf_counter() - t0, 2),
        "top_redundant_layers_to_drop": drop_candidates,
        "top_noisy_layers_to_purify": noisy_layers,
        "layers": layer_stats,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    del base_model, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report


if __name__ == "__main__":
    rep = diagnose_layers()
    print(f"Diagnosis complete in {rep['duration_s']}s -> {REPORT_PATH}")
    print(f"Top redundant layers (candidates to drop): {rep['top_redundant_layers_to_drop']}")
    print(f"Top noisy layers (candidates to purify):   {rep['top_noisy_layers_to_purify']}")
    for row in rep["layers"]:
        print(
            f"Layer {row['layer']:2d} | CosSim={row['io_cosine_sim']:.4f} | "
            f"Opposing={row['opposing_delta_pct']:5.2f}% | Dead={row['near_zero_weight_pct']:5.2f}% | {row['recommendation']}"
        )
