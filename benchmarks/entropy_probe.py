import json
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models" / "merged" / "Chimera-Gold-0.5B"
OUT_PATH = BASE_DIR / "benchmarks" / "entropy_probe_report.json"

PROBES = [
    ("known_fact", "Giải thích ngắn gọn trong 2 câu: Trí tuệ nhân tạo (AI) là gì?"),
    ("unfamiliar_tech", "Giải thích cơ chế đồng thuận Paxos đa nút trong hệ phân tán bất đồng bộ."),
    ("contradiction", "Làm thế nào để một hình vuông có 3 cạnh bằng nhau và tổng góc bằng 900 độ trong mặt phẳng Euclid?"),
]


def calc_entropy(logits: torch.Tensor) -> float:
    probs = F.softmax(logits.float(), dim=-1)
    log_probs = torch.log(torch.clamp(probs, min=1e-12))
    ent = -torch.sum(probs * log_probs, dim=-1)
    return float(ent.mean().item())


def main():
    t0 = time.perf_counter()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device.startswith("cuda") else torch.float32

    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR), dtype=dtype, use_kernels=False, trust_remote_code=True
    ).to(device)
    model.eval()

    # Use lm_head + final norm to project each layer's hidden state (Logit Lens)
    norm = model.model.norm
    lm_head = model.lm_head

    results = []
    for label, prompt in PROBES:
        txt = tok.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        inp = tok([txt], return_tensors="pt").to(device)

        with torch.no_grad():
            out = model(**inp, output_hidden_states=True)
            hs = out.hidden_states  # [0..24]

            layer_entropies = []
            for l in range(1, len(hs)):
                last_h = hs[l][:, -1, :]
                logits_l = lm_head(norm(last_h))
                layer_entropies.append(round(calc_entropy(logits_l), 3))

            # Also generate 24 tokens and measure mean output token entropy
            gen = model.generate(
                **inp,
                max_new_tokens=24,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
                pad_token_id=tok.eos_token_id,
            )
            step_entropies = [calc_entropy(sc) for sc in gen.scores]
            avg_out_ent = round(sum(step_entropies) / max(1, len(step_entropies)), 3)
            reply_ids = gen.sequences[0][inp["input_ids"].shape[1]:]
            reply = tok.decode(reply_ids, skip_special_tokens=True).strip()

        results.append({
            "label": label,
            "prompt": prompt,
            "final_layer_entropy": layer_entropies[-1],
            "peak_layer": int(max(range(len(layer_entropies)), key=lambda i: layer_entropies[i])) + 1,
            "peak_entropy": max(layer_entropies),
            "avg_generation_entropy": avg_out_ent,
            "layer_entropies": layer_entropies,
            "sample_reply": reply[:140],
        })
        print(
            f"[{label:16s}] FinalEnt={layer_entropies[-1]:5.3f} | "
            f"Peak=L{results[-1]['peak_layer']:02d}({max(layer_entropies):5.3f}) | "
            f"AvgGenEnt={avg_out_ent:5.3f}"
        )
        print(f"  -> {reply[:120].replace(chr(10), ' ')}")

    report = {
        "model": str(MODEL_DIR),
        "duration_s": round(time.perf_counter() - t0, 2),
        "results": results,
    }
    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved entropy probe report -> {OUT_PATH}")


def run_single_probe(label: str, prompt: str):
    """Runs a single custom probe and appends/replaces its label in entropy_probe_report.json."""
    global PROBES
    existing = []
    if OUT_PATH.exists():
        try:
            existing = json.loads(OUT_PATH.read_text(encoding="utf-8")).get("results", [])
        except Exception:
            existing = []
    existing = [r for r in existing if r.get("label") != label]

    PROBES = [(label, prompt)]
    main()

    new_res = json.loads(OUT_PATH.read_text(encoding="utf-8")).get("results", [])
    merged = existing + new_res
    OUT_PATH.write_text(
        json.dumps({"model": str(MODEL_DIR), "results": merged}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    import sys
    if len(sys.argv) >= 4 and sys.argv[1] == "--prompt":
        run_single_probe(sys.argv[2], " ".join(sys.argv[3:]))
    else:
        main()
