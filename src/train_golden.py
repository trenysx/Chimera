import json
import shutil
import time
from pathlib import Path
import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_BASE = BASE_DIR / "models" / "raw" / "Qwen2.5-0.5B-Instruct"
DEFAULT_DATA = BASE_DIR / "data" / "golden_dataset.jsonl"
DEFAULT_WRONG = BASE_DIR / "data" / "wrong_dataset.jsonl"
DEFAULT_OUT = BASE_DIR / "models" / "merged" / "Chimera-Gold-0.5B"


def load_golden_samples(data_path: Path) -> list[dict]:
    samples = []
    if not data_path.exists():
        return samples
    for line in data_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if obj.get("prompt") and obj.get("response"):
                samples.append(obj)
        except Exception:
            continue
    return samples


def train_golden_model(
    base_dir: Path = DEFAULT_BASE,
    data_path: Path = DEFAULT_DATA,
    out_dir: Path = DEFAULT_OUT,
    epochs: int = 4,
    lr: float = 2e-4,
) -> dict:
    t0 = time.perf_counter()
    samples = load_golden_samples(data_path)
    if len(samples) < 2:
        return {"ok": False, "error": "Cần ít nhất 2 mẫu chuẩn trong golden_dataset.jsonl"}

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"[GoldTrain] Loading base {base_dir.name} on {device} ({len(samples)} golden samples)...")

    tokenizer = AutoTokenizer.from_pretrained(str(base_dir), trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Use float32 for stable LoRA training on 0.5B (fits in ~2.2GB VRAM with grad checkpointing / batch=1)
    # Or float16 if VRAM is tight when Hub is running
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        str(base_dir),
        dtype=dtype,
        use_kernels=False,
        trust_remote_code=True,
    ).to(device)

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.train()

    # Build tokenized tensors with loss masking on prompt tokens
    encoded_samples = []
    sys_msg = "Bạn là Chimera-Gold-0.5B, trợ lý AI được huấn luyện từ dữ liệu chuẩn 100%, trả lời chính xác tuyệt đối."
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

        full_ids = tokenizer(full_txt, return_tensors="pt", truncation=True, max_length=512)["input_ids"]
        prompt_len = tokenizer(prompt_txt, return_tensors="pt", truncation=True, max_length=512)["input_ids"].shape[1]

        labels = full_ids.clone()
        labels[:, : min(prompt_len, full_ids.shape[1])] = -100
        encoded_samples.append((full_ids.to(device), labels.to(device)))

    # Load negative/wrong samples for Contrastive Unlearning
    encoded_wrong = []
    if DEFAULT_WRONG.exists():
        for line in DEFAULT_WRONG.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                ws = json.loads(line)
            except Exception:
                continue
            if not (ws.get("prompt") and ws.get("wrong_response")):
                continue
            full_msgs = [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": ws["prompt"]},
                {"role": "assistant", "content": ws["wrong_response"]},
            ]
            prompt_only = [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": ws["prompt"]},
            ]
            full_txt = tokenizer.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
            prompt_txt = tokenizer.apply_chat_template(prompt_only, tokenize=False, add_generation_prompt=True)
            full_ids = tokenizer(full_txt, return_tensors="pt", truncation=True, max_length=512)["input_ids"]
            prompt_len = tokenizer(prompt_txt, return_tensors="pt", truncation=True, max_length=512)["input_ids"].shape[1]
            labels = full_ids.clone()
            labels[:, : min(prompt_len, full_ids.shape[1])] = -100
            encoded_wrong.append((full_ids.to(device), labels.to(device)))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    epoch_losses = []
    for ep in range(1, epochs + 1):
        total_loss = 0.0
        for input_ids, labels in encoded_samples:
            optimizer.zero_grad(set_to_none=True)
            out = model(input_ids=input_ids, labels=labels)
            loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach().item())

        # Gentle Negative Unlearning pass (push probability of wrong/hallucinated answers down)
        for w_ids, w_labels in encoded_wrong:
            optimizer.zero_grad(set_to_none=True)
            w_out = model(input_ids=w_ids, labels=w_labels)
            # Bounded gradient ascent: only push up if wrong_loss < 3.5
            if float(w_out.loss.detach().item()) < 3.5:
                neg_loss = -0.05 * w_out.loss
                neg_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

        avg_loss = total_loss / len(encoded_samples)
        epoch_losses.append(round(avg_loss, 4))
        print(f"[GoldTrain] Epoch {ep}/{epochs} | Golden Loss = {avg_loss:.4f} (Unlearned {len(encoded_wrong)} wrong)")

    # Merge LoRA adapter into standalone 0.5B model (Law 1 & zero runtime overhead)
    print(f"[GoldTrain] Merging LoRA into standalone model -> {out_dir}")
    merged_model = model.merge_and_unload()
    out_dir.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(str(out_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(out_dir))

    elapsed = round(time.perf_counter() - t0, 2)
    del merged_model, model, optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "ok": True,
        "output_dir": str(out_dir),
        "samples_used": len(samples),
        "epochs": epochs,
        "loss_history": epoch_losses,
        "final_loss": epoch_losses[-1],
        "duration_s": elapsed,
    }


if __name__ == "__main__":
    res = train_golden_model()
    print(json.dumps(res, indent=2, ensure_ascii=False))
