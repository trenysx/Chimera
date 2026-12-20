import os
from pathlib import Path
from huggingface_hub import snapshot_download

# Enable fast hf_transfer if available
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "models" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

MODELS = [
    {
        "repo_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "local_name": "Qwen2.5-0.5B-Instruct",
        "role": "Core Generalist + JSON + Vietnamese (~0.5B)",
    },
    {
        "repo_id": "Qwen/Qwen2.5-Coder-0.5B-Instruct",
        "local_name": "Qwen2.5-Coder-0.5B-Instruct",
        "role": "Coding Specialist (~0.5B, same arch for SLERP merge)",
    },
    {
        "repo_id": "HuggingFaceTB/SmolLM2-360M-Instruct",
        "local_name": "SmolLM2-360M-Instruct",
        "role": "Ultra-fast Reflex Chat (<0.4B)",
    },
    {
        "repo_id": "intfloat/multilingual-e5-small",
        "local_name": "multilingual-e5-small",
        "role": "Semantic Router & Embedding (118M)",
    },
]

def main():
    for m in MODELS:
        target = RAW_DIR / m["local_name"]
        print(f"\n>>> Downloading {m['repo_id']} ({m['role']}) -> {target}")
        snapshot_download(
            repo_id=m["repo_id"],
            local_dir=str(target),
            ignore_patterns=["*.msgpack", "*.h5", "*.ot", "onnx/*", "*.onnx*"],
        )
        print(f"<<< Done: {m['local_name']}")

if __name__ == "__main__":
    main()
