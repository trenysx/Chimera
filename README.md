# Model nhỏ đa kỹ năng, phản hồi siêu nhanh

Mục tiêu: một model "trông như nhiều model cùng chạy" nhưng thực chất mỗi lúc chỉ
một phần nhỏ được kích hoạt (Mixture of Experts) — nhẹ, nhanh, đa kỹ năng.

## Phần cứng

| Thành phần | Thông số |
|---|---|
| CPU | Intel i5-12500H, 12 nhân / 16 luồng |
| RAM | 15.6 GB |
| GPU | RTX 3050 Laptop, 4 GB VRAM |
| Ổ C: | ~178 GB trống |

## Kiến trúc đề xuất

- **Base**: `Qwen/Qwen3-0.6B` (Apache 2.0, multilingual, tắt thinking được bằng `/no_think`)
- **Hướng A (khuyên dùng)**: MoE từ các expert 0.6B bằng `mergekit-moe`.
  Tổng ~2.4B nhưng mỗi token chỉ active ~0.6B → tốc độ gần model 0.6B.
- **Hướng B**: merge TIES các fine-tune cùng base (đơn giản nhất).
- **Hướng C**: router ở mức request giữa nhiều model GGUF thường trú trong RAM.

Không load/unload model từ disk liên tục: giữ mọi expert trong RAM, chỉ "bật"
expert được chọn.

## Model ứng viên (đã kiểm tra trên Hugging Face)

- `Qwen/Qwen3-0.6B` — base
- `suayptalha/Qwen3-0.6B-Code-Expert`
- `suayptalha/Qwen3-0.6B-Math-Expert`
- `suayptalha/Qwen3-0.6B-Medical-Expert`
- `DavidAU/Qwen3-MOE-4x0.6B-2.4B-Writing-Thunder` — MoE 4 expert đã merge sẵn, để tham khảo
- `google/gemma-3-270m-it`, `google/functiongemma-270m-it` — phương án siêu nhẹ dự phòng
- `HuggingFaceTB/SmolLM2-360M-Instruct` — phương án nhẹ khác

**Thiếu expert tiếng Việt**: chưa có fine-tune VI chất lượng cho Qwen3-0.6B.
Kế hoạch: tự fine-tune LoRA tiếng Việt trên base (QLoRA 0.6B vừa 4 GB VRAM),
rồi đưa adapter đó thành một expert.

## Cấu trúc thư mục

```
Dự án gì đó/
├── README.md
├── requirements.txt
├── configs/
│   ├── ties.yaml        # merge TIES
│   └── moe.yaml         # merge MoE 4 expert
├── scripts/
│   ├── 01_download.ps1  # tải model về models/
│   ├── 02_merge.ps1     # chạy mergekit
│   └── 03_eval.py       # chấm điểm qua OpenAI-compatible API
├── eval/
│   └── eval_set.jsonl   # bộ câu hỏi mẫu theo kỹ năng
├── models/              # model tải về (không commit)
└── output/              # model merge + kết quả eval (không commit)
```

## Quy trình

1. `pip install -r requirements.txt`
2. `.\scripts\01_download.ps1`
3. `.\scripts\02_merge.ps1` (MoE trước, TIES sau để so sánh)
4. Chạy server local (llama.cpp / Ollama) rồi `python scripts\03_eval.py`
5. Lượng tử hóa GGUF Q4_K_M, chạy lại eval để so tốc độ

## Ghi chú

- 4 GB VRAM: chỉ chạy 1 expert fp16 tại một thời điểm là an toàn; Q4 thì được vài expert.
- Kiểm tra license từng model trước khi phát hành bản merge.
- Mỗi kỹ năng nên có bộ eval riêng trước khi merge để biết merge có làm mất kỹ năng không.

## Trạng thái & kết quả đo (cập nhật)

- llama.cpp CUDA cài tại `tools/llama.cpp` (build b12977), script convert tại `tools/llama.cpp-src`.
- MoE `output/qwen3-moe-4x0.6b` (4 expert, top-2, 1.54B tổng) đã convert:
  - `output/qwen3-moe-4x0.6b-f16.gguf` (3.09 GB)
  - `output/qwen3-moe-4x0.6b-Q4_K_M.gguf` (914 MB)
- Tốc độ đo trên RTX 3050 bằng `llama-bench -ngl 99` (tg128):
  - Qwen2.5-0.5B-Instruct Q8_0: **222.7 tok/s**
  - Qwen3-MoE 4x0.6B Q4_K_M: **172.9 tok/s**
  - PyTorch eager (transformers): chỉ ~7 tok/s → llama.cpp nhanh gấp ~30 lần.
    Nguyên nhân: WDDM có overhead ~20-66 us mỗi kernel launch, PyTorch eager phát hàng trăm kernel/token.
- Chất lượng MoE (smoke test, thinking tắt): code ổn; tiếng Việt và logic còn yếu.
  Router mergekit có cảnh báo "degenerate routing" ở các lớp cuối → cần cải thiện prompt hoặc fine-tune sau MoE.
- Bước tiếp: eval tiếng Việt có dấu, cải thiện router/chất lượng, so sánh thêm với Chimera-Gold qua llama.cpp.
- MoE v3 (thay expert base bằng Odin-Forge tool/agent): eval **6/10**, ngang MoE v2 và ngang Qwen2.5-0.5B dense (6/10) trên cùng bộ 10 câu.
- Chẩn đoán router v3: math→Math 71%, code→Code 39%, tool→Medical 41% (Odin chỉ 32%), vi_chat→Medical 53%.
  => Nút thắt là **router calibration**, không phải expert. Muốn vượt 6/10 cần train router/fine-tune MoE, hoặc dùng routing ở mức request (Thalamus) như hub Chimera.
- Expert tiếng Việt vẫn là mảnh thiếu lớn nhất: chưa có full fine-tune VI cho Qwen3-0.6B, chỉ có LoRA (vd: phuongntc/qwen3-0.6b-vietnamese-legal-sft).
