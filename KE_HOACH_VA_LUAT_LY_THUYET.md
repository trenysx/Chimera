# KẾ HOẠCH TỔNG THỂ, BỘ LUẬT & CƠ SỞ LÝ THUYẾT
## Dự án: Hợp Nhất Đa Model Siêu Nhẹ (< 0.5B – 1B) Phản Ứng Siêu Nhanh

> **Bối cảnh phần cứng mục tiêu (Đã kiểm định thực tế):**
> - **CPU:** Intel Core i5-12500H (12 nhân / 16 luồng)
> - **RAM:** 15.62 GB DDR4/DDR5
> - **GPU:** NVIDIA GeForce RTX 3050 Laptop — **4.0 GB VRAM** (Khả dụng thực tế: **~2.60 GB VRAM**)
> - **Nền tảng phần mềm:** Windows, Python 3.12, PyTorch CUDA 12.6, `transformers`, `llama-cpp-python`

---

## PHẦN I. MỤC TIÊU TỐI THƯỢNG (OBJECTIVES)

Dự án hướng tới việc chế tạo một **Thực thể AI Đa Kỹ Năng Siêu Nhẹ (Ultra-Light Polymorphic AI)** từ việc kết hợp nhiều model nhỏ chuyên biệt, đạt đồng thời 4 chỉ số mục tiêu:

1. **Siêu nhẹ (Micro-Footprint):** Ưu tiên tuyệt đối các model dưới **0.5B (500 triệu tham số)**; ngưỡng trần tối đa cho bất kỳ thành phần đơn lẻ nào là **1.0B**.
2. **Phản ứng tức thì (Hyper-Low Latency):**
   - Thời gian nhận diện ý định / phản xạ đầu vào: **$\le 15\text{ ms}$**.
   - Thời gian sinh token đầu tiên (TTFT - Time To First Token): **$\le 60\text{ ms}$**.
   - Tốc độ sinh chuỗi (Throughput): **$\ge 100 - 160\text{ tokens/giây}$** trên RTX 3050.
3. **Đa kỹ năng toàn diện (Multi-Skill Mastery):** Hội thoại tự nhiên (Tiếng Việt/Anh), Lập trình (Coding), Trích xuất dữ liệu & Gọi hàm (JSON / Tool Calling), Suy luận logic ngắn, Thị giác (Vision/OCR), Tìm kiếm ngữ nghĩa (Embedding), và Giọng nói (Nghe/Nói).
4. **Hoạt động 100% Cục bộ (100% Local & Resident):** Nằm gọn trong bộ nhớ máy cá nhân, không phụ thuộc API đám mây, không bị trễ nạp ổ cứng (Cold-start = 0 sau khi khởi động).

---

## PHẦN II. BỘ LUẬT BẤT DI BẤT DỊCH (CORE ARCHITECTURAL LAWS)

Trong dự án này, **Luật chính là Mục tiêu kỹ thuật**. Mọi quyết định chọn model, trộn trọng số hay viết code điều phối đều bắt buộc tuân thủ 6 định luật sau:

### Luật 1: Luật Trần Tham Số Phân Tầng (Parameter Ceiling Law)
- **Tầng Phản xạ (Tier 0 — `< 150M`):** Bắt buộc dùng cho các tác vụ phân loại, định tuyến (Router), tạo vector (Embedding), nhận diện giọng nói (ASR) và phát âm (TTS).
- **Tầng Cốt lõi (Tier 1 — `135M` đến `600M` / `~0.5B`):** Lực lượng chủ lực xử lý $\ge 80\%$ tác vụ (Chat, Code, JSON, Tóm tắt, Vision nhẹ).
- **Tầng Trần Tuyệt đối (Tier 2 — `600M` đến `1.0B`):** Chỉ được phép dùng khi kỹ năng đó bị sụp đổ hoàn toàn ở mức `< 0.5B`. **Cấm tuyệt đối** mọi model `> 1.0B` (ngoại trừ một thực thể MoE có tổng tham số `> 1B` nhưng **tham số kích hoạt thực tế mỗi bước `< 0.7B`**).

### Luật 2: Luật Ngân Sách VRAM Tuyệt Đối (VRAM Hard-Cap Law)
- RTX 3050 có 4.0 GB nhưng hệ điều hành luôn giữ ~1.35 GB, chỉ còn **~2.65 GB trống**.
- **Luật 2.1:** Tổng dung lượng các model thường trực (Hot/Resident) trên GPU **cấm vượt quá `2.10 GB VRAM`**. Phải chừa tối thiểu **`500 MB VRAM`** cho KV-Cache và bộ đệm tính toán CUDA. Nếu tràn dù chỉ 50 MB sang Shared System RAM qua khe PCIe, tốc độ suy luận sẽ tụt từ `140 tok/s` xuống `< 15 tok/s` (vi phạm mục tiêu phản ứng siêu nhanh).
- **Luật 2.2:** Các model phụ trợ siêu nhẹ (`< 150M` như Router, Embedding, Audio) phải ưu tiên chạy trên **CPU i5-12500H qua tập lệnh AVX2 / ONNX INT8** để nhường trọn vẹn VRAM cho lõi sinh ngôn ngữ/thị giác.

### Luật 3: Luật Tương Thích Không Gian Toán Học Khi Gộp (Topological Compatibility Law)
- **Luật 3.1 (Đồng kiến trúc → Gộp Trọng số):** Chỉ được phép gộp trực tiếp ma trận trọng số (Weight Merging: Linear, SLERP, TIES, DARE) khi các model có **cùng kiến trúc mạng, cùng số chiều ẩn (`hidden_size`), cùng số lớp (`num_layers`), và cùng bộ từ vựng (`tokenizer/vocab`)** — lý tưởng nhất là cùng xuất phát từ một mô hình gốc (Pretrained Base).
- **Luật 3.2 (Khác kiến trúc → Cấm cộng ma trận trực tiếp):** Tuyệt đối không trộn trực tiếp trọng số giữa các họ khác nhau (VD: cấm cộng ma trận của `Qwen 0.5B` với `SmolLM2 360M` hay `Gemma 1B`). Nếu muốn hợp nhất kiến thức của các họ khác nhau vào 1 file trọng số, bắt buộc phải đi qua con đường **Chưng cất Tri thức (Knowledge Distillation)**.
- **Luật 3.3 (Khác phương thức → Hợp nhất qua Không gian Đặc trưng hoặc Router):** Các model Thị giác, Âm thanh, Encoder bắt buộc liên kết với Lõi ngôn ngữ qua **Cổng định tuyến (Gated Router)** hoặc **Lớp chiếu (Projection Adapter)**.

### Luật 4: Luật Chống Giao Thoa & Suy Thoái Dung Lượng Nhỏ (Small-Model Anti-Interference Law)
- Theo lý thuyết thông tin mạng nơ-ron, model `7B – 70B` có độ dư thừa tham số rất cao (có thể xóa ngẫu nhiên 70%–90% delta trọng số mà không mất kỹ năng). Ngược lại, model **`< 0.5B` có mật độ thông tin cực kỳ chật chội (High Parameter Density)**.
- **Hệ quả bắt buộc:**
  1. Không gộp quá **2 đến 3 model `< 0.5B`** bằng phép trộn đặc (Dense Weight Merge) cùng lúc, nếu không hiện tượng **Giao thoa Phá hủy (Destructive Interference)** sẽ làm giảm IQ của mọi kỹ năng.
  2. Khi có từ **4 kỹ năng trở lên**, bắt buộc phải chuyển sang kiến trúc **Sparse MoE (Chuyên gia thưa)** hoặc **Multi-LoRA (1 Gốc + Nhiều Adapter kỹ năng)**.

### Luật 5: Luật Ép Khuôn Đầu Ra & Cắt Bỏ Suy Luận Thừa (Zero-Waste Generation Law)
- Tốc độ phản ứng tổng thể được quyết định bởi công thức:
  $$T_{\text{total}} = T_{\text{route}} + T_{\text{prefill}} + N_{\text{tokens}} \times T_{\text{decode}}$$
- Để $T_{\text{total}}$ nhỏ nhất, không chỉ cần $T_{\text{decode}}$ nhanh mà còn phải **giảm tối đa $N_{\text{tokens}}$ (số token sinh ra)**.
- Mọi tác vụ gọi hàm, phân loại, trích xuất dữ liệu bắt buộc tắt chế độ giải thích dài dòng ("No yapping") và áp dụng **Constrained Decoding (Ép ngữ pháp CFG / JSON Schema ở mức logit)** để đảm bảo đúng định dạng 100% ngay lần sinh đầu tiên (0 lần thử lại).

### Luật 6: Luật Tồn Tại Bằng Kiểm Định (Benchmark-or-Die Law)
- Không một phép gộp model nào được chấp nhận theo cảm tính. Một bản gộp $M_{\text{merged}}$ từ hai chuyên gia $M_A$ (kỹ năng A) và $M_B$ (kỹ năng B) chỉ được coi là hợp lệ khi:
  $$\text{Score}_A(M_{\text{merged}}) \ge 0.90 \times \text{Score}_A(M_A) \quad \text{VÀ} \quad \text{Score}_B(M_{\text{merged}}) \ge 0.90 \times \text{Score}_B(M_B)$$
- Nếu điểm giữ lại tụt dưới 90%, phép gộp đặc đó bị hủy bỏ và phải chuyển sang cơ chế MoE hoặc LoRA.

---

## PHẦN III. CƠ SỞ LÝ THUYẾT VỀ CÁC PHƯƠNG PHÁP "HỢP NHẤT NHIỀU MODEL THÀNH MỘT"

Có **5 tầng lý thuyết** để biến nhiều model nhỏ thành một thực thể duy nhất, xếp từ mức độ hòa trộn sâu nhất (chung 1 ma trận) đến mức độ linh hoạt nhất (hệ thần kinh phân khu):

```
[Mức 1: Weight Merging]      --> Nhiều model cùng họ ---> 1 File Trọng số Đặc (~0.5B)
[Mức 2: Multi-Teacher KD]    --> Nhiều model khác họ ---> Chưng cất ---> 1 File Học trò (~0.5B)
[Mức 3: Sparse MoE Upcycle]  --> Nhiều model cùng họ ---> 1 File MoE (Kích hoạt ~0.6B/token)
[Mức 4: Shared Base + LoRAs] --> 1 Gốc (~0.5B) + N mảnh kỹ năng (15MB/mảnh) đổi trong < 1ms
[Mức 5: Thalamus Router]     --> 1 Cổng phản xạ (<10ms) điều khiển Lõi Text + Mắt Vision + Tai Audio
```

### 1. Lý thuyết Trộn Không Gian Trọng Số (Weight-Space Merging)
Áp dụng cho các model cùng kiến trúc xuất phát từ cùng một gốc $\theta_{\text{base}}$ (ví dụ họ `Qwen2.5-0.5B`).
- **Task Arithmetic (Số học Nhiệm vụ):** Định nghĩa "Vector Kỹ năng" của model thứ $k$ là $\tau_k = \theta_k - \theta_{\text{base}}$. Khi đó model đa năng là:
  $$\theta_{\text{merged}} = \theta_{\text{base}} + \sum_{k=1}^{K} \lambda_k \tau_k$$
- **SLERP (Spherical Linear Interpolation):** Thay vì đi theo đường thẳng làm co rút độ lớn vector trọng số, SLERP xoay trên mặt cầu cao chiều giữa 2 model $\theta_1, \theta_2$. Đây là phương pháp **tốt nhất khi gộp đúng 2 model `< 0.5B`** (ví dụ: `0.5B-Instruct` + `0.5B-Coder`).
- **TIES & DARE-TIES:** Giải quyết hai nguyên nhân gây hỏng model khi gộp: (1) Nhiễu từ các tham số thay đổi ít, và (2) Xung đột dấu (`+` ở model Code nhưng `-` ở model Chat).
  - *Lưu ý lý thuyết cho model `< 0.5B`:* Hệ số cắt tỉa mật độ (`density`) trong TIES/DARE phải đặt ở mức cao (**`0.6 – 0.85`**, tức chỉ bỏ 15%–40% nhiễu nhỏ), tuyệt đối không cắt 80%–90% như model lớn.

### 2. Lý thuyết Nâng Cấp Lên Chuyên Gia Thưa (Sparse MoE Upcycling / FrankenMoE)
Khi muốn gộp 3–4 model `0.5B` cùng họ (VD: Chat + Code + Toán + Tool) mà không muốn chúng làm mờ kiến thức của nhau:
- Các lớp **Self-Attention** và **Embedding** được trộn chung (vì chúng học cấu trúc cú pháp nền tảng).
- Các lớp **MLP / Feed-Forward Network (FFN)** — nơi chứa tri thức chuyên môn theo lý thuyết *Key-Value Memory in Transformers* — được giữ nguyên vẹn thành $E$ nhánh song song ($\text{Expert}_1 \dots \text{Expert}_E$).
- Một lớp cổng tuyến tính cực nhẹ $G(x) = \text{Softmax}(\text{Top-}k(x \cdot W_g))$ (chỉ vài triệu tham số) được đặt trước mỗi tầng MLP để chọn ra $k=1$ hoặc $k=2$ chuyên gia phù hợp nhất cho từng token.
- **Kết quả:** Tạo ra **1 file model duy nhất** (`.gguf` hỗ trợ MoE gốc), không mất mát kỹ năng, tốc độ sinh token gần như tương đương model đơn lẻ `0.5B – 0.8B`.

### 3. Lý thuyết Một Gốc – Đa Mảnh Ghép Hạng Thấp (Shared Backbone + Multi-LoRA)
Thay vì lưu $K$ bản model `0.5B` rời rạc, mỗi kỹ năng chuyên sâu được biểu diễn dưới dạng hiệu chỉnh ma trận hạng thấp (Low-Rank Adaptation):
$$W_k = W_{\text{base}} + \frac{\alpha}{r} B_k A_k \quad \text{với } r \ll d$$
- Với $r = 16$ trên model `0.5B`, mỗi kỹ năng chỉ nặng khoảng **`12 MB – 25 MB`**.
- Bạn có thể chứa **1 Base Model (`~450 MB`) + 15 Kỹ năng chuyên biệt (`15 × 20 MB = 300 MB`)** ngay trong VRAM mà chỉ tốn tổng cộng **`~750 MB VRAM`**.
- **Ưu điểm tuyệt đối:** Giao thoa giữa các kỹ năng bằng **0%**, khả năng mở rộng kỹ năng mới vô hạn mà không làm hỏng kỹ năng cũ.

### 4. Lý thuyết Chưng Cất Tri Thức Đa Thầy (Multi-Teacher Knowledge Distillation)
Nếu bắt buộc phải kết tinh năng lực của các model **khác kiến trúc** (ví dụ: văn phong tiếng Việt tự nhiên của `Gemma-3-1B`, khả năng code của `Qwen2.5-Coder-0.5B`, khả năng suy luận của `Qwen3-0.6B`) vào **đúng 1 model `< 0.5B` chạy siêu nhanh** (như `SmolLM2-360M` hoặc `Qwen2.5-0.5B`):
- Dùng các model Thầy tạo ra tập dữ liệu phản hồi + phân phối xác suất đầu ra (Logits/Hidden states) theo từng miền kỹ năng.
- Huấn luyện model Học trò tối thiểu hóa hàm mất mát kết hợp:
  $$\mathcal{L} = (1 - \alpha)\mathcal{L}_{\text{CE}}(y, p_S) + \alpha T^2 D_{\text{KL}}\left(p_T^{(k)}(T) \,\|\, p_S(T)\right)$$
  trong đó $p_T^{(k)}$ là thầy chuyên gia phụ trách miền dữ liệu thứ $k$ và $T$ là nhiệt độ làm mềm phân phối.

### 5. Lý thuyết Hệ Thần Kinh Phân Tầng (Thalamus Reflex Routing — Hệ 1 & Hệ 2)
Mô phỏng cấu trúc Đồi thị (Thalamus) của não người để kết hợp cả các giác quan không phải văn bản (Ảnh, Giọng nói) với độ trễ bằng không:
- **Hệ Phản xạ Cổng (Thalamus Router - `< 10 ms`):** Dùng một mô hình Encoder siêu nhỏ (hoặc bộ phân loại vector cosine dựa trên Embedding `< 120M` chạy ONNX trên CPU) để bóc tách tín hiệu đầu vào ngay lập tức:
  - Tín hiệu có ảnh? $\rightarrow$ Kích hoạt **Thùy Thị Giác (`SmolVLM-256M`)**.
  - Tín hiệu cần viết/sửa Code? $\rightarrow$ Kích hoạt nhánh **Code**.
  - Tín hiệu cần điều khiển máy tính / JSON? $\rightarrow$ Kích hoạt nhánh **Tool + Grammar FSM**.
  - Tín hiệu chào hỏi / lệnh cố định? $\rightarrow$ Phản xạ mẫu hoặc model `135M` trả lời trong **`< 15 ms`**.

---

## PHẦN IV. BẢN ĐỒ NGUYÊN LIỆU: CÁC MODEL SIÊU NHẸ (< 0.5B & ≤ 1B) THEO KỸ NĂNG

Dưới đây là danh mục các "viên gạch nguyên liệu" tốt nhất trong thế giới mã nguồn mở đúng chuẩn `< 0.5B` (ưu tiên 1) và `≤ 1B` (ưu tiên 2):

| Nhóm Kỹ Năng | Model Đề Xuất (Hugging Face) | Kích Thước | Ước Tính VRAM (Q4 / Q8 / INT8) | Vai Trò & Khả Năng Gộp |
| :--- | :--- | :---: | :---: | :--- |
| **1. Định tuyến & Phân loại (Reflex Router)** | `microsoft/deberta-v3-xsmall` hoặc `deberta-v3-small` | `22M – 44M` (backbone) | Chạy CPU RAM (`~90 MB`), `< 5ms` | Bộ não phân loại ý định (Intent Router) siêu tốc |
| **2. Ngữ nghĩa & Trí nhớ (Semantic / RAG)** | `intfloat/multilingual-e5-small` | `118M` | Chạy CPU ONNX (`~130 MB`), `< 8ms` | Hiểu tiếng Việt + Anh, làm Semantic Router & tìm kiếm bộ nhớ |
| **3. Phản xạ Siêu Tốc (Micro-Chat / Tóm tắt)** | `HuggingFaceTB/SmolLM2-135M-Instruct` & `360M-Instruct` | `135M` / `360M` | `~120 MB` – `~280 MB` | Phản hồi chớp nhoáng cho tác vụ đơn giản, sửa câu, phân loại nhanh |
| **4. Lõi Đa Năng & JSON (Core Generalist)** | `Qwen/Qwen2.5-0.5B-Instruct` | `494M (~0.5B)` | `~380 MB` (Q4) / `~530 MB` (Q8) | **Hạt nhân chính để Merge** (cùng kiến trúc với bản Coder & Math/LoRA) |
| **5. Suy luận Thế hệ mới (Micro-Reasoning)** | `Qwen/Qwen3-0.6B` | `~600M (0.6B)` | `~450 MB` (Q4) / `~640 MB` (Q8) | Có chế độ tắt/bật suy luận (`/no_think` phản ứng tức thì, `/think` giải bài khó) |
| **6. Lập trình (Coding Specialist)** | `Qwen/Qwen2.5-Coder-0.5B-Instruct` | `494M (~0.5B)` | `~380 MB` (Q4) / `~530 MB` (Q8) | Viết hàm, regex, SQL, sửa bug; **gộp trực tiếp (SLERP/MoE) được với Qwen2.5-0.5B** |
| **7. Hội thoại Tự nhiên (Trần 1B dự phòng)** | `google/gemma-3-1b-it` hoặc `meta-llama/Llama-3.2-1B-Instruct` | `1.0B` | `~700 MB` (Q4) | Chỉ dùng làm Teacher chưng cất hoặc chuyên gia hội thoại nếu cần vượt mức 0.5B |
| **8. Thị giác & Đọc ảnh (Vision / VLM)** | `HuggingFaceTB/SmolVLM-256M-Instruct` (hoặc `500M`) | `256M` / `500M` | `~300 MB` – `~550 MB` | Nhìn ảnh, mô tả giao diện, đọc chữ cơ bản dưới ngưỡng 0.5B |
| **9. Thính giác (Speech-to-Text / ASR)** | `openai/whisper-tiny` (hoặc `faster-whisper-tiny`) | `39M` | `~80 MB` (INT8 CPU/GPU) | Nghe lệnh giọng nói thời gian thực |
| **10. Phát âm (Text-to-Speech / TTS)** | `hexgrad/Kokoro-82M` | `82M` | `~160 MB` | Tổng hợp giọng nói cực nhẹ, độ trễ thấp |

---

## PHẦN V. KIẾN TRÚC ĐÍCH ĐỀ XUẤT: "CHIMERA-0.5B" (KẾT HỢP LÝ THUYẾT TỐI ƯU)

Để thỏa mãn cả mong muốn **"hợp nhiều model kỹ năng thành một"** lẫn quy luật toán học và giới hạn **`2.1 GB VRAM`** trên máy bạn, thiết kế chuẩn xác nhất theo lý thuyết là **Kiến trúc Hợp Nhất Hai Tầng (Dual-Stage Unified Architecture)**:

```
                         [ Tín hiệu đầu vào: Văn bản / Ảnh / Giọng nói ]
                                                │
                                                ▼
                 ┌─────────────────────────────────────────────────────┐
                 │  TẦNG 0: ĐỒI THỊ PHẢN XẠ (THALAMUS ROUTER < 10ms)   │
                 │  Encoder ~44M-118M (ONNX INT8 trên CPU i5-12500H)   │
                 │  Phân loại ý định + Chọn chế độ ép khuôn (Grammar)  │
                 └──────────┬───────────────────────────┬──────────────┘
                            │                           │
            (Tác vụ Ngôn ngữ / Code / Tool / Logic)     │ (Tác vụ Nhìn ảnh / Âm thanh)
                            │                           │
                            ▼                           ▼
      ┌─────────────────────────────────────────┐   ┌──────────────────────────────────┐
      │   TẦNG 1A: LÕI HỢP NHẤT (~0.5B - 0.8B)  │   │ TẦNG 1B: GIÁC QUAN NGOẠI VI      │
      │   (Nằm thường trực trên GPU RTX 3050)   │   │ - Thị giác: SmolVLM-256M (~350MB)│
      │                                         │   │ - Nghe: Whisper-Tiny 39M (CPU)   │
      │  * Gốc đã Merge (SLERP / DARE-TIES)     │   │ - Nói: Kokoro-82M (CPU/GPU)      │
      │    giữa Qwen2.5-0.5B-Instruct           │   └────────────────┬─────────────────┘
      │    + Qwen2.5-Coder-0.5B-Instruct        │                    │
      │  * Hoặc FrankenMoE 3x0.5B / Multi-LoRA: │◄───────────────────┘
      │    [+LoRA JSON/Tool] [+LoRA Tiếng Việt] │     (Truyền đặc trưng/mô tả về Lõi)
      │    [+LoRA Toán/Logic]                   │
      └─────────────────────┬───────────────────┘
                            │
                            ▼
             [ Bộ lọc Grammar / FSM (JSON / Text) ]
                            │
                            ▼
               [ Phản hồi đầu ra (< 50ms TTFT) ]
```

### Bảng Kiểm Toán Ngân Sách Bộ Nhớ (Chứng minh tuân thủ Luật 2):
- **Router + Embedding (`ONNX INT8`):** Chạy trên **RAM CPU** (`~220 MB RAM` / `0 MB VRAM`).
- **Lõi Ngôn ngữ–Code–Tool Hợp nhất (`~0.5B` ở mức `Q8_0` nét cao, hoặc MoE `3x0.5B` ở mức `Q4_K_M`):** Tốn **`~550 MB – 950 MB VRAM`**.
- **Thùy Thị giác (`SmolVLM-256M`):** Tốn **`~350 MB VRAM`**.
- **KV-Cache (Context 4096 tokens) + CUDA Runtime:** Tốn **`~450 MB VRAM`**.
- **Tổng VRAM tiêu thụ:** **`~1.35 GB – 1.75 GB VRAM`** $\ll$ **Giới hạn an toàn `2.10 GB VRAM`** (Còn dư gần 1 GB VRAM an toàn trên RTX 3050!).

---

## PHẦN VI. LỘ TRÌNH THỰC THI 5 GIAI ĐOẠN (EXECUTION ROADMAP)

### Giai đoạn 1: Xây Dựng Phòng Thí Nghiệm & Thước Đo Chuẩn (Benchmark Harness)
- Thiết lập cấu trúc thư mục chuẩn: `configs/`, `models/raw/`, `models/merged/`, `models/gguf/`, `router/`, `benchmarks/`.
- Tạo bộ bài test tự động siêu gọn (chạy xong trong 60 giây) chấm 5 trục:
  1. **Tốc độ:** TTFT (ms) và Tokens/sec.
  2. **Hội thoại & Tiếng Việt:** Độ mạch lạc, đúng ngữ pháp.
  3. **Coding:** Sinh hàm Python/JS chạy pass test đơn vị.
  4. **Tool/JSON:** Tỷ lệ xuất JSON hợp lệ 100% đúng schema.
  5. **Logic ngắn:** Toán đố & phân loại điều kiện.

### Giai đoạn 2: Tuyển Chọn & Kiểm Chứng Nguyên Liệu Đơn (`< 0.5B – 0.6B`)
- Tải và chạy đo điểm chuẩn gốc (Baseline) của các model nguyên liệu:
  - `Qwen2.5-0.5B-Instruct`
  - `Qwen2.5-Coder-0.5B-Instruct`
  - `Qwen3-0.6B`
  - `SmolLM2-360M-Instruct` / `135M-Instruct`
- Ghi nhận điểm số từng kỹ năng riêng lẻ để làm mốc kiểm tra cho **Luật 6**.

### Giai đoạn 3: Thí Nghiệm Hợp Nhất Trọng Số (Weight Merging vs. MoE vs. Multi-LoRA)
- **Thí nghiệm 3A (Dense Merge - `mergekit`):** Gộp `Qwen2.5-0.5B-Instruct` + `Qwen2.5-Coder-0.5B-Instruct` bằng `SLERP` (tỷ lệ trượt theo tầng: các tầng đầu giữ ngôn ngữ chung, các tầng giữa thiên về logic/code, các tầng cuối giữ định dạng hội thoại) và `DARE-TIES` (`density = 0.75`).
- **Thí nghiệm 3B (Sparse MoE - `mergekit-moe`):** Đóng gói các model cùng họ `0.5B` thành 1 model MoE kích hoạt `top_k = 2` với hidden-state router.
- **Thí nghiệm 3C (LoRA Grafting):** Gắn/trích xuất thêm các bản tinh chỉnh kỹ năng (Function Calling, Tiếng Việt, Suy luận) lên trên Lõi thắng cuộc của 3A/3B.
- Đối chiếu kết quả qua bài test Giai đoạn 1 → Giữ lại cấu hình đạt điểm cao nhất mà không vi phạm Luật 6.

### Giai đoạn 4: Nén Tốc Độ Cực Đại (Quantization & Constrained Engine)
- Chuyển đổi model hợp nhất sang định dạng **`GGUF`** (`Q8_0` cho model 0.5B đơn vì `Q8_0` trên 0.5B giữ gần 99.9% trí thông minh mà chỉ tốn ~530 MB; hoặc `Q4_K_M` cho bản MoE).
- Tích hợp `llama-cpp-python` với GPU offloading toàn bộ các lớp (`n_gpu_layers = -1`), bật Flash Attention và bộ ép khuôn JSON Grammar.

### Giai đoạn 5: Lắp Ghép Hệ Thần Kinh Đồi Thị (Router + Giác Quan Ngoại Vi)
- Lắp đặt tầng Router `< 10ms` trên CPU (dùng vector ngữ nghĩa hoặc bộ phân loại nhẹ) đứng trước Lõi GGUF.
- Ghép nối nhánh Thị giác (`SmolVLM-256M`) và nhánh Âm thanh (nếu kích hoạt) vào chung **1 giao diện điều khiển thống nhất (Unified Fast-Inference Engine)**.

---

## PHẦN VII. TÓM TẮT QUY TẮC VÀNG KHI VẬN HÀNH DỰ ÁN

1. **Dưới 0.5B là vua tốc độ, 1B là biên giới cuối cùng.**
2. **Cùng họ kiến trúc $\rightarrow$ Gộp bằng `SLERP` (2 model) hoặc `MoE / Multi-LoRA` ($\ge 3$ model).**
3. **Khác họ kiến trúc / Khác giác quan $\rightarrow$ Gộp bằng `Router < 10ms` hoặc `Chưng cất (Distillation)`, tuyệt đối không cộng ma trận bừa bãi.**
4. **Luôn giữ tổng VRAM dưới `2.1 GB`** để mọi phản xạ diễn ra hoàn toàn bên trong nhân Tensor/CUDA của RTX 3050.
5. **Luôn dùng Grammar/Schema ép đầu ra** để model nhỏ không tốn một mili-giây nào sinh chữ thừa.
