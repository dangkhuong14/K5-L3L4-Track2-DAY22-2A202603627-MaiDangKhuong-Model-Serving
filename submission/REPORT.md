# LAB 22 · Đo cấu hình phục vụ Trợ lý Vận hành LogiX‑VN

**Mai Đăng Khương — 2A202603627**

Tôi đo ngày 08/12/2026 trên Windows 11 x64, Intel Core i7-9750H, RAM 16 GiB và NVIDIA GeForce GTX 1650 (4 GiB VRAM, driver 576.88). Tôi dùng llama.cpp b12977 (`1579b0254`, Vulkan), chọn GTX 1650 qua `LLAMA_ARG_DEVICE=Vulkan0` cho `llama-server` và `llama-perplexity`. Tôi dùng hai bản Qwen3-1.7B GGUF đã có trên máy.

## Khuyến nghị

Tôi chọn llama.cpp b12977 (Vulkan), `Qwen3-1.7B-Q4_K_M.gguf` và `-np 2` để thử nghiệm có giám sát với workload đã đo, trong giới hạn 4.096 token mỗi slot. Cấu hình đạt knee **2,052 req/s** và goodput **1,737 req/s**, với TTFT p95 1,392 giây và ITL p95 27,0 ms. Q4_K_M qua hai cửa đã đo, với tỷ lệ trùng token đứng đầu cao hơn ngưỡng 0,49 điểm phần trăm. Q8_0 cũng qua hai cửa này và đạt knee 0,821 req/s ở 1 slot. Tôi giữ khâu duyệt của nhân viên cho tác vụ COD vì cả hai bản đều sai ba câu thuộc nhóm này.

**Điều kiện trước khi triển khai chính thức.** Cửa 2 còn chờ kiểm chứng. Tôi cần chạy phép thử truy xuất thông tin trong context dài ở độ dài cam kết trước khi triển khai chính thức. Số đo SLO ở đây áp dụng cho workload thử nghiệm với 4.096 token mỗi slot.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | `Qwen3-1.7B-Q4_K_M.gguf` · qua cửa 1 và 3 | `results/quant.json` |
| Số slot (`-np`) | 2 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 2,052 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 giây · ITL p95 ≤ 100 ms | Mục 4 |

## 1 · KV calculator

Với attention chuẩn, tôi tính `2 × layers × kv_heads × head_dim × bytes/element`. Hệ số 2 là hai tensor K và V. `f16` dùng 2 byte/phần tử. `q8_0` dùng 34 byte mỗi block 32 phần tử, gồm 32 giá trị 8 bit và một hệ số FP16. Công thức từ chối các config hybrid, MLA và sliding window thuộc các trường hợp đã nhận diện trong mã.

| Config | Lớp | KV head | Head dim | `f16` byte/token | MiB ở 4.096 token |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 28 | 8 | 128 | 114.688 | 448 |
| Qwen3-1.7B | 28 | 8 | 128 | 114.688 | 448 |
| Qwen3-4B | 36 | 8 | 128 | 147.456 | 576 |
| Qwen3-8B | 36 | 8 | 128 | 147.456 | 576 |
| Qwen3-14B | 40 | 8 | 128 | 163.840 | 640 |

Trên `Qwen3-1.7B-Q4_K_M.gguf`, `-c 4096 -np 1 -v`, tôi đối chiếu dòng cấp phát thực sau lượt dò bộ nhớ. Kết quả `f16` là 448,00 MiB và `q8_0` là 238,00 MiB, cả hai lệch 0,00% so với tính toán. `q8_0` bật Flash Attention và giảm 210 MiB KV, tương đương 46,875%. Số MiB này chỉ tính KV cache. [Số liệu KV](../results/kv.json)

## 2 · Thứ tự prompt

**Dự đoán trước khi chạy.** A sẽ có TTFT trung vị thấp nhất vì khối system và tool schema tạo một tiền tố ổn định. Tôi dự đoán B sẽ phải tính lại gần hết khối này khi thời gian ở đầu đổi, và `--cache-reuse 256` chỉ giúp nếu engine có thể ghép lại khối phía sau token đã đổi.

Tôi dùng Q4_K_M với `-c 8192 -np 1`, sinh tối đa 8 token, chạy một lượt làm nóng riêng rồi đo 20 lượt mỗi biến thể. Các biến thể dùng cùng chuỗi câu hỏi và mốc giờ. Độ lệch chuẩn mẫu của TTFT được tính trên 20 lượt đo sau khi làm nóng.

| Bố cục | `--cache-reuse` | TTFT trung vị (ms) | TTFT trung bình ± độ lệch chuẩn (ms) | `prompt_n` trung vị | `cache_n` trung vị |
|---|---:|---:|---:|---:|---:|
| A · Khối cố định ở đầu | 0 | 102 | 146 ± 191 | 42,5 | 2.990 |
| B · Giờ ở đầu | 0 | 3.725 | 3.750 ± 149 | 3.018,5 | 14 |
| B · Giờ ở đầu | 256 | 3.611 | 3.655 ± 147 | 3.018,5 | 14 |

A có TTFT thấp hơn khoảng 36,6 lần so với B ở `reuse 0`. Cả hai phép đo B có cùng số token cache và số token tính lại ở trung vị. Giờ thay đổi làm khớp prefix dừng ở khoảng 14 token. Trong phiên bản này, cơ chế ghép đoạn có thể trượt qua phần dư ở cache khi prompt mới cắt một đoạn cũ. Token giờ mới vẫn chặn việc ghép phần cố định phía sau. [Số liệu từng lượt](../results/prompt_order.json)

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Tôi chốt ngưỡng trước khi đo trong `gate.json`. Mean KLD phải ≤ 0,05 và tỷ lệ trùng token đứng đầu phải ≥ 90%. Điểm LogiX được giảm tối đa 5 điểm phần trăm so với Q8_0, tương đương mất tối đa một câu đúng trên 30 tác vụ. Hai điều kiện đầu giới hạn mức thay đổi của phân phối và token được chọn khi giải mã tham lam. Điều kiện cuối kiểm tra trực tiếp khả năng trả lời tác vụ vận hành.

Tôi chạy `llama-bench --device Vulkan0 -p 512 -n 128 -r 5` cho từng GGUF, báo cáo trung bình ± độ lệch chuẩn. Với 30 tác vụ tiếng Việt, tôi dùng prompt ngắn, nhiệt độ 0, seed 0 và tối đa 32 token. Bộ chấm trích đáp án rồi đối chiếu với tập đáp án chấp nhận của từng câu.

Tôi tạo logits gốc từ bản Qwen3-1.7B BF16 đã đối chiếu SHA‑256. Hai bản quant dùng chung 8 chunk × 512 token lấy từ `data/logix/kld_text.txt`. Tôi dùng `llama-perplexity --kl-divergence` để đo mean KLD, tỷ lệ trùng token đứng đầu và `PPL(quant)/PPL(BF16)`. [Bản GGUF BF16](https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/blob/main/Qwen3-1.7B-BF16.gguf)

| Bản quant | Kích thước (GiB) | pp512 (token/s) | tg128 (token/s) | LogiX |
|---|---:|---:|---:|---:|
| `Qwen3-1.7B-Q4_K_M.gguf` | 1,03 | 1.054,8 ± 1,8 | 80,0 ± 0,5 | 21/30 (70%) |
| `Qwen3-1.7B-Q8_0.gguf` | 1,71 | 813,9 ± 7,4 | 54,4 ± 0,3 | 21/30 (70%) |

Trên GTX 1650 với Vulkan, Q4_K_M nhanh hơn Q8_0 khoảng 29,6% ở prefill và 47,2% ở decode. Lợi thế lớn hơn ở decode, còn prefill cũng tăng rõ trên cấu hình này.

**Cửa 3 có khả năng phân biệt hạn chế trên bộ 30 câu.** Cả hai bản đạt 21/30 (70%). Trong bốn câu có kết quả đúng/sai khác nhau, mỗi bản đúng hai câu. Điểm tổng vì vậy không giúp xếp hạng hai bản. Cả hai cùng sai ba câu COD. Với bộ thử này, việc chọn Q4_K_M dựa vào lợi thế tốc độ và tải phục vụ sau khi đã đạt các ngưỡng chất lượng của lab.

| Bản quant | Mean KLD | Trùng token đầu | Tỷ lệ PPL | Chênh điểm LogiX so với Q8_0 | Kết quả cửa 1 và 3 |
|---|---:|---:|---:|---:|---|
| Q4_K_M | 0,018360 | 90,490% | 1,016366 | 0 điểm % | Qua |
| Q8_0 | 0,001391 | 96,961% | 1,001475 | 0 điểm % | Qua |

Q8_0 giữ phân phối gần BF16 hơn. Với Q4_K_M, mức trùng token đầu 90,490% nằm sát ngưỡng 90%, nên kết quả gate cần được kiểm lại nếu đổi dữ liệu đầu vào. [Số liệu và đáp án từng câu](../results/quant.json)

![Quant ladder](../results/quant.svg)

## 4 · Knee

**SLO ghi trước khi đo.** TTFT p95 ≤ 2 giây và ITL trung bình mỗi request ≤ 100 ms, kiểm ở phân vị 95 trên mỗi mức tải. Tôi dự đoán 2 slot có thể đẩy knee lên so với 1 slot, còn 4 slot có thể làm tăng ITL khi nhiều lượt cùng decode.

Tôi làm nóng từng slot bằng hai đợt request đồng thời, dùng chung phần đầu của prompt và tắt bộ cache prompt trong RAM để phép đo dựa trên KV theo slot. Mỗi mức có 20 request open-loop. Tôi dùng chung chuỗi khoảng cách Poisson (seed `22`), chuỗi câu hỏi và độ dài đầu ra 32 token (`ignore_eos`) ở mọi mức. Tôi giữ context 4.096 token mỗi slot (`-c = 4096 × -np`). Knee là mức tải cao nhất trong dãy liên tiếp thỏa hai ngưỡng phân vị và tiêu chí ổn định của bộ đo.

**Q4_K_M.** Mỗi ô có TTFT p95 (giây) / ITL p95 (ms). ITL p95 lấy trên ITL trung bình của từng request. Dấu `*` đánh dấu điểm bộ đo xếp là hàng chờ không ổn định.

| Tải (req/s) | 1 slot | 2 slot | 4 slot |
|---:|---:|---:|---:|
| 0,821 | 1,103 / 17,1 | 0,782 / 29,0 | 5,974 / 196,3 |
| 1,231 | 1,398 / 16,8 | 1,007 / 27,7 | 12,067 / 249,9 |
| 1,641 | 1,986 / 16,9 | 1,151 / 26,8 | 7,541 / 133,3* |
| 2,052 | 3,274 / 16,8* | 1,392 / 27,0 | 10,604 / 156,3* |
| 2,462 | 4,298 / 17,4* | 2,170 / 27,0 | — |
| 3,283 | — | 3,395 / 27,1* | — |
| 4,103 | — | 4,537 / 27,6* | — |

Knee từ 1 lên 2 slot tăng từ 1,641 lên 2,052 req/s. Goodput tại hai điểm tăng từ 1,309 lên 1,737 req/s. Ở cùng tải nhẹ 0,821 req/s, ITL trung vị lần lượt là 17, 26 và 137 ms cho 1, 2 và 4 slot. Bốn slot đã vượt cả hai ngưỡng ngay ở mức thấp nhất đã đo. [Số liệu Q4_K_M](../results/sweep.json)

![Knee của Q4_K_M](../results/sweep.svg)

**Q8_0.** Tôi dùng lại cùng dãy rate và cách làm nóng để có phương án phục vụ đo được nếu Q4_K_M trượt gate.

| Tải (req/s) | 1 slot | 2 slot | 4 slot |
|---:|---:|---:|---:|
| 0,821 | 1,546 / 22,5 | 2,598 / 60,7 | 10,071 / 222,7 |
| 1,231 | 2,365 / 22,4 | 4,675 / 60,6 | 17,211 / 227,1* |
| 1,641 | 4,365 / 22,7* | 7,091 / 61,2* | 18,702 / 225,6* |
| 2,052 | 5,939 / 22,5* | 10,878 / 92,9* | 20,878 / 218,6* |

Q8_0 đạt knee 0,821 req/s ở 1 slot, goodput 0,793 req/s. Ở cùng mức tải nhẹ, ITL trung vị tăng từ 22 lên 56 rồi 195 ms khi thêm slot. Hai và bốn slot vượt SLO TTFT ngay ở mức thấp nhất đã đo. Các giới hạn này áp dụng cho dãy rate đã thử. [Số liệu Q8_0](../results/sweep_q8.json)

![Knee của Q8_0](../results/sweep_q8.svg)

## Giới hạn

- Tôi đo Qwen3-1.7B, llama.cpp b12977 và Vulkan trên một máy. Bản 8B, engine khác hoặc cấu hình chia GPU khác cần phép đo riêng.
- Mỗi mức tải có 20 request và một seed. Với cỡ mẫu này, p95 là giá trị lớn thứ hai, nên các lần đến dồn và quá trình làm nóng có thể làm knee dịch chuyển. Các request dùng chung khoảng 3.000 token đầu và đầu ra 32 token. Prefix lạnh, lịch sử dài hoặc câu trả lời dài hơn có thể cho knee thấp hơn.
- ITL là khoảng cách giữa những sự kiện streaming có nội dung tại client. Các điểm tải 4 slot cho thấy chi phí lớn trên máy này, song phép đo không tách riêng ảnh hưởng của lượng VRAM, lập lịch và phần tính toán trên CPU.
- Tập LogiX là dữ liệu tổng hợp và chỉ có 30 câu. Mức 70% và lỗi COD cho thấy cần rà soát câu trả lời trong nghiệp vụ thật.
- Phép đo KLD chỉ bao phủ 8 đoạn văn bản LogiX, nên ngưỡng này cần được kiểm lại trên dữ liệu sát lưu lượng thật trước khi mở rộng triển khai.
