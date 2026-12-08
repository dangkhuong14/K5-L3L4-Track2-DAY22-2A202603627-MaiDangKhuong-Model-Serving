# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

**Mai Đăng Khương — 2A202603627**

## Khuyến nghị

[điền 2–3 câu: dùng engine nào, bản quant nào, mấy slot (-np); throughput hoặc goodput tại knee dưới SLO; bản đó qua gate hay không.]

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | [điền tên file] | `results/quant.json` |
| Số slot (-np) | [điền] | `results/sweep.json` |
| Knee dưới SLO (req/s) | [điền] | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ [điền] s · ITL ≤ [điền] ms | |

## 1 · KV calculator

[điền: bytes/token của ba config, công thức đã dùng, và so sánh với số llama-server báo ở cùng -c. Lệch bao nhiêu, vì sao.]

## 2 · Thứ tự prompt

**Dự đoán trước khi chạy.** A sẽ có TTFT trung vị thấp nhất vì khối system và tool schema tạo một tiền tố ổn định. Tôi dự đoán B sẽ phải tính lại gần hết khối này khi thời gian ở đầu đổi, và `--cache-reuse 256` chỉ giúp nếu engine có thể ghép lại khối phía sau token đã đổi.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo): [điền ba ngưỡng và một câu lý do]

[điền: bảng kích thước, tg t/s ± độ lệch, pp t/s, mean KLD, same-top %, điểm tiếng Việt, qua/trượt gate. Quant tăng tốc pha nào, không tăng tốc pha nào?]

![Quant ladder](../results/quant.svg)

## 4 · Knee

**SLO ghi trước khi đo.** TTFT p95 ≤ 2 giây và ITL trung bình mỗi request ≤ 100 ms, kiểm ở phân vị 95 trên mỗi mức tải. Tôi dự đoán 2 slot có thể đẩy knee lên so với 1 slot, còn 4 slot có thể làm tăng ITL khi nhiều lượt cùng decode.

[điền: p95 TTFT theo rate cho từng -np, knee của từng đường, đổi lại ITL thế nào khi thêm slot.]

![Knee](../results/sweep.svg)

## Giới hạn

[điền: điều gì có thể làm số của bạn sai hoặc không áp dụng được ở nơi khác: máy đang chạy app khác, số lần lặp, model nhỏ hơn đề, tập văn bản KLD nhỏ, task tiếng Việt chỉ 30 câu…]
