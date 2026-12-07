# LAB 21 · Báo cáo (1 trang)

Nhóm: Nguyễn Vũ Khanh (cá nhân) · Máy: Colab A100-SXM4-80GB · Adapter: live do nhóm train
Đường: LogiX · Model: Qwen/Qwen3-0.6B
Repo: K5-L3A-Track3-Day21-NguyenVuKhanh-2A202603427-LoRASFT · Thành viên và đóng góp: xem `TEAM.md`
Link adapter / GGUF: Adapter: https://drive.google.com/drive/folders/1zEmO2VSVSxq5kE1tdUfaFfw68785ZE_P?usp=sharing | GGUF: https://drive.google.com/drive/folders/1FQBArda1mCMNJX2YsECd_A6Ry73UVWEl?usp=sharing · Công cụ AI đã dùng: Antigravity

## 1 · Mask audit
Chỉ quyết định cuối (`<tool_call>…</tool_call><|im_end|>`, 37 / 1,194 token = 3.1% ở mẫu `A-0002`) được tính loss. Toàn bộ system prompt, câu hỏi người dùng, lượt trước và `<tool_response>` bị loại khỏi loss vì tool result là observation từ môi trường, tránh dạy model tự bịa kết quả tool.

## 2 · Train
Config: r=16, α=32, all-linear, lr=2e-4, 1 epoch · rows: 1,040 · thời gian: 4.5 phút.
Train loss giảm từ 0.6791 (step 5) xuống 0.0042 (step 130) cho thấy adapter khớp tốt dữ liệu train, nhưng loss giảm chưa chứng minh model làm đúng task trên dev nên không dùng loss để chọn hay kết luận chất lượng adapter.

## 3 · Base vs adapted trên cùng dev task / benchmark item IDs (k = 3)

| | prompt | pass^k | tokens / solved |
|---|---|---|---|
| base (prompt tốt nhất) | few | 0.25 | 13565 |
| adapted | zero | 0.97 | 3430 |
| regression: contract còn lại | base → adapted | 0.18 → 0.30 | |

Kết luận: LoRA SFT thắng vượt trội prompt mạnh nhất của base (`few`) trên contract `tool` (`pass^k` tăng từ 0.25 lên 0.97 trên cùng 60 dev task, `k = 3`), đồng thời giảm lượng token tiêu tốn mỗi task giải được từ 13,565 xuống 3,430 (~4×) và không gây tụt điểm regression trên contract `sql` (tăng từ 0.18 lên 0.30).

## 4 · Export
| file | MB | pass^k |
|---|---|---|
| trước export (HF) | — | 0.97 |
| n21-f16.gguf | 1198.2 | 0.98 |
| n21-Q8_0.gguf | 639.4 | 0.98 |
| n21-Q4_K_M.gguf | 396.7 | 0.92 |

Export sang `n21-f16.gguf` và `n21-Q8_0.gguf` không làm mất điểm (`0.98` so với `0.97` trước export), còn `n21-Q4_K_M.gguf` giảm nhẹ xuống `0.92` do lượng tử hoá 4-bit để đổi lấy kích thước gọn hơn (`396.7 MB`). Chat template đã được nhúng đầy đủ trong GGUF (`template_in_gguf: true`) và chạy lại trên cùng 60 dev task IDs.

## 5 · Điều chúng tôi chưa chắc
Phép đo mới kiểm chứng trên 60 dev task mỗi contract với `k = 3` và một seed cố định (`seed = 21`); ngoài ra, điểm trước export chạy bằng HFBackend (`bf16` trên A100) còn GGUF chạy qua `llama-server`, nên chênh lệch nhỏ giữa `0.97` và `0.98` có thể chịu ảnh hưởng của backend và ngẫu nhiên sampling (`temperature = 0.7`).
