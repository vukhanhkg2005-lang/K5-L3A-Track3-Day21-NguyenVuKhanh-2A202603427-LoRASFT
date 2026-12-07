# LAB 21 · Báo cáo (1 trang)

Nhóm: Nguyễn Vũ Khanh (cá nhân) · Máy: Colab A100-SXM4-80GB · Adapter: live do nhóm train
Đường: LogiX · Model: Qwen/Qwen3-0.6B
Repo: K5-L3A-Track3-Day21-NguyenVuKhanh-2A202603427-LoRASFT · Thành viên và đóng góp: xem `TEAM.md`
Link adapter / GGUF: Adapter: https://drive.google.com/drive/folders/1zEmO2VSVSxq5kE1tdUfaFfw68785ZE_P?usp=sharing | GGUF: https://drive.google.com/drive/folders/1FQBArda1mCMNJX2YsECd_A6Ry73UVWEl?usp=sharing · Công cụ AI đã dùng: Antigravity

## 1 · Mask audit
Chỉ quyết định cuối (`<tool_call>…</tool_call><|im_end|>`, 37 / 1,194 token = 3.1% ở mẫu `A-0002`) được tính loss. Toàn bộ system prompt, câu hỏi người dùng, lượt trước và `<tool_response>` bị loại khỏi loss vì tool result là observation từ môi trường, tránh dạy model tự bịa kết quả tool.

## 2 · Train
Config: r=16, α=32, all-linear, lr=2e-4, 1 epoch · rows: 1,040 · thời gian: 4.5 phút.
Dữ liệu được tách theo `task_id` với 360 train / 60 dev cho mỗi contract (`tool` và `sql`, overlap = 0); từ 1,058 trajectory lọc còn 782 PASS và 727 sau bỏ trùng, tạo 1,040 decision rows của `tool` để train và giữ `sql` (60 dev task) làm regression check. Train loss giảm từ 0.6791 (step 5) xuống 0.0042 (step 130) cho thấy adapter khớp tốt dữ liệu train, nhưng loss giảm chưa chứng minh model làm đúng task trên dev nên không dùng loss để chọn hay kết luận chất lượng adapter.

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

Export sang `n21-f16.gguf` và `n21-Q8_0.gguf` giữ được mức `pass^k = 0.98` trên tập dev (so với `0.97` trước export), còn `n21-Q4_K_M.gguf` (`396.7 MB`) được quan sát giảm xuống `0.92` trên tập dev; mức chênh lệch này không nên quy toàn bộ cho lượng tử hoá 4-bit vì khác biệt backend (`HFBackend` vs `llama-server`) và ngẫu nhiên sampling (`temperature = 0.7`) cũng có thể ảnh hưởng. Chat template đã nằm trong GGUF (`template_in_gguf: true`) và chạy lại trên cùng 60 dev task IDs. Đối chứng local trên `n21-Q8_0.gguf` (60 dev task, k = 3, `results/bonus_template_kwargs/`): gửi `{"enable_thinking": false}` đạt `pass^3 = 0.97` (`pass^1 = 0.98`, `3,473` tok/solved), còn `--no-template-kwargs` (`{}`) giảm còn `pass^3 = 0.18` (`pass^1 = 0.35`, `5,049` tok/solved, format `0.87`). Nguyên nhân quan sát từ log là khi gửi `{}` chat template bật mặc định chế độ thinking (`292/292` call sinh `reasoning_content`), làm `116` lượt chạm trần `160` token (`finish_reason=length`) trước khi kịp hoàn tất tool-call/trả lời cuối (`101` trial thiếu câu trả lời cuối) và sai khác chế độ non-thinking lúc train.

## 5 · Điều chúng tôi chưa chắc
Phép đo mới kiểm chứng trên 60 dev task mỗi contract (`k = 3`, `temperature = 0.7`): lần train được báo cáo dùng `seed = 21` (`train_meta.json`), còn lúc đánh giá seed thay đổi theo lượt/batch trong `labkit/evaluate.py` (`1000 * step + i`) và `labkit/generate.py` (`seed * 1009 + index` ở `ServerBackend`), nên chưa đo độ biến thiên giữa nhiều seed train khác nhau. Ngoài ra, điểm trước export chạy bằng HFBackend (`bf16` trên A100) còn GGUF chạy qua `llama-server`, nên chênh lệch nhỏ giữa `0.97` và `0.98` có thể chịu ảnh hưởng của backend và ngẫu nhiên sampling.
