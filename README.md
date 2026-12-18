# coprune-lab

Mô phỏng prune expert theo cửa sổ verify trong speculative decoding
cho MoE thưa, cảm hứng từ *LuckySpec: Window-Aware Expert Pruning for
Speculative Decoding in Sparse Mixture-of-Experts Models*
([arXiv:2612.19204](https://arxiv.org/abs/2612.19204), nộp 11/12/2026).
Bài báo: CoPrune giữ top-k_min expert lõi mỗi token, tái dùng expert
lõi trong cửa sổ với chi phí fetch biên 0, chọn expert còn lại theo
utility routing chuẩn hoá gộp toàn cửa sổ rồi renormalize giữ tổng
trọng số; DriftGuard nới acceptance bằng ledger log-prob bị chặn
O(1) bộ nhớ. Trên Qwen3.8-125B (512 expert, top-10), pruning đơn thuần
tăng throughput decode 18,7–20,1% với accuracy gần nguyên.

Đây là mô hình đồ chơi toán thuần (Python thuần, không model thật),
không tái lập số liệu của bài báo: cửa sổ W token, E=512 expert,
top-10, chủ đề ẩn chung + nhiễu router, trọng số routing suy giảm
theo hạng (alpha=1), ngân sách B expert phân biệt cho cả cửa sổ.

## Phát hiện chính

- **Hợp expert phình nhanh nhưng dưới tuyến tính — và độ tương quan
  routing quyết định tất cả.** W=8: union 47,2 (nhiễu 0,5) → 50,3
  (nhiễu 1,0) → 66,3 (nhiễu 2,0); W=32: 63,8 → 81,2 → 179,4. Cùng
  một ngân sách B=32, mass giữ được rơi 0,901 → 0,789 khi nhiễu
  0,5 → 2,0. Pruning cửa sổ là kỹ thuật của chế độ routing tương
  quan cao; routing gần độc lập thì union ≈ W·k và không ngân sách
  nào cứu được mass.
- **Mass trung bình gần như không phụ thuộc k_min.** Ở mọi ngân sách
  16–48, mass giữ được chênh ≤0,01 giữa k_min=0 và k_min=6: chọn
  residual theo utility gộp đã tự chọn gần đúng tập lõi. Giá trị của
  bảo đảm lõi nằm ở token tệ nhất, không ở trung bình: worst-token
  mass đạt đỉnh ở k_min trung gian (B=16: 0,500 tại k=0 → 0,544 tại
  k=2; B=24: 0,670 → 0,688 tại k=3).
- **Bảo đảm lõi vỡ lặng lẽ khi hợp lõi vượt ngân sách.** Hợp lõi
  W=8 lớn dần 7,5 (k_min=1) → 14,3 (2) → 20,5 (3) → 26,3 (4) → 35,9
  (6) so với union đầy đủ 50,6. Với B=16, k_min≥3 bị cắt lõi 100%
  số cửa sổ; B=24, k_min=4 cắt 86%; B=32, k_min=6 cắt 93% — và khi
  đã cắt, kết quả quay về đúng lựa chọn aggregate thuần (k_min=0).
  k_min phải chọn theo ngân sách, không chọn cố định: k_min tối ưu
  cho worst-token ≈ ngân sách chia ~8 ở W=8 trong mô hình này.
- **Utility gộp thắng rõ ở mass trung bình, thua nhẹ ở worst-token.**
  B=32, k_min=2: aggregate mean 0,884 / worst 0,793; max-weight
  0,872 / 0,800; round-robin công bằng theo token 0,869 / 0,777;
  random 0,794 / 0,666. Chia sẻ expert giữa token là nguồn lợi
  chính (+9 điểm so với random), công bằng round-robin không mua
  được worst-token tốt hơn.
- **Độ lệch trọng số routing là biến bậc nhất.** Alpha 0 → 2 (trọng
  số phẳng → tập trung hạng đầu): mass giữ được ở B=32 đi 0,766 →
  0,969. Model routing càng "tự tin" (trọng số dồn vào top hạng)
  càng prune được sâu mà không mất mass.
- **Speedup bị chặn bởi tỉ lệ chi phí fetch.** Union 50 → B=32:
  speedup bước verify 1,18× khi fetch rẻ (0,1) → 1,47× (fetch=1) →
  1,53× (fetch=3), trần lý thuyết 50/32=1,56×. Mức +18,7–20,1% của
  bài báo khớp chế độ fetch chiếm phần vừa của bước verify, không
  cần giả định cực đoan. Batch 8 sequence × W=4: union 209 expert,
  prune mỗi sequence về 24 còn 163 expert phân biệt tổng — lợi ích
  loãng dần theo batch vì các sequence ít chia sẻ expert.
- **Ledger DriftGuard chặn được tốc độ deficit dài hạn, giá là
  acceptance.** 20.000 bước, cap=3, decay=0,95: guard nhận thêm
  4.345 token so với strict (always-relax: 5.557) nhưng deficit/bước
  0,095 so với 0,192 của always, và ledger không bao giờ vượt cap.
  Decay 0,999 ép deficit/bước xuống đúng cận (1−decay)·cap=0,003
  nhưng chỉ còn 828 lượt nhận thêm. Decay là núm vặn tốc độ trôi
  cho phép; cap chỉ chặn đợt bùng phát ngắn hạn.

## Chạy

```bash
python3 -m unittest discover -s tests    # 26 test
python3 benchmarks/bench_coprune.py      # 10 bảng, ~14 giây
```

## Cấu trúc

- `coprune_lab/core.py` — sinh cửa sổ routing chủ đề ẩn, prune
  CoPrune (core + residual aggregate/max-weight/round-robin/random,
  cờ cắt lõi), renormalize, mô hình chi phí fetch, ledger
  DriftGuard + cận tốc độ deficit.
- `tests/test_core.py` — 26 test.
- `benchmarks/bench_coprune.py` — 10 bảng số liệu ở trên.
- `docs/notes.md` — ghi chú mô hình hoá và giới hạn.

## English summary

Pure-Python toy simulation of LuckySpec-style window-aware expert
pruning (arXiv:2612.19204). Mean retained routing mass is nearly
independent of the core size k_min (aggregate-utility residual
selection already picks the core); the core guarantee instead lifts
worst-token mass (0.500 → 0.544 at budget 16, k_min=2) and silently
breaks when the core union exceeds the budget (100% truncation at
budget 16, k_min≥3). Aggregate utility beats round-robin fairness and
random selection by ~9 mass points; routing-weight skew and routing
correlation are the first-order variables. A bounded leaky ledger
caps long-run acceptance-deficit rate at (1−decay)·cap, paid for in
extra accepts (4,345 vs 5,557 always-relax at decay=0.95).
