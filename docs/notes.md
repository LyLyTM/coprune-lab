# Ghi chú mô hình hoá

## Mô hình

- Cửa sổ verify W token; mỗi token route top-10 trong E=512 expert.
  Một chủ đề ẩn (64 expert được cộng boost điểm) chung cho cả cửa sổ
  tạo tương quan routing; nhiễu Gaussian theo token phá tương quan.
  Trọng số routing gán theo hạng, w_r ∝ (r+1)^-alpha, alpha=1 mặc
  định — tách riêng "expert nào được chọn" khỏi "trọng số lệch bao
  nhiêu" để quét hai biến độc lập.
- Prune: ngân sách B expert phân biệt cho cả cửa sổ. Lõi = hợp
  top-k_min của mọi token (chi phí fetch biên 0 khi tái dùng trong
  cửa sổ). Residual chọn theo utility gộp Σ trọng số chuẩn hoá, hoặc
  các chiến lược đối chứng (max-weight, round-robin, random). Trọng
  số sống sót renormalize về tổng gốc; lỗi L1 mỗi token đúng bằng
  2·(1 − mass giữ được) — có test khẳng định đồng nhất thức này.
- Khi hợp lõi > B, bảo đảm lõi không thể giữ: lõi bị xếp hạng theo
  utility gộp và cắt, cờ `core_truncated` bật. Đây là chế độ mô
  hình cố tình phơi ra thay vì giấu: bài báo không nêu ngân sách
  cứng, nhưng mọi triển khai cache/fetch đều có một ngân sách hiệu
  dụng, và k_min chọn sai phía của ngưỡng thì bảo đảm thành trang trí.
- Chi phí bước verify: cố định + fetch·(số expert phân biệt) +
  slot·W·k. Speedup chỉ có nghĩa theo tỉ lệ fetch trong tổng chi phí.
- DriftGuard: mỗi bước có thể có ứng viên relax với deficit
  log-prob ~ Exp(0,7); 10% ứng viên chạm vocab bảo vệ, không bao giờ
  relax. Ledger L ← decay·L mỗi bước, nhận relax chỉ khi L + d ≤ cap.
  Cận dài hạn: deficit nhận thêm mỗi bước ≤ (1−decay)·cap (ledger
  xả tối đa chừng đó mỗi bước) cộng cap một lần khấu hao dần.

## Giới hạn

- Mass giữ được là proxy chất lượng, không phải accuracy: renormalize
  giữ tổng trọng số nhưng expert bị prune có thể mang nội dung không
  thay thế được dù trọng số nhỏ. Bài báo đo accuracy gần nguyên ở
  mức prune của họ; mô hình này không kiểm chứng được điều đó.
- Một lớp MoE duy nhất, một cửa sổ độc lập: không có tương quan
  xuyên lớp, không có cache expert qua các bước decode (expert lõi
  cửa sổ trước có thể còn resident), không có chi phí draft.
- Chủ đề ẩn một cấp: routing thật có cấu trúc đa thang (xem
  moe-routing-lab); union ở W lớn trong mô hình này bão hoà theo
  kích thước chủ đề 64, nên số W=32 chỉ nên đọc tương đối theo nhiễu.
- Deficit Exp và offer-rate hằng số là giả định đồ chơi; ledger thật
  tương tác với phân phối token được draft và mask vocab bảo vệ hai
  chiều, mô hình này chỉ giữ phần "bị chặn O(1)".
- Không tái lập số liệu bài báo (Qwen3.8-125B, RTX PRO 6000, L4):
  mọi con số ở đây là của mô hình đồ chơi với seed cố định.

## Hướng v0.2

- Cache expert resident xuyên bước: lõi cửa sổ trước giảm fetch biên
  thật, đo tương tác prune × LRU cache giới hạn (chế độ L4 của bài báo).
- Nhiều lớp: union và mass theo lớp, ngân sách phân bổ xuyên lớp.
- k_min thích ứng theo ngân sách/union dự đoán thay vì cố định.
- DriftGuard với deficit tương quan theo cụm token khó, mask bảo vệ
  hai chiều, và acceptance-length thay vì đếm token đơn.
