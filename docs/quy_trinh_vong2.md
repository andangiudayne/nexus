# Quy trình vòng 2 (V0, viết trước mọi thí nghiệm của vòng 2)

Ngày viết: 09/12/2026. File này được commit và push **trước khi** chạy bất kỳ thí nghiệm nào của vòng 2
(`VONG2_11_12.md`, V1–V7): trước khi dựng tập giữ kín mới `chia7–9`, trước khi tính lại bất kỳ bảng nào. Timestamp của
commit trên GitHub là bằng chứng quy trình có trước kết quả. Sau commit này chỉ được **thêm** mục 6 "Dự đoán đăng ký
trước" (ở V3, trước V4), mục "Phương pháp được chọn" (ở V2) và mục 9 "Nhật ký"; không sửa các mục 1–5, 7, 8.

Mọi quy tắc của `docs/quy_trinh_chot.md` (vòng 1) vẫn giữ: chỉ dữ liệu công khai; không commit `data/`, `models/`,
`runs/`; không sửa nhãn v4/v5, cấu hình model, cách tính TF-IDF, định nghĩa 12 phương pháp hay hàm
`metrics.thr_for_recall`.

## 1. Lý do có vòng 2

- Vòng 1 (K0–K4) làm đúng quy trình, nhưng **luật chọn có lỗi thiết kế**: luật chỉ xét "tổng TP sót nhỏ nhất", không có
  mức sàn cho giảm FP. Vì vậy nó chọn `DL_ens@le0.1`, phương pháp giữ gần hết alert: trên tập giữ kín `chia4–6` chỉ giảm
  32,9% FP (nhãn v4), kém TF-IDF (94,5%).
- Lỗi này **có thể nhận ra chỉ từ kết quả dev**: trên dev `chia1`, `DL_ens@le0.1` chỉ giảm 17,7% FP. Lỗi nằm ở luật,
  không nằm ở dữ liệu.
- Ở N2, H1, K2 và K4, **không phương pháp nào giữ được 0 TP sót một cách ổn định**. Vòng 2 kiểm chứng giải thích lý
  thuyết (conformal, `VONG2_11_12.md` phần 2): với ngưỡng đặt bằng điểm TP val thấp nhất và điểm TP val/test hoán đổi
  được, P(0 sót) = n/(n+m) và E[số TP sót] = m/(n+1), không phụ thuộc model (n, m = số TP val, test).
- Vòng 1 vẫn được báo cáo đầy đủ, không bị thay thế. Vòng 2 là một lần đo mới, với luật chọn mới, trên tập giữ kín mới.

## 2. Tập dữ liệu

Mọi benchmark dựng bằng `code/build_public_bench.py --n 12000 --cua-so-v2` với nhãn `--nhan-v4` (và bản `--nhan-v5`),
chỉ khác muối chia (`--muoi-chia`). Cấu hình model và run giống hệt vòng 1 (`docs/quy_trinh_chot.md` mục 2: ettin-encoder-32m,
giai đoạn 1 `runs/gd1_ettin-encoder-32m_daydu/best`, `train.py --epochs 3 --bs 8 --accum 2 --eval-every 200 --seed <seed>`,
seed 2026, 1, 2; `evaluate.py --ket-hop`).

| Vai trò | Cách chia | Benchmark v4 | Benchmark v5 | Run (điểm ở `runs/k2_diem/`) |
|---|---|---|---|---|
| **Tập chọn** | cũ (muối rỗng) | `pub_v4_cs2_n12000` | `k3_v5_cu` | `n2_v4_cs2_s*`, `k3_v5_cu_s*` |
| **Tập chọn** | `chia1–3` | `h1_v4_chia{1,2,3}` | `k3_v5_chia{1,2,3}` | `h1_v4_chia<k>_s*`, `k3_v5_chia<k>_s*` |
| **Tập chọn** | `chia4–6` (đã xem ở K4, không còn giữ kín) | `k1_v4_chia{4,5,6}` | `k1_v5_chia{4,5,6}` | `k4_v4_chia<k>_s*`, `k4_v5_chia<k>_s*` |
| **Giữ kín vòng 2** | `chia7`, `chia8`, `chia9` | `vong2_v4_chia{7,8,9}` | `vong2_v5_chia{7,8,9}` | V4: `vong2_<v4\|v5>_chia<k>_s{2026,1,2}` |

`s*` = seed 2026, 1, 2. Nhãn v4 là kết quả chính; v5 chạy song song, không thay thế.

**Quy tắc giữ kín cho `chia7–9` (đến khi bắt đầu V4):**
- không huấn luyện, không chấm điểm, không mở nội dung `test.jsonl` (kể cả `examples/`, `v4_doi_nhan.jsonl`,
  `v5_doi_nhan.jsonl`);
- **ngoại lệ duy nhất:** được **đếm số TP trong val và test** (dòng thống kê số lượng của log dựng). Con số này cần cho dự
  đoán conformal ở V3 và không nói gì về chất lượng của phương pháp nào;
- được ghi kích thước train/val/test và số nhóm nguồn chung với test của các tập chọn (chỉ đọc trường `group`,
  `code/k1_kiem_tra_giu_kin.py`).
- **Chốt chặn trong code:** `ket_hop_nang_cao.py cham` từ chối benchmark có tên bắt đầu bằng `vong2_` nếu không có cờ
  `--giu-kin-vong2` (thêm ở V2, thử trước khi dựng dữ liệu). Chốt `k1_` / `--giu-kin-k4` của vòng 1 giữ nguyên.

## 3. Phương pháp ứng viên

Đúng 12 phương pháp của `docs/quy_trinh_chot.md` mục 3 (không đổi định nghĩa, ngưỡng chọn trên val, đo trên test):
`TFIDF`, `DL`, `DL+TFIDF`, `DL_ens`, `DL_ens+TFIDF`, `HOAC(DL_ens,TFIDF)`, `DL_ens@le{0.5,0.2,0.1}`,
`HOAC(DL_ens@le{0.5,0.2,0.1},TFIDF)`; số # theo đúng thứ tự đó (1–12).

## 4. Luật chọn mới

Áp riêng cho nhãn v4 và nhãn v5. Với mỗi phương pháp, trên 7 tập chọn (cũ, `chia1–6`), tính:
- **S** = tổng TP sót (phương pháp một seed `DL`, `DL+TFIDF`: trung bình seed 2026/1/2 của mỗi tập, rồi cộng);
- **F** = giảm FP trung bình qua 7 tập (phương pháp một seed: trung bình 3 seed của mỗi tập trước);
- **F_min** = giảm FP nhỏ nhất trong 7 tập. Với phương pháp một seed, lấy trung bình 3 seed của mỗi tập trước, rồi mới
  lấy nhỏ nhất qua 7 tập.

Các bước:
1. Loại phương pháp có F_min < 80%.
2. Trong số còn lại, giữ các phương pháp có S nhỏ nhất.
3. Nếu còn nhiều hơn một, chọn F cao nhất. Nếu chênh < 0,05 điểm, chọn phương pháp có số # nhỏ hơn.
4. Nếu bước 1 loại hết, chọn `TFIDF` và ghi "không phương pháp nào qua mức sàn".

Phương pháp tính ra được ghi vào mục "Phương pháp được chọn" của file này bằng commit V2, trước khi huấn luyện bất kỳ run
nào trên `chia7–9`. Nếu khác dự kiến ở mục 5 thì dùng phương pháp tính ra và ghi lý do chênh; không sửa luật.

## 5. Minh bạch về người viết luật

> Luật này được viết sau khi người viết đã xem kết quả của 7 tập chọn. Khi tính thử bằng các bảng K2, K3 và K4, luật dự kiến chọn **`DL_ens+TFIDF`** cho nhãn v4 (S ≈ 12, F ≈ 98,2%, F_min ≈ 96,9%; TF-IDF và mọi phương pháp HOẶC bị loại vì giảm FP 75,6% ở cách chia cũ) và **`DL_ens@le0.5`** cho nhãn v5 (S ≈ 5). Bước chọn vì vậy chủ yếu là mô tả. Phần có giá trị kiểm chứng là đo trên `chia7–9` (V4) và dự đoán conformal (V3).

## 6. Dự đoán đăng ký trước

(Điền ở V3, bằng commit riêng `V3: dự đoán đăng ký trước`, trước khi huấn luyện bất kỳ run nào trên `chia7–9`. Tính bằng
`code/du_doan_vong2.py` từ: số TP val/test của chia7–9 (dòng thống kê của log dựng, ngoại lệ cho phép), tỉ lệ đo ở V1
và bảng chọn V2. Không mở `test.jsonl` của chia7–9.)

### 6.1 Phương pháp được chọn

Nhãn v4: **`DL_ens+TFIDF`**. Nhãn v5: **`DL_ens@le0.5`** (mục "Phương pháp được chọn" ở trên).

### 6.2 Số TP và dự đoán conformal (phương pháp ngưỡng "TP val thấp nhất")

| Nhãn | Tập | n (TP val) | m (TP test) | E[K] = m/(n+1) | P(K=0) = n/(n+m) | khoảng 90% của K |
|---|---|---|---|---|---|---|
| v4 | chia7 | 269 | 324 | 1,20 | 0,454 | 0–4 |
| v4 | chia8 | 318 | 278 | 0,87 | 0,534 | 0–3 |
| v4 | chia9 | 292 | 260 | 0,89 | 0,529 | 0–3 |
| v4 | **tổng** | 879 | 862 | **2,96** | P(0 sót cả 3) ≈ **0,128**; số tập 0 sót kỳ vọng 1,52 | ΣK: **0–8** |
| v5 | chia7 | 260 | 319 | 1,22 | 0,449 | 0–5 |
| v5 | chia8 | 311 | 272 | 0,87 | 0,533 | 0–3 |
| v5 | chia9 | 283 | 254 | 0,89 | 0,527 | 0–3 |
| v5 | **tổng** | 854 | 845 | **2,99** | P(0 sót cả 3) ≈ **0,126**; số tập 0 sót kỳ vọng 1,51 | ΣK: **0–8** |

P(0 sót cả 3) = tích P(K=0), là xấp xỉ vì 3 cách chia dùng chung file nguồn và bộ sinh nên không độc lập. Khoảng 90% của
ΣK tính bằng tích chập phân phối chính xác của K (giả định độc lập).

V1 cho thấy hoán vị theo nhóm lệch rõ khỏi công thức (Σ E[K] cao hơn 19–37%), nên ghi **cả hai** dự đoán, cộng thêm dự
đoán thực nghiệm theo tỉ lệ đo / công thức ở V1:

| Nhãn | Phương pháp | (1) công thức | (2) hoán vị nhóm (công thức × tỉ lệ (b) ở V1) | (3) thực nghiệm (công thức × tỉ lệ đo ở V1) |
|---|---|---|---|---|
| v4 | TFIDF | 2,96 | 3,75 | 2,47 (× 0,83) |
| v4 | DL (TB 3 seed) | 2,96 | 3,61 | 5,62 (× 1,90) |
| v4 | DL+TFIDF (TB 3 seed) | 2,96 | 3,55 | 6,03 (× 2,04) |
| v4 | DL_ens | 2,96 | 3,53 | 6,17 (× 2,08) |
| v4 | **DL_ens+TFIDF** (được chọn) | 2,96 | 3,55 | **4,93** (× 1,67) |
| v5 | TFIDF | 2,99 | 3,83 | 5,79 (× 1,94) |
| v5 | DL (TB 3 seed) | 2,99 | 3,95 | 5,10 (× 1,71) |
| v5 | DL+TFIDF (TB 3 seed) | 2,99 | 3,96 | 4,68 (× 1,57) |
| v5 | DL_ens | 2,99 | 4,08 | 4,55 (× 1,52) |
| v5 | DL_ens+TFIDF | 2,99 | 3,83 | 4,96 (× 1,66) |

**Dự đoán riêng cho TF-IDF:** theo lý thuyết, TF-IDF không dùng val nên phải **khớp công thức** (dự đoán chính: ΣK ≈ 3,
trong khoảng 0–8). Ghi chú trung thực: ở V1, TF-IDF nhãn v5 đã vượt công thức 1,94 lần, nên với v5 dự đoán (3) cũng được ghi.

**Dự đoán riêng cho các phương pháp DL** (DL, DL+TFIDF, DL_ens, DL_ens+TFIDF): **vượt E[K] công thức**; mức vượt trung
bình đo ở V1 là ×1,67–2,08 (v4) và ×1,52–1,71 (v5), làm dự đoán thứ hai (cột 3).

**Phương pháp lề và HOẶC:** công thức không áp dụng. Với `DL_ens@le0.5` (được chọn cho v5): luôn sót **không nhiều hơn**
`DL_ens` trên cùng tập (ngưỡng thấp hơn). Dự đoán thực nghiệm: trên 7 tập chọn v5, S(`DL_ens@le0.5`) / S(`DL_ens`) = 5 / 11
= 0,45, nên ΣK ≈ 0,45 × (2,99 đến 4,55) ≈ **1,4–2,1**.

### 6.3 Dự đoán giảm FP của phương pháp được chọn (TB và nhỏ nhất – lớn nhất trên 7 tập chọn)

- v4 `DL_ens+TFIDF`: **98,2% (96,9–99,3%)**. Tham khảo TF-IDF: 93,2% (75,6–98,2%).
- v5 `DL_ens@le0.5`: **98,1% (93,1–99,7%)**. Tham khảo TF-IDF: 97,1% (91,2–98,3%).

### 6.4 Tiêu chí đánh giá dự đoán ở V4 (viết trước)

1. *TF-IDF khớp lý thuyết* nếu ΣK trên 3 tập nằm trong khoảng 90% **0–8** (v4 và v5, đánh giá riêng).
2. *DL vượt lý thuyết* nếu ΣK đo được của **cả 4** phương pháp DL ngưỡng "TP val thấp nhất" lớn hơn E[K] công thức
   (2,96 v4; 2,99 v5). Nếu chỉ một phần vượt thì ghi "ủng hộ một phần". Đây chỉ là kiểm tra chiều; với 3 tập, độ nhiễu lớn
   (khoảng 90% của một phương pháp là 0–8), nên một lần đo không đủ để kết luận chắc.
3. *Mọi phương pháp ngưỡng "TP val thấp nhất" nằm trong khoảng lý thuyết* nếu ΣK ≤ 8 (cận trên 90%).
4. *Số tập 0 sót:* kỳ vọng khoảng 1,5 trên 3 tập cho mỗi phương pháp ngưỡng "TP val thấp nhất"; P(0 sót cả 3) ≈ 0,13.
5. *Giảm FP của phương pháp được chọn đúng dự đoán* nếu giảm FP trung bình 3 tập nằm trong khoảng nhỏ nhất – lớn nhất ở 6.3
   (v4: 96,9–99,3%; v5: 93,1–99,7%).

## 7. Các số sẽ báo ở V4

Giống mục 6 của `docs/quy_trinh_chot.md`, cho **mọi** phương pháp (không chỉ phương pháp được chọn), riêng v4 và v5:
1. TP sót: từng run (phương pháp một seed) hoặc từng cách chia (phương pháp ensemble), và tổng.
2. Giảm FP: TB ± ĐLC qua 9 run (một seed) hoặc qua 3 cách chia (ensemble, ghi n = 3).
3. Tỉ lệ run (hoặc cách chia) có 0 TP sót.
4. KTC bootstrap 95% cho phương pháp được chọn so với TF-IDF (2.000 lần, seed 12345, ngưỡng cố định theo val, so sánh
   cặp), từng cách chia và gộp, kèm xác suất 0 TP sót qua các lần lấy mẫu.
5. Bảng mỗi cách chia một dòng và một dòng gộp (`ket_hop_nang_cao.py tinh --da-dang-ky <phương pháp V2>`).
6. **Thêm:** bảng so sánh "TP sót đo được" với "dự đoán conformal" của mục 6 (theo phương pháp và theo tập), số tập 0
   sót so với dự đoán, và giảm FP đo được so với khoảng dự đoán.

Câu kết luận V4 phải trả lời: (a) phương pháp được chọn có giảm FP như dự đoán không, và sót bao nhiêu TP; (b) số TP sót
có nằm trong khoảng lý thuyết dự đoán không. Kết quả báo đúng như đo, dù tốt hay xấu.

## 8. Cam kết

V4 chạy **một lần** với đúng cấu hình và phương pháp đã ghi. Không đổi cấu hình, phương pháp, ngưỡng hay nhãn sau khi đã
xem kết quả V4. Nếu có lỗi kỹ thuật (crash, hết bộ nhớ, mất điện) thì được chạy lại **đúng cấu hình đó**, và ghi lại sự
cố ở mục 9.

## Phương pháp được chọn (V2, ghi trước V3 và trước khi huấn luyện bất kỳ run nào trên chia7–9)

Áp luật mục 4 trên 7 tập chọn bằng điểm đã có ở `runs/k2_diem/` (không huấn luyện gì):
`ket_hop_nang_cao.py chon2` → `runs/v2_chon_v4/BANG.md`, `runs/v2_chon_v5/BANG.md`; hình `docs/hinh/chon_vong2.png`
(v4) và `docs/hinh/chon_vong2_v5.png` (v5).

**Nhãn v4:** bước 1 loại 8 phương pháp có F_min < 80%: `TFIDF` và `HOAC(DL_ens,TFIDF)` (75,6% ở cách chia cũ), mọi
phương pháp lề và HOẶC có lề (F_min 0,0–64,4%). Còn `DL` (S 13,67), `DL+TFIDF` (14,67), `DL_ens` (15), `DL_ens+TFIDF` (12).
Bước 2: S nhỏ nhất = 12.

> **Phương pháp được chọn cho nhãn v4: `DL_ens+TFIDF`** (#5): trung bình của `DL_ens` (TB xác suất DL 3 seed 2026, 1, 2)
> và TF-IDF; ngưỡng = điểm TP val thấp nhất. Trên 7 tập chọn: S = 12, F = 98,16%, F_min = 96,9% (cách chia cũ).

**Nhãn v5:** bước 1 loại 4 phương pháp (`DL_ens@le0.2`, `@le0.1` và hai HOẶC tương ứng; F_min 45,4–76,5%). Bước 2: S nhỏ
nhất = 5, đạt bởi `DL_ens@le0.5` (F 98,15%) và `HOAC(DL_ens@le0.5,TFIDF)` (F 96,26%). Bước 3: F cao hơn.

> **Phương pháp được chọn cho nhãn v5: `DL_ens@le0.5`** (#7): ngưỡng = 0,5 × điểm `DL_ens` thấp nhất của TP val.
> Trên 7 tập chọn: S = 5, F = 98,15%, F_min = 93,1% (chia4).

**Đối chiếu với dự kiến ở mục 5:** cả hai khớp (v4: S 12, F 98,2%, F_min 96,9%; v5: S 5). Không có chênh lệch cần giải thích.

Kết quả chính của V4 là nhãn v4; nhãn v5 báo song song, không thay thế.

## 9. Nhật ký

- 09/12/2026: commit V0 `024baaa` (file này), push 08:06 trước mọi thí nghiệm của vòng 2. V1 `95d142c`.
- V2, chốt chặn: thêm `--giu-kin-vong2` vào `ket_hop_nang_cao.py cham`; kiểm tra chạy **trước** mọi import nặng, nạp model
  hay đọc file. Thử trước khi dựng dữ liệu: `cham --bench data/processed/vong2_thu_chot` (thư mục rỗng tạm) và
  `--bench data/processed/vong2_v4_chia7` (chưa tồn tại) không cờ → dừng ngay với thông báo, rc = 1 (nếu không có chốt thì
  sẽ lỗi khi đọc file, không phải thông báo này); `vong2_` chỉ có `--giu-kin-k4` → vẫn bị chặn; `k1_` không cờ → vẫn bị
  chặn. Xoá thư mục rỗng tạm sau khi thử.
- V2, dựng dữ liệu: 6 benchmark `vong2_{v4,v5}_chia{7,8,9}` (`--n 12000 --cua-so-v2 --nhan-v4|--nhan-v5 --muoi-chia
  chia{7,8,9}`), 09/12, rc = 0, log ở `runs/v2_log/`. Bản v5 cùng (id, group) với bản v4 ở mọi split. Chỉ đọc dòng thống kê
  số lượng của log (kích thước, số TP từng split: ngoại lệ cho phép); không mở `test.jsonl`, `examples/`, `*_doi_nhan.jsonl`.
- V2 `e0988b5` (ghi phương pháp được chọn). V3: mục 6 (dự đoán), commit riêng trước khi huấn luyện bất kỳ run nào trên chia7–9.
- V3 `7cd593c` (dự đoán), push trước khi tạo job huấn luyện. V4: 18 job (`runs/v_hang_doi`, `code/hang_doi_gpu.py`, 4 run song
  song), 09/12 08:25–09:35, 18/18 rc = 0, không chạy lại run nào. Chấm **một lần**: `ket_hop_nang_cao.py cham --bench
  data/processed/vong2_{v4,v5}_chia{7,8,9} --giu-kin-vong2` (mọi dòng [ok]; log `runs/v4_log/cham.txt` chỉ giữ 8 dòng cuối mỗi
  tập). `tinh --da-dang-ky DL_ens+TFIDF` (v4) / `DL_ens@le0.5` (v5) → `runs/v4_bang_{v4,v5}`. Nhãn trong bảng sinh tự động
  ghi "đăng ký trước (K0) / quy_trinh_chot.md mục 7" (chữ của K4); ở V4 điều này nghĩa là phương pháp ghi ở mục "Phương pháp
  được chọn (V2…)" của file này. So sánh dự đoán: `code/so_sanh_du_doan.py` → `runs/v4_so_sanh`. Kết quả: mục 10.1 phần V
  của `TIEN_DO_VA_HUONG_PHAT_TRIEN.md`.
- V4 `fe7ec6f`. V5 (chỉ mô tả, không chọn lại): `tinh` gộp chia4–9 → `runs/v5_gop_{v4,v5}`; `code/hai_vong.py` → `docs/hinh/hai_vong.png`;
  `conformal.py --vong2` (10 tập) → `docs/hinh/conformal_10_tap.png`. Kết quả: mục 10.1 phần V của `TIEN_DO_VA_HUONG_PHAT_TRIEN.md`.
- V5 `3deef05`. V6: cập nhật `BAO_CAO_CUOI_KY.md` (4a, 4b, 5.0, tóm tắt, đóng góp, RQ3–4, bài học, hạn chế, hướng phát triển) và
  `docs/tom_tat_slide.md`.
