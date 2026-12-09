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

(Điền ở V3, bằng commit riêng `V3: dự đoán đăng ký trước`, trước khi huấn luyện bất kỳ run nào trên `chia7–9`.)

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
