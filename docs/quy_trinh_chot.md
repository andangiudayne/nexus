# Quy trình chốt kết quả trên tập test giữ kín (K0, viết trước khi chạy)

Ngày viết: 07/12/2026. File này được commit và push **trước khi** dựng tập giữ kín, chấm điểm hay huấn luyện bất cứ thứ gì
của đợt K1–K4 (`CHOT_KET_QUA_13_12.md`). Timestamp của commit trên GitHub là bằng chứng quy trình có trước kết quả.
Mọi thay đổi sau này của file chỉ được **thêm** mục "Phương pháp được chọn" (sau K2, K3, trước K4) và mục "Nhật ký thực hiện";
không sửa các mục 1–6 dưới đây.

## 1. Tập dữ liệu

Mọi benchmark dựng bằng `code/build_public_bench.py --n 12000 --cua-so-v2` với nhãn `--nhan-v4` (và `--nhan-v5` nếu làm K3),
chỉ khác muối chia (`--muoi-chia`). Chỉ dữ liệu công khai.

| Vai trò | Cách chia | Benchmark nhãn v4 | Run dùng (cấu hình chính thức) |
|---|---|---|---|
| **Dev** | cũ (muối rỗng) | `pub_v4_cs2_n12000` | N2: `n2_v4_cs2_s{2026,1,2,3,4}` |
| **Dev** | `chia1`, `chia2`, `chia3` | `h1_v4_chia{1,2,3}` | H1: `h1_v4_chia<k>_s{2026,1,2}` |
| **Giữ kín** | `chia4`, `chia5`, `chia6` | `k1_v4_chia{4,5,6}` (dựng ở K1) | K4: `k4_v4_chia<k>_s{2026,1,2}` |

Quy tắc giữ kín (đến hết K4 chưa bắt đầu): với `chia4–6` không huấn luyện, không chấm điểm, không mở `test.jsonl`,
không in hay đọc số TP/FP của test (kể cả trong `stats.json`, log dựng, `v4_doi_nhan.jsonl`, `v5_doi_nhan.jsonl`, `examples/`).
Chỉ được ghi kích thước train/val/test, kiểm tra dựng thành công, và đếm số nhóm nguồn chung với test của các tập dev
(chỉ đọc trường `group`).

## 2. Cấu hình model (cố định, không đổi sau khi viết file này)

Cấu hình chính thức N2: ettin-encoder-32m, giai đoạn 1 `runs/gd1_ettin-encoder-32m_daydu/best`, giai đoạn 2
`train.py --epochs 3 --bs 8 --accum 2 --eval-every 200 --seed <seed> --init runs\gd1_ettin-encoder-32m_daydu\best`,
seed giai đoạn 2 là **2026, 1, 2**. Đánh giá bằng `evaluate.py --ket-hop` và `code/ket_hop_nang_cao.py`.
TF-IDF (B2) tính giống hệt `evaluate.py` (char_wb 3–5, min_df 2, 200k đặc trưng, LR C=4, class_weight balanced).

## 3. Phương pháp ứng viên

Ngưỡng của mọi phương pháp chọn trên **val** của chính benchmark đó; mọi số đo trên **test**. "Ngưỡng recall 100%" =
điểm thấp nhất của TP val trừ 1e-6 (`metrics.thr_for_recall`). Giữ alert khi điểm ≥ ngưỡng.

| # | Tên | Định nghĩa | Đơn vị đánh giá |
|---|---|---|---|
| 1 | `TFIDF` | B2 như `evaluate.py`, ngưỡng recall 100% | mỗi cách chia |
| 2 | `DL` | HybridMIL một seed, ngưỡng recall 100% | mỗi run (seed) |
| 3 | `DL+TFIDF` | trung bình xác suất DL một seed và TF-IDF (C3 cũ), ngưỡng recall 100% | mỗi run |
| 4 | `DL_ens` | trung bình xác suất DL của 3 seed (2026, 1, 2) cùng cách chia; ngưỡng recall 100% trên val của điểm ensemble | mỗi cách chia |
| 5 | `DL_ens+TFIDF` | trung bình của `DL_ens` và TF-IDF; ngưỡng recall 100% | mỗi cách chia |
| 6 | `HOAC(DL_ens,TFIDF)` | giữ alert nếu `DL_ens` ≥ ngưỡng của nó **hoặc** TF-IDF ≥ ngưỡng của nó (mỗi bên ngưỡng recall 100% riêng) | mỗi cách chia |
| 7–9 | `DL_ens@le0.5`, `@le0.2`, `@le0.1` | ngưỡng = α × (điểm `DL_ens` thấp nhất của TP val), α = 0,5 / 0,2 / 0,1 | mỗi cách chia |
| 10–12 | `HOAC(DL_ens@le0.5,TFIDF)`, `…@le0.2…`, `…@le0.1…` | như #6 nhưng `DL_ens` dùng ngưỡng có lề | mỗi cách chia |

Trên cách chia cũ, các phương pháp một seed (#2, #3) dùng **seed 2026, 1, 2** khi chọn phương pháp (cho cùng số seed với
các cách chia khác và với ensemble); seed 3, 4 chỉ báo cáo thêm.

## 4. Luật chọn phương pháp cuối (áp dụng trên 4 tập dev, trước K4)

Với mỗi phương pháp và mỗi tập dev, tính:
- **TP sót của tập** = số TP test có điểm dưới ngưỡng. Với phương pháp một seed (#2, #3) là **trung bình qua 3 seed**
  (số TP sót kỳ vọng của một hệ thống triển khai); với phương pháp theo cách chia là giá trị duy nhất.
- **Giảm FP của tập** = 100 × (1 − FP còn lại / số FP test). Phương pháp một seed lấy trung bình qua 3 seed.

Luật:
1. **Tổng TP sót** = tổng TP sót của 4 tập dev. Giữ các phương pháp có tổng nhỏ nhất.
2. Trong số đó, chọn phương pháp có **giảm FP trung bình (qua 4 tập dev) cao nhất**.
3. Nếu vẫn hoà (chênh < 0,05 điểm), chọn phương pháp đơn giản hơn theo thứ tự số # ở bảng mục 3 (số nhỏ hơn đơn giản hơn).

Luật áp dụng riêng cho nhãn v4 và (nếu làm K3) riêng cho nhãn v5. Tên phương pháp được chọn ghi vào mục 7 của file
này bằng một commit riêng, trước khi huấn luyện bất kỳ run nào trên tập giữ kín.

## 5. Nhãn v5 (K3, cờ `--nhan-v5`, viết trước khi cài và chạy)

v5 = v4 + một quy tắc chỉ dựa trên **siêu dữ liệu nguồn**:
- Một TP có nội dung chính là đoạn cấu hình công khai lấy từ **bộ file kiểm thử của batfish**, tức đường dẫn nguồn bắt đầu
  bằng `batfish_configs/projects/` và chứa `/src/test/resources/` (fixture kiểm thử parser và unit test; không gồm
  `batfish_configs/networks/` hay `docs/`), mà đoạn đó **không có giá trị bí mật** (cùng định nghĩa `co_gia_tri_bi_mat`
  với placeholder v3 như v4), thì là **FP**, bất kể có IP RFC 1918 hay hostname "thật" hay không.
- Đoạn có giá trị bí mật vẫn là TP. Mọi nguồn khác giữ nguyên nhãn v4. Chỉ đổi nhãn khi ghi ra, không đổi incident
  (mọi lần gọi bộ sinh ngẫu nhiên giữ nguyên), ghi danh sách đổi vào `v5_doi_nhan.jsonl`.
- Không dùng điểm model hay danh sách TP bị sót để định nghĩa hay chỉnh quy tắc.
- Lý do: đó là file kiểm thử của phần mềm, không phải dữ liệu hạ tầng của tổ chức nào. v5 là **định nghĩa bài toán khác,
  hẹp hơn**; kết quả v4 và v5 trình bày song song, v4 vẫn là kết quả chính.

## 6. Đúng các số sẽ báo cáo ở K4 (tập giữ kín)

K4 chạy **một lần**: 9 run nhãn v4 (3 cách chia × 3 seed) và, nếu có K3, 9 run nhãn v5. Với **mọi** phương pháp ở mục 3
(không chỉ phương pháp được chọn) báo:
1. **TP sót**: từng run (phương pháp một seed) hoặc từng cách chia (phương pháp ensemble), và tổng.
2. **Giảm FP**: TB ± ĐLC qua 9 run (phương pháp một seed) hoặc qua 3 cách chia (phương pháp ensemble; ghi rõ n = 3).
3. **Tỉ lệ run (hoặc cách chia) có 0 TP sót.**
4. **KTC bootstrap 95%** cho phương pháp được chọn so với TF-IDF: lấy mẫu lại incident test có hoàn lại, 2.000 lần,
   seed 12345, ngưỡng giữ cố định theo val, so sánh cặp trên cùng mẫu; báo hiệu giảm FP (chọn − TF-IDF) từng cách chia
   và gộp (trung bình 3 cách chia, mỗi cách chia lấy mẫu độc lập), kèm xác suất 0 TP sót qua các lần lấy mẫu.
5. Bảng K4: mỗi cách chia một dòng và một dòng gộp; cột gồm test TP/FP, rồi TP sót / giảm FP của từng phương pháp.

Câu kết luận K4 phải trả lời: trên tập giữ kín, phương pháp được chọn có 0 TP sót không, giảm bao nhiêu FP, hơn hay
ngang TF-IDF. Kết quả báo đúng như đo, dù tốt hay xấu.

**Cam kết:** K4 chạy một lần với đúng cấu hình và phương pháp đã ghi. Không đổi cấu hình, phương pháp, ngưỡng hay nhãn sau
khi đã xem kết quả K4. Nếu có lỗi kỹ thuật (crash, hết bộ nhớ, mất điện) thì được chạy lại **đúng cấu hình đó**, và ghi
lại sự cố ở mục 8.

## 7. Phương pháp được chọn

### 7.1 Nhãn v4 (sau K2, commit `2c7d662`, trước K4)

Áp luật mục 4 trên 4 tập dev nhãn v4 (`runs/k2_bang_v4/BANG.md`):
- Tổng TP sót nhỏ nhất = **0**, đạt bởi `DL_ens@le0.1` (giảm FP TB 68,8%) và `HOAC(DL_ens@le0.1,TFIDF)` (65,9%).
- Giảm FP TB cao nhất trong hai phương pháp đó: **`DL_ens@le0.1`**.

**Phương pháp được chọn cho nhãn v4: `DL_ens@le0.1`** — trung bình xác suất DL của 3 seed (2026, 1, 2), ngưỡng =
0,1 × điểm `DL_ens` thấp nhất của TP val.

Ghi chú: phương pháp này đổi giảm FP lấy an toàn (trên dev giảm FP 17,7–97,4%, thấp hơn TF-IDF trung bình 92,3%).
Luật chọn được giữ nguyên như đã viết; K4 sẽ báo mọi phương pháp, không chỉ phương pháp này.

### 7.2 Nhãn v5 (sau K3, commit `1fe538d`, trước K4)

Áp luật mục 4 trên 4 tập dev nhãn v5 (`runs/k3_bang_v5/BANG.md`):
- Tổng TP sót nhỏ nhất = **2**, đạt bởi `DL_ens@le0.1` (giảm FP TB 97,3%) và `HOAC(DL_ens@le0.1,TFIDF)` (96,9%).
- Giảm FP TB cao nhất: **`DL_ens@le0.1`**.

**Phương pháp được chọn cho nhãn v5: `DL_ens@le0.1`.**

Kết quả chính của K4 là nhãn v4 (định nghĩa đã dùng suốt đề tài); nhãn v5 báo song song, không thay thế.

## 8. Nhật ký thực hiện

(Ghi sự cố, chạy lại do lỗi kỹ thuật, và link commit.)

- 07/12/2026 10:44: commit K0 `19bc65a` (file này), push trước mọi thí nghiệm.
- K1 `441b59f`; K2 `2c7d662`, ghi phương pháp v4 `9deb3a2`; K3 `1fe538d`, ghi phương pháp v5 `bf1662f` (cả hai trước khi huấn luyện run nào trên tập giữ kín).
- K3: 12 việc đầu tiên trong hàng đợi lỗi ngay khi khởi động (đường dẫn python trong file việc bị sai, rc=2 và WinError 2, 0 phút, chưa huấn luyện gì); sửa đường dẫn rồi chạy lại đúng cấu hình. Đây là tập dev, không liên quan tập giữ kín.
- K4: 18 run (`k4_v4_chia{4,5,6}_s{2026,1,2}`, `k4_v5_…`) chạy 07/12 11:50–13:08, 4 run song song, **18/18 rc = 0, không chạy lại run nào**. Chấm điểm (`ket_hop_nang_cao.py cham --giu-kin-k4`) một lần, khớp `ket_qua.json` 54/54.
- K4, tổng hợp: chạy `tinh` lần 1 với `--boot-pp DL_ens@le0.1`. Bảng lần 1 đánh dấu "chọn" theo luật áp trên chính tập giữ kín (`HOAC(DL_ens,TFIDF)` ở v4), không phải phương pháp đăng ký trước. Thêm cờ `--da-dang-ky DL_ens@le0.1` chỉ để sửa cách đánh dấu và ghi `BANG_K4.md`; chạy lại `tinh` trên cùng điểm, `bang`, `tong`, `bootstrap` giống hệt lần 1. Không đổi cấu hình, phương pháp, ngưỡng hay nhãn.
- Kết quả K4: `DL_ens@le0.1` 0 TP sót ở 3/3 cách chia nhưng giảm FP 32,9% (v4) và 72,1% (v5), kém TF-IDF (94,5% / 95,8%). Chi tiết: `TIEN_DO_VA_HUONG_PHAT_TRIEN.md` mục 10.1, phần K4; commit "K4: kết quả trên tập giữ kín".
