# Nước rút đến hạn nộp bản cuối 17/12/2026

File này dành cho **Claude Code trên máy mới**. Người dùng chỉ cần nói: *"đọc NUOC_RUT_17_12.md rồi làm"*. Làm lần lượt mục 1 → 9, không cần hỏi lại. Trả lời người dùng bằng tiếng Việt.

**Hạn:**
- Thí nghiệm (mục 1–7) xong **trước hết ngày 12/12/2026**.
- Báo cáo cuối (mục 8) có bản nháp **trước 14/12**.
- Còn 15–16/12 để người dùng sửa và làm slide.

**Đã chốt, không làm nữa:** B4 (CredData, SecretBench) và RQ2 (nhãn LLM). Chỉ ghi hai việc này vào "hướng phát triển".

---

## Quy tắc (rút gọn từ `CLAUDE.md`, phải tuân thủ)

1. Chỉ dữ liệu công khai. Không commit `data/`, `models/`, `runs/`. Trước mỗi lần push: chạy `git status`, `git add` đúng file, xem `git diff --cached --stat`.
2. Báo cáo trung thực, chỉ ghi số đã đo. Không viết "triệt để", "hoàn toàn" nếu không có số chứng minh.
3. Thay đổi nào làm khác dữ liệu sinh ra thì đặt sau **cờ mới**; mặc định giữ nguyên. Mỗi thí nghiệm một thư mục `runs/<tên>`.
4. Mỗi mục một commit (message bắt đầu bằng `N1:`, `N2:`…), rồi push. Cập nhật mục 9–10 của `TIEN_DO_VA_HUONG_PHAT_TRIEN.md`.
5. Sửa file bằng Edit hoặc Python, không dùng PowerShell để thay chuỗi hàng loạt.
6. Lệnh dài thì chạy nền. Các thí nghiệm độc lập (khác seed, khác cấu hình) **chạy song song trên GPU** nếu VRAM đủ, để kịp hạn.
7. Một lỗi đã sửa 3 lần không được: ghi lại lỗi, bỏ mục đó, làm mục tiếp theo.

**Quy ước lệnh** (PowerShell, từ thư mục repo):

```powershell
git pull
$PY = ".\.venv\Scripts\python.exe"
$GD1 = "runs\gd1_ettin-encoder-32m_daydu\best"     # checkpoint giai đoạn 1 của mốc A1
```

Nếu `$GD1` không tồn tại, tìm checkpoint giai đoạn 1 mà A1 đã dùng trong mục 10.1 của `TIEN_DO_VA_HUONG_PHAT_TRIEN.md`.

---

## N1. Nhãn v4 (cờ mới `--nhan-v4` trong `code/build_public_bench.py`)

**Vấn đề:** có một nhóm TP chỉ dựa vào quy tắc "≥ 10 dòng cấu hình", dù không có giá trị bí mật. Phần lớn là file test parser của batfish, như `pub-001089` và `pub-005176`, và mọi backbone đều sót chúng. Chi tiết ở C5, mục 10.

**Quy tắc v4:** dựa trên v3. Riêng đoạn cấu hình **không có giá trị bí mật** thì chỉ được tính TP khi đủ hai điều kiện:
- dài từ 10 dòng cấu hình trở lên, **và**
- có ít nhất một thông tin định danh hạ tầng thật: IP RFC 1918 (10/8, 172.16/12, 192.168/16), **không** tính dải tài liệu RFC 5737, 1.1.1.1, 2001:db8::/32; hoặc hostname/sysname/neighbor không phải tên mẫu (router1, R1, switch, example, test, lab…).

Trường hợp còn lại tính là FP.

**Làm:**
1. Đọc cách `--nhan-v2`/`--nhan-v3` được cài (`la_tp_that` và các hàm liên quan), rồi thêm `--nhan-v4` theo cùng cách.
2. Dựng benchmark:
   ```powershell
   & $PY -I -X utf8 code\build_public_bench.py --n 12000 --nhan-v4 --cua-so-v2 --out data\processed\pub_v4_cs2_n12000
   ```
   Nếu `--nhan-v4` cần bật kèm `--nhan-v2`/`--nhan-v3` thì thêm vào.
3. In số TP bị đổi nhãn so với v2. Xem bằng mắt **20 mẫu bị đổi**: đúng bao nhiêu, sai bao nhiêu.
4. Ghi vào mục 10 và commit `N1: nhãn v4`.

**Xong khi** có benchmark `pub_v4_cs2_n12000`, có thống kê số nhãn đổi và kết quả xem bằng mắt.

## N2. Cấu hình chính thức: 5 seed (bảng kết quả chính của báo cáo)

**Cấu hình:** cửa sổ v2 + DL kết hợp TF-IDF (`--ket-hop`), backbone ettin-encoder-32m, giai đoạn 1 lấy `$GD1`.

Chạy trên **2 benchmark × 5 seed (2026, 1, 2, 3, 4)**:
- `pub_v4_cs2_n12000` (nhãn v4, từ N1);
- benchmark nhãn v2 + cửa sổ v2 đã dựng ở C5. Tìm tên thư mục trong mục 10; nếu không còn thì dựng lại bằng `--nhan-v2 --cua-so-v2`. Seed 2026, 1, 2 trên benchmark này đã có ở C5; dùng lại được nếu cùng dữ liệu.

```powershell
foreach ($s in 2026,1,2,3,4) {
  $B = "data\processed\pub_v4_cs2_n12000"; $R = "runs\n2_v4_cs2_s$s"
  & $PY -X utf8 code\train.py --train $B\train.jsonl --val $B\val.jsonl --init $GD1 --out $R --epochs 3 --bs 8 --accum 2 --eval-every 200 --seed $s
  & $PY -X utf8 code\evaluate.py --ckpt $R\best --train $B\train.jsonl --val $B\val.jsonl --test $B\test.jsonl --out $R\danh_gia --ket-hop
}
```

Xem `evaluate.py --help` để biết cú pháp đúng của `--ket-hop`. Nên chạy song song vài seed cùng lúc.

**Bảng kết quả:** các dòng B0, B1, B2, DL, DL+TF-IDF. Các cột:
- PR-AUC
- TP sót (cả 5 seed, ví dụ `0/0/0/1/0`)
- giảm FP: trung bình ± độ lệch chuẩn, kèm nhỏ nhất và lớn nhất

Viết script tổng hợp (có thể mở rộng `code/tong_hop_ket_qua.py`) để sinh bảng từ các `danh_gia/ket_qua.json`.

**Xong khi** có bảng cho cả hai benchmark, đã ghi vào mục 10. Commit `N2: kết quả chính thức 5 seed`.

## N3. RQ3: ablation trên cấu hình chính thức

Dùng benchmark `pub_v4_cs2_n12000` (hoặc v2 + cửa sổ v2 nếu N1 thất bại). Mỗi cấu hình chạy **3 seed** (2026, 1, 2); thiếu thời gian thì 1 seed và ghi rõ.

| Tên run | Thay đổi so với cấu hình chính thức |
|---|---|
| `n3_khong_luat` | `--no-rules` |
| `n3_khong_host` | `--no-host` |
| `n3_chi_attn` | `--pooling attn` (xem `train.py --help` cho các giá trị hợp lệ) |
| `n3_bce` | `--gamma 0` |
| `n3_khong_gd1` | bỏ `--init $GD1` |

Đánh giá mỗi run bằng `--ket-hop`. Báo cáo cả DL đơn lẻ và DL+TF-IDF.

**Xong khi** có bảng ablation trong mục 10. Commit `N3: ablation RQ3`.

## N4. Đường recall – giảm FP

Với DL, TF-IDF và DL+TF-IDF của cấu hình chính thức (seed 2026):
1. Chọn ngưỡng trên val ở recall 100%, 99%, 95%.
2. Đo trên test: recall thực tế, TP sót, giảm FP.
3. Vẽ 1 biểu đồ PNG (matplotlib) vào `docs/hinh/duong_recall_giam_fp.png`. Thư mục này được commit, nên giữ file nhỏ.

Viết thành script `code/duong_recall.py` để tái lập. Commit `N4: đường recall – giảm FP`.

## N5. Tổng quát hoá với cấu hình chính thức

Lặp lại C7 với cấu hình chính thức:
1. Dựng benchmark với `--giu-rieng-hang juniper --nhan-v4 --cua-so-v2`.
2. Huấn luyện seed 2026, đánh giá `--ket-hop`, rồi chạy `code/tong_quat_hoa.py`.
3. So sánh DL, TF-IDF và DL+TF-IDF trên TP Juniper: TP sót và giảm FP.

Câu hỏi cần trả lời: **cửa sổ v2 có làm DL bớt sót trên hãng chưa thấy không?** (Ở C7, DL sót 7/334, TF-IDF sót 0.)

Commit `N5: tổng quát hoá`.

## N6. (Chỉ khi còn thời gian trước 11/12) Backbone lớn

`--encoder models\mmBERT-base`, giai đoạn 1 từ `runs\gd1_mmBERT-base_daydu\best`, trên `pub_v4_cs2_n12000`, seed 2026, đánh giá `--ket-hop`. So sánh với ettin-32m ở N2. Commit `N6: mmBERT-base + cửa sổ v2`.

## N7. Demo chế độ shadow

```powershell
& $PY -X utf8 code\predict.py --ckpt runs\n2_v4_cs2_s2026\best --data data\processed\pub_v4_cs2_n12000\test.jsonl --out runs\n2_v4_cs2_s2026\du_doan_test.csv --kem-doan
```

Viết `docs/demo_shadow.md` gồm:
- lệnh chạy;
- giải thích các cột;
- **10 dòng mẫu**: 4 FP bị lọc, 4 TP được giữ, 2 ca khó, mỗi dòng kèm cửa sổ quyết định;
- độ trễ CPU (lấy từ C8).

Dữ liệu là benchmark công khai nên được đưa vào. Commit `N7: demo shadow`.

## N8. Báo cáo cuối kỳ `BAO_CAO_CUOI_KY.md` (nháp trước 14/12)

Người đọc là hội đồng chấm và giảng viên. Viết tiếng Việt, rõ ràng, có bảng. Bố cục:

1. **Bài toán và đóng góp.** DLP dựa trên regex sinh nhiều báo động giả; mục tiêu là giảm FP mà không bỏ sót TP.
2. **Dữ liệu.** Chỉ nguồn công khai: bảng nguồn và license (mục 2 tài liệu chính), cách dựng benchmark NexusLeak-Pub, bộ 25 regex công khai, các quy tắc nhãn v2/v3/v4.
3. **Phương pháp.** HybridMIL, huấn luyện 2 giai đoạn, chọn ngưỡng recall 100% trên val, kết hợp TF-IDF.
4. **Kết quả chính.** Bảng N2.
5. **Phân tích:**
   - phát hiện lỗi cắt cửa sổ (C5);
   - ablation (N3) và đường recall (N4);
   - so sánh backbone (C2, N6);
   - tổng quát hoá (C7, N5);
   - những gì **không** hiệu quả: DAPT, hard-negative mining, giai đoạn 1 lớn;
   - độ trễ (C8).
6. **Trả lời RQ1, RQ3, RQ4.** Nói thẳng: DL dùng riêng chưa hơn TF-IDF trên benchmark này; giá trị nằm ở việc kết hợp và ở khả năng giải thích bằng cửa sổ.
7. **Hạn chế.** Benchmark tổng hợp, chưa đo trên dữ liệu vận hành thật, nhãn sinh theo quy tắc.
8. **Hướng phát triển.** CredData/SecretBench, RQ2 (nhãn LLM), dữ liệu vận hành thật có nhãn người, thêm luật cho Fortinet/MikroTik.
9. **Tài liệu tham khảo.** Lấy từ `docs/05_NGUON_THAM_KHAO.md`.

Mọi số liệu phải lấy từ `runs/.../ket_qua.json` hoặc mục 10. Commit `N8: nháp báo cáo cuối kỳ`.

## N9. Báo lại cho người dùng

Gửi một tin tóm tắt gồm:
- bảng kết quả chính;
- những gì đã làm hoặc bỏ;
- lỗi gặp phải;
- những chỗ trong báo cáo người dùng cần tự kiểm tra hoặc bổ sung: tên, lớp, giảng viên hướng dẫn, số giờ.

Nhắc người dùng `git pull` trên máy cũ để lấy bản mới.
