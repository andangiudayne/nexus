# Hoàn thiện kết quả trước khi nộp (hạn thí nghiệm 12/12/2026)

File này dành cho **Claude Code trên máy mới**, làm tiếp sau `NUOC_RUT_17_12.md` (N1–N8 đã xong). Người dùng chỉ cần nói *"đọc HOAN_THIEN_12_12.md rồi làm"*. Làm lần lượt H1 → H8, không cần hỏi lại. Trả lời người dùng bằng tiếng Việt.

**Mục tiêu:** trả lời trước các câu hỏi khó nhất mà giảng viên có thể đặt cho bản báo cáo hiện tại, và lấp các hạn chế đang ghi trong mục 7 của `BAO_CAO_CUOI_KY.md`.

**Hạn:**
- Thí nghiệm H1–H5 xong **trước hết ngày 12/12/2026**.
- Cập nhật báo cáo và hình (H6–H7) xong **trước 13/12**.
- Từ 14/12, người dùng làm slide và sửa báo cáo.

**Thứ tự ưu tiên:** H1 > H2 > H3 > H4 > H6 > H7 > H5. Nếu thiếu thời gian thì bỏ từ cuối danh sách lên, và ghi rõ đã bỏ mục nào.

---

## Quy tắc (giống `NUOC_RUT_17_12.md`, phải tuân thủ)

1. Chỉ dữ liệu công khai. Không commit `data/`, `models/`, `runs/`. Trước mỗi lần push: chạy `git status`, `git add` đúng file, xem `git diff --cached --stat`.
2. Báo cáo trung thực, chỉ ghi số đã đo. **Nếu kết quả mới xấu hơn kết quả cũ thì vẫn ghi đúng như vậy**, và sửa các câu trong báo cáo cho khớp.
3. Thay đổi nào làm khác dữ liệu sinh ra thì đặt sau cờ mới; mặc định giữ nguyên. Mỗi thí nghiệm một thư mục `runs/<tên>`.
4. Mỗi mục một commit (message bắt đầu bằng `H1:`, `H2:`…), rồi push. Cập nhật mục 9–10 của `TIEN_DO_VA_HUONG_PHAT_TRIEN.md`; ghi nhật ký vào **tuần 5 (07–13/12/2026)**.
5. Sửa file bằng Edit hoặc Python, không dùng PowerShell để thay chuỗi hàng loạt.
6. Lệnh dài thì chạy nền. Thí nghiệm độc lập thì **chạy song song trên GPU** (N2 đã chạy được 4 việc cùng lúc).
7. Một lỗi đã sửa 3 lần không được: ghi lại lỗi, bỏ mục đó, làm mục tiếp theo.
8. **Không sửa quy tắc nhãn v4** (`la_ten_mau`, `la_tp_that`…) trong đợt này. H1 kiểm tra chính quy tắc đó; sửa nó sẽ làm mất ý nghĩa của phép kiểm tra.

**Quy ước lệnh** (PowerShell, từ thư mục repo):

```powershell
git pull
$PY = ".\.venv\Scripts\python.exe"
$GD1 = "runs\gd1_ettin-encoder-32m_daydu\best"
# Huấn luyện + đánh giá một run (giống N2):
#   & $PY -X utf8 code\train.py --train $B\train.jsonl --val $B\val.jsonl --init $GD1 --out $R --epochs 3 --bs 8 --accum 2 --eval-every 200 --seed $s
#   & $PY -X utf8 code\evaluate.py --ckpt $R\best --train $B\train.jsonl --val $B\val.jsonl --test $B\test.jsonl --out $R\danh_gia --ket-hop
```

---

## H1. Kiểm tra lại trên cách chia dữ liệu mới (quan trọng nhất)

**Vấn đề:** quy tắc nhãn v4 được chỉnh sau khi xem các TP bị sót, trong đó có TP thuộc tập test (`pub-001089`, `pub-005176`, `pub-008988`). Như vậy test hiện tại không còn "chưa thấy", và kết quả nhãn v4 có thể lạc quan (mục 7 của báo cáo cuối kỳ). Cần biết kết quả có còn giữ được trên một cách chia khác hay không.

**Cờ mới đã có sẵn:** `build_public_bench.py --muoi-chia CHUOI` thêm CHUOI vào khoá trước khi băm, nên mỗi file cấu hình và session rơi vào split khác. Bỏ cờ thì cách chia giữ nguyên như cũ.

**Làm:**
1. Kiểm tra nhanh cờ: dựng `--n 600 --muoi-chia thu` và so với `--n 600` không có cờ. Tập id cấu hình trong test phải khác nhau. Dựng lại `--n 600` không cờ phải ra **giống hệt** bản cũ.
2. Dựng 3 cách chia × 2 quy tắc nhãn (6 benchmark), cùng `--n 12000 --cua-so-v2`:
   - `--muoi-chia chia1`, `chia2`, `chia3`;
   - với `--nhan-v4` → `data\processed\h1_v4_chia{1,2,3}`; với `--nhan-v2` → `data\processed\h1_v2_chia{1,2,3}`.
3. Mỗi benchmark chạy **3 seed** (2026, 1, 2) → 18 run `runs\h1_<v4|v2>_chia<k>_s<seed>`. Đánh giá `--ket-hop`.
4. Với mỗi cách chia, ghi số TP bị nhãn v4 đổi thành FP (train/val/test) và **xem bằng mắt 10 TP bị DL chấm thấp nhất trên test** (nhãn v4): có phải nhãn sai không, thuộc loại nội dung nào.
5. Tổng hợp bằng `code/bang_nhieu_seed.py` (gộp 9 run của mỗi quy tắc nhãn; nếu cần, mở rộng script để in thêm cột theo cách chia). Ghi bảng giống Bảng 1–2 của báo cáo, thêm cột "cách chia".

**Câu hỏi cần trả lời:**
- Trên test mới, DL (nhãn v4) có còn 0 TP sót và giảm khoảng 95–98% FP không? Có còn hơn TF-IDF ở recall 100% không?
- Với nhãn v2, DL + TF-IDF có còn tốt nhất không?
- Kết luận chính của báo cáo (RQ4) có phải sửa không?

**Xong khi** có bảng 9 run × 2 quy tắc nhãn trong mục 10 và trả lời được ba câu trên. Commit `H1: kiểm tra trên cách chia mới`.

## H2. Khoảng tin cậy (bootstrap)

Hiện báo cáo chỉ có trung bình ± độ lệch chuẩn theo seed. Thêm khoảng tin cậy theo **mẫu test**.

Viết `code/khoang_tin_cay.py`:
- Đầu vào: thư mục `danh_gia` của một hay nhiều run (dùng `diem_test_*.csv` và ngưỡng trong `ket_qua.json`; ngưỡng **giữ cố định** theo val, không chọn lại).
- Bootstrap 2.000 lần trên incident test (lấy mẫu có hoàn lại, seed cố định). Mỗi lần tính: giảm FP và số TP sót cho DL, TF-IDF, DL + TF-IDF.
- In khoảng tin cậy 95% (phân vị 2,5–97,5) của giảm FP, và **xác suất TP sót = 0** qua các lần bootstrap.
- So sánh cặp DL − TF-IDF trên cùng mẫu bootstrap: khoảng tin cậy 95% của hiệu giảm FP.

Chạy cho: 5 run N2 nhãn v4, 5 run N2 nhãn v2, và các run H1. Ghi bảng vào mục 10.

**Xong khi** báo cáo có thể viết câu dạng "DL hơn TF-IDF X điểm (KTC 95%: a–b)". Commit `H2: khoảng tin cậy bootstrap`.

## H3. Hãng chưa thấy thứ hai và thêm seed cho Juniper

Hiện tổng quát hoá chỉ thử Juniper (N5), và DL dao động mạnh (22–97% giảm FP trên 3 seed).

1. **Juniper thêm 2 seed** (3 và 4) trên `pub_v4_cs2_n12000_c7` → đủ 5 seed như bảng chính.
2. **Hãng thứ hai:** dựng `--giu-rieng-hang huawei --nhan-v4 --cua-so-v2 --cfg-da-hang` (cần `--cfg-da-hang` để có Huawei thật). Nếu số TP Huawei trong test dưới 50, thử `cisco_ios` thay thế, và ghi rõ đã chọn hãng nào, vì sao. Chạy 3 seed, `code\tong_quat_hoa.py --them-tfidf`.
3. Ghi bảng giống Bảng 5 của báo cáo.

**Câu hỏi cần trả lời:** độ bất ổn của DL trên hãng chưa thấy là riêng Juniper hay chung? TF-IDF có ổn định hơn ở hãng thứ hai không?

**Xong khi** có bảng cho 2 hãng, mỗi hãng ≥ 3 seed. Commit `H3: tổng quát hoá hãng thứ hai`.

## H4. Payload dài và độ trễ trên checkpoint chính thức

Hai hạn chế đang ghi trong báo cáo: "payload ngắn hơn thực tế" và "độ trễ đo trên checkpoint khác".

1. Dựng `--n 12000 --nhan-v4 --cua-so-v2 --vo-dai` → `data\processed\h4_v4_cs2_vodai`. Ghi độ dài payload trung vị (từ `thong_ke_do_dai.json`).
2. Chạy 3 seed cấu hình chính thức, đánh giá `--ket-hop`, so với N2 (payload thường).
3. Đo độ trễ bằng `code\xuat_onnx.py --cua-so-v2 --threads 4` trên checkpoint `runs\n2_v4_cs2_s2026\best`:
   - test thường (`pub_v4_cs2_n12000`);
   - test payload dài (`h4_v4_cs2_vodai`). Kiểm tra xem benchmark có lưu **toàn bộ** payload không. C8 ghi rằng chỉ có 12.000 ký tự đầu. Nếu vẫn bị cắt thì ghi rõ hạn chế này, không tự nói là đã đo trên payload hàng trăm KB.
4. Ghi bảng: độ dài payload, số cửa sổ trung bình, ms/incident (TB / trung vị / p95).

**Xong khi** có cả kết quả phân loại và độ trễ cho payload dài, và độ trễ đo đúng checkpoint N2. Commit `H4: payload dài và độ trễ`.

## H5. (Chỉ khi còn thời gian) mmBERT-base thêm 2 seed

`--encoder models\mmBERT-base`, giai đoạn 1 `runs\gd1_mmBERT-base_daydu\best`, `pub_v4_cs2_n12000`, seed 1 và 2. Mỗi run mất khoảng 100 phút, nên chạy nền qua đêm. Cập nhật bảng N6 thành 3 seed. Commit `H5: mmBERT-base 3 seed`.

## H6. Hình cho báo cáo và slide

Viết `code/ve_hinh.py`: chỉ đọc các file `ket_qua.json` và `BANG.md`/`bang.json` đã có, không chạy lại model. Ghi PNG nhỏ (≤ 200 KB mỗi hình, dpi 150) vào `docs/hinh/`:
1. `ket_qua_chinh.png`: giảm FP (TB ± ĐLC, kèm từng seed dạng chấm) của B1, B2, DL, DL + TF-IDF, cho nhãn v4 và v2 cạnh nhau (N2).
2. `ablation.png`: giảm FP và tổng TP sót của 6 cấu hình (N3).
3. `cua_so_v2.png`: trước/sau cửa sổ v2, 3 seed (C5).
4. `tong_quat_hoa.png`: DL / TF-IDF / DL + TF-IDF trên hãng chưa thấy (N5 + H3).
5. `chia_lai.png`: chia cũ so với 3 cách chia mới (H1).
6. `kien_truc.png`: sơ đồ HybridMIL (khối và mũi tên, vẽ bằng matplotlib), thay cho sơ đồ ASCII trong báo cáo.

Chữ trong hình bằng tiếng Việt, có dấu (font DejaVu Sans là đủ). Mỗi hình có tiêu đề trục rõ ràng và ghi số seed.

**Xong khi** đủ 6 hình và mỗi hình đã được mở ra xem lại. Commit `H6: hình cho báo cáo`.

## H7. Cập nhật `BAO_CAO_CUOI_KY.md`

1. Thêm kết quả H1–H5 vào đúng mục: H1 vào mục 4 hoặc 5 (một mục con mới "Kiểm tra trên cách chia mới"), H2 vào bảng chính, H3 vào 5.4, H4 vào 5.6 và mục 7.
2. Chèn các hình H6 vào chỗ phù hợp.
3. **Sửa mục 6 (RQ) và mục 7 (Hạn chế) cho khớp số mới.** Ví dụ, nếu H1 cho thấy nhãn v4 vẫn tốt trên cách chia mới, sửa câu hạn chế về nhãn v4 thành "đã kiểm tra trên 3 cách chia khác: …". Nếu không tốt, nói rõ.
4. Thêm phần **Tóm tắt** ở đầu báo cáo (khoảng 200 từ): bài toán, phương pháp, kết quả chính kèm số, hạn chế chính.
5. Đọc lại toàn bộ báo cáo: số nào cũng phải khớp với mục 10 hoặc `ket_qua.json`. Không có tên tổ chức, dữ liệu hay số liệu không công khai.

**Xong khi** báo cáo đã cập nhật, đọc lại một lượt, không có số nào mâu thuẫn. Commit `H7: cập nhật báo cáo cuối kỳ`.

## H8. Báo lại cho người dùng

Gửi bằng tiếng Việt, ngắn gọn:
- bảng H1 (quan trọng nhất) và một câu kết luận: kết quả chính có giữ được không;
- những gì đã đổi trong báo cáo;
- mục nào bị bỏ hoặc lỗi;
- danh sách việc tuần 5 (07–13/12) để người dùng viết báo cáo tuần.
