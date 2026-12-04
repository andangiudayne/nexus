# Báo cáo chi tiết quá trình thực hiện, kết quả và phân tích kỹ thuật

Tài liệu này tổng hợp toàn bộ những gì đã làm từ **Phần 0 đến Phần 6** (tương ứng 17 commit, nay đã gộp vào `main`), kèm số liệu kết quả và **giải thích tường tận lý do kỹ thuật** vì sao phải làm theo từng cách đó mới đạt được kết quả, để bạn rà soát xem có điểm nào chưa hợp lý.

---

## 1. Tổng quan kết quả chính

| Thí nghiệm / Mục | Cấu hình chính | PR-AUC | TP sót (test) | Giảm FP (@Recall 100%) | Quyết định |
|---|---|---:|---:|---:|---|
| **A1 (Mốc chuẩn)** | `--day-du` (23,5 phút trên GPU RTX 5060 Ti) | 0,987 | 1 | 92,5% | Mốc đối chiếu |
| **B1 (FP khó từ tài liệu thật)** | `pub_v2_n12000_b1` (đánh giá TF-IDF / DL) | 0,980 (TF-IDF) | 3 | 82,5% (TF-IDF) | Giữ benchmark |
| **B2 (Cấu hình đa hãng)** | `--cfg-da-hang` (6 nguồn mới, Huawei 0 → 22 file) | 0,993 | 2 | 84,8% | Giữ benchmark |
| **B3 (Payload dài)** | `--vo-dai` (SWE-agent trajectories, p90 10,8 → 170 KB) | 0,997 (DL) / 0,999 (TF-IDF) | 0 / 0 | 68,4% / 97,1% | Giữ benchmark |
| **Phần 4 (Giai đoạn 1 lớn)** | Toàn bộ 503.027 mẫu Prowl (12.000 & 30.000) | 0,994 | 3 | 96,8% | Bỏ (sót 3 TP) |
| **C1 (DAPT)** | MLM ~20.000 đoạn công khai, 2.000 bước | 0,991 | 1 | 57,8% | Bỏ |
| **C2 (So sánh 5 backbone - RQ4)** | Tốt nhất: `mmBERT-base` | 0,997 | 1 | 98,2% | Bỏ (vẫn sót 1 TP) |
| **C3 (Kết hợp DL + TF-IDF)** | Trung bình xác suất (`--ket-hop`) | **1,000** | **0** | 93,2% | **Giữ** |
| **C4 (Hard-negative mining)** | +2.000 FP khó nhất vào train | — | 1 | 44,9% | Bỏ |
| **C5 (Sửa cửa sổ + C3, 3 seed)** | `--cua-so-v2` + trung bình xác suất DL & TF-IDF | — | **0 / 0 / 0** | **98,6% / 99,1% / 99,0%** | **Khuyên dùng** |
| **C6 (Đo dao động 3 seed + Calib)** | Temperature scaling ($T = 0,79$) | — | 1–2 (mốc) | 83,5 ± 7,9% | Giữ quy trình đo |
| **C7 (Tổng quát hoá)** | Giữ riêng Juniper cho test | — | DL: 7/334, TF-IDF: 0/334 | 86,8% (TF-IDF) | Báo cáo rủi ro |
| **C8 (ONNX & độ trễ CPU)** | CPU 4 luồng | — | — | 105 ms trung bình / 229 ms p95 mỗi incident | Giữ PyTorch FP32 |

---

## 2. Chi tiết từng phần & Lý do phải làm như vậy

### Phần 0 & Phần 1: Cài đặt môi trường và sửa 2 lỗi hạ tầng (`691e01c`, `e3e4bc5`, `60036e3`)
- **Những gì đã làm:**
  - Cài `.venv` với `torch 2.14.1+cu130` nhận GPU RTX 5060 Ti (16 GB VRAM) và các thư viện trong `requirements.txt`.
  - Chạy `chay_tat_ca.py --nhanh` (6 bước) để kiểm tra luồng end-to-end.
  - Bổ sung cờ tuỳ chọn cho `chay_tat_ca.py`: `--prowl`, `--issue`, `--buoc-gd1`, `--ten`, `--fp-y-dinh` (giữ nguyên mặc định).
  - Sửa lỗi 1: API GitHub hết lượt tải `batfish` $\rightarrow$ thêm đường dự phòng bằng `git sparse clone`.
  - Sửa lỗi 2: `transformers 5.25` tự động tải kernel rotary từ Hugging Face Hub mỗi lần gọi `model.train()`, gây chậm gấp đôi (0,40s/bước so với 0,20s/bước), bị HTTP 429 và vi phạm quy tắc an toàn không chạy mã tải từ Hub $\rightarrow$ tắt bằng `USE_HUB_KERNELS=NO` (`use_kernels=False`) trong `code/model.py`.
- **Tại sao phải làm cách này:**
  - Nếu không có fallback `git sparse clone`, pipeline tải dữ liệu sẽ gãy ngay khi GitHub rate-limit IP.
  - Nếu không tắt `hub kernels`, không chỉ vi phạm an toàn mà còn tốn gấp đôi thời gian train (loss ở bước 400 vẫn y hệt 0,1732 chứng tỏ kernel tải về không hề cải thiện hội tụ).

### Mục B1: Thêm FP khó từ tài liệu thật (`0d44388`)
- **Những gì đã làm:**
  - Tạo 2 loại FP khó sau cờ `--fp-y-dinh` và `--fp-cfg-ngan`:
    1. *Intent $\rightarrow$ Config*: Đưa khung ticket ý định vào **cả TP lẫn FP** và làm bản nháp cấu hình giống thật hơn.
    2. *Cấu hình công khai ngắn*: Đoạn cấu hình ngắn chỉ có dòng định danh, lấy từ tài liệu thật.
  - Dựng benchmark `pub_v2_n12000_b1`.
- **Kết quả:** Trên benchmark 3.000 thử nghiệm, PR-AUC của TF-IDF giảm từ `0,998` xuống `0,944`, vector luật giảm từ `0,946` xuống `0,824`. Trên bản 12.000, TF-IDF giảm còn `0,980` (giảm FP `82,5%`, sót `3 TP`).
- **Tại sao phải làm cách này:**
  - Ban đầu, khi chỉ đưa từ vựng 5G vào FP mà không đưa vào TP, TF-IDF đạt PR-AUC `1,000` giả tạo vì nó chỉ học nhận diện từ khoá "5G" để đoán FP. Việc **đối xứng hoá khung ticket** giữa TP và FP buộc mô hình phải học đúng ngữ cảnh rò rỉ bí mật thay vì học vẹt từ khoá.

### Mục B2: Thêm cấu hình đa hãng có license (`6cea93e`)
- **Những gì đã làm:**
  - Tìm và tích hợp 6 nguồn cấu hình đa hãng có license rõ ràng (bao gồm `netutils`, `napalm-huawei-vrp`, v.v.) sau cờ `--cfg-da-hang`.
  - Sửa lỗi regex đoán hãng (cờ `(?m)` đặt sai vị trí giữa biểu thức).
- **Kết quả:** Số file khớp luật tăng từ `1.597` lên `1.849` (`+16%`), riêng file Huawei thật tăng từ `0` lên `22`.
- **Tại sao phải làm cách này:**
  - Benchmark gốc thiếu sự đa dạng hãng thiết bị (đặc biệt là Huawei). Tuy nhiên phải giữ sau cờ `--cfg-da-hang` để không làm thay đổi benchmark mặc định khi so sánh công bằng với mốc A1.

### Mục B3: Vỏ payload dài từ SWE-agent trajectories (`d72e647`)
- **Những gì đã làm:**
  - Tải dữ liệu SWE-agent trajectories (license CC BY 4.0), viết bộ chuyển đổi ghép nhiều session với ngân sách độ dài lớn sau cờ `--vo-dai`.
- **Kết quả:** Độ dài payload `llm_api` trung vị tăng từ `4,7 KB` lên `85 KB`, p90 toàn benchmark tăng từ `10,8 KB` lên `170 KB` (tăng `3,1 lần` trung vị chung). DL đạt PR-AUC `0,997` (`0 TP sót`, giảm `68,4% FP`); TF-IDF đạt `0,999` (`0 TP sót`, giảm `97,1% FP`).
- **Tại sao phải làm cách này:**
  - Trong thực tế, log/payload LLM API thường rất dài và chứa nhiều nhiễu hội thoại. Nếu chỉ test trên payload ngắn, ta không biết mô hình có bị "ngợp" hoặc mất dấu bí mật khi ngữ cảnh kéo dài hàng trăm KB hay không.

### Mục B4 & B5: Xử lý theo quy tắc an toàn
- **B4 (Samsung CredData / SecretBench):** Đã đọc script tải của CredData (Apache-2.0, `git fetch` ~300 repo ở commit cố định rồi chạy `obfuscate_creds.py`), nhưng **tạm hoãn chưa chạy** để hỏi ý kiến bạn trước theo đúng quy tắc trong `VIEC_CHO_CLAUDE.md`. SecretBench cần tài khoản Google BigQuery.
- **B5 (`nlile/misc-merged-claude-code-traces-v1`):** Không ghi rõ license nên **bỏ qua** để tránh rủi ro pháp lý.

### Phần 4: Giai đoạn 1 lớn trên toàn bộ 503.027 mẫu Prowl (`bfee271`)
- **Những gì đã làm:** Chạy giai đoạn 1 trên toàn bộ `503.027` mẫu Prowl với 2 biến thể (benchmark 12.000 và `--n 30000`).
- **Kết quả:** Bản 12.000 đạt PR-AUC `0,994`, giảm `96,8%` FP nhưng **sót 3 TP** $\rightarrow$ **Bỏ**.
- **Giải thích (giả thuyết, chưa kiểm chứng):** cả 3 TP bị sót đều thuộc nhóm nhãn đáng ngờ hoặc bị mất bằng chứng do cách cắt cửa sổ (C5), nên thêm dữ liệu giai đoạn 1 không sửa được. Chưa chạy lại giai đoạn 1 lớn với cửa sổ v2.

### Mục C1: DAPT — Domain-Adaptive Pretraining (`f75f46c`)
- **Những gì đã làm:** Gom ~20.000 đoạn văn bản công khai không nhãn (chỉ từ tập train để tránh rò rỉ), chạy MLM 2.000 bước (loss giảm từ `2,75` xuống `~1,2–1,4`), sau đó train tiếp giai đoạn 1–2.
- **Kết quả:** PR-AUC `0,991`, sót `1 TP`, chỉ giảm `57,8%` FP $\rightarrow$ **Bỏ**.
- **Tại sao không giữ:** DAPT giúp mô hình hiểu từ vựng miền mạng tốt hơn nhưng không giúp phân biệt ranh giới *bí mật thật vs nhiễu* tốt hơn, thậm chí làm giảm độ tách biệt ở ngưỡng Recall 100%.

### Mục C2: So sánh 5 backbone — RQ4 (`7398d5d`)
- **Những gì đã làm:** Chạy và so sánh 5 backbone khác nhau (tổng ~2 giờ GPU).
- **Kết quả:** `mmBERT-base` tốt nhất với PR-AUC `0,997`, giảm `98,2%` FP, nhưng **cả 5 backbone đều sót TP `pub-001089` và 3/5 sót `pub-008988`**.
- **Tại sao kết quả này cực kỳ quan trọng:** Nó chứng minh **nút thắt nằm ở dữ liệu và cách cắt cửa sổ, không nằm ở kiến trúc backbone**. Dù thay mô hình mạnh đến đâu mà đầu vào bị mất bằng chứng thì mô hình vẫn bó tay.

### Mục C3: Kết hợp DL + TF-IDF (`49ff610`)
- **Những gì đã làm:** Thêm cờ `--ket-hop` vào `evaluate.py`, thử 2 cách kết hợp: trung bình xác suất và trung bình hạng (rank averaging).
- **Kết quả:** Trung bình xác suất đạt PR-AUC `1,000`, **0 TP sót**, giảm `93,2%` FP $\rightarrow$ **Giữ**. (Trung bình hạng giảm FP nhiều hơn nhưng sót 1 TP nên loại).
- **Tại sao phải làm cách này:**
  - DL mạnh về ngữ cảnh dài và ngữ nghĩa, còn TF-IDF cực nhạy với các chuỗi/token đặc trưng của bí mật (như từ khoá, định dạng key) ngay cả khi chúng nằm ở vị trí bất lợi. Lấy trung bình xác suất giúp hai mô hình **bù trừ điểm mù cho nhau**. Ở seed 2026 cách này không sót TP nào, nhưng ở 2 seed khác vẫn sót 1 TP; phải thêm cửa sổ v2 (C5) thì cả 3 seed mới 0 TP sót.

### Mục C4: Hard-Negative Mining (`c7d2a6c`)
- **Những gì đã làm:** Sinh kho `28.025` FP mới từ nguồn train với seed khác, dùng mô hình mốc chấm điểm, lấy `2.000` FP có điểm cao nhất (64% là `tai_lieu_lenh`) trộn vào tập train giai đoạn 2.
- **Kết quả:** PR-AUC tăng nhưng mức giảm FP @Recall 100% tụt mạnh xuống `44,9%` và vẫn sót `1 TP` $\rightarrow$ **Bỏ**.
- **Tại sao thất bại:** Khi nhồi quá nhiều FP cực khó (rất giống TP) vào tập train, mô hình trở nên "nhát tay", kéo điểm của các TP yếu xuống theo. Khi chọn ngưỡng để đạt Recall 100% trên val, ngưỡng bị kéo tụt xuống quá thấp, làm hàng loạt FP thường bị lọt qua.

### Mục C5: Phát hiện cốt lõi — Sửa lỗi cắt cửa sổ (`--cua-so-v2`) & Nhãn v3 (`cc7d6bc`)
- **Những gì đã làm:**
  1. Kiểm tra các TP điểm thấp nhất trên val (`pub-011507`, v.v.) và phát hiện **lỗi cắt cửa sổ**: các chuỗi khớp thật (như G09, G18) nằm ở **mép** của một cửa sổ quanh đoạn nhiễu, nên thuật toán cũ tưởng đã bao phủ rồi, không tạo cửa sổ riêng; đến khi tokenize thì phần mép đó bị cắt cụt mất!
  2. Viết `--cua-so-v2`: một chuỗi khớp chỉ được coi là đã nằm trong cửa sổ khác nếu nó nằm ở **vùng giữa**; nếu nằm ở **mép**, bắt buộc phải cấp cho nó một cửa sổ riêng. (Nâng trung bình từ `1,50` lên `2,55` cửa sổ/incident).
  3. Thêm `--nhan-v3`: sửa lỗi nhãn như `pub-010061` (file test không có bí mật, luật neo đầu dòng không khớp do có số dòng, hoặc giá trị placeholder như `PASSWORD`) $\rightarrow$ loại bỏ 38 TP gắn nhãn sai.
- **Kết quả:**
  - `--cua-so-v2` kết hợp C3 trên **cả 3 seed** đều đạt **0 TP sót**, giảm FP **`98,6%` / `99,1%` / `99,0%`**.
- **Tại sao đây là phát hiện quan trọng nhất:**
  - Các TP bị sót không phải do model yếu hay thiếu dữ liệu: **model không được nhìn thấy đoạn bí mật**, vì đoạn đó bị cắt mất ở bước tiền xử lý. Sửa chỗ này loại được nguyên nhân chính gây sót TP trên benchmark (3/3 seed). Tuy vậy, DL dùng riêng vẫn dao động mạnh về mức giảm FP (51–83%), và kết quả mới đo trên benchmark tổng hợp.

### Mục C6: Temperature Scaling & Độ ổn định qua nhiều seed (`7c403a2`)
- **Những gì đã làm:** Chạy calibration (chọn nhiệt độ $T = 0,79$ trên val) và chạy lại cấu hình mốc với 3 seed khác nhau.
- **Kết quả:**
  - Calibration giúp ECE trên test giảm từ `0,018` xuống `0,009`, NLL từ `0,053` xuống `0,048`.
  - Mức giảm FP của mô hình mốc dao động tới `83,5 ± 7,9%` (sót 1–2 TP) giữa các seed $\rightarrow$ **A1 (`92,5%`) thực chất là một seed may mắn**.
- **Tại sao phải làm cách này:**
  - Nếu chỉ chạy 1 seed để báo cáo, kết quả rất dễ bị nhiễu do may rủi của việc khởi tạo/shuffle. Chạy 3 seed chứng minh rằng cấu hình khuyên dùng (C5 + C3) ổn định thực sự (`98,6–99,1%`, `0 TP sót`) chứ không phải ăn may.

### Mục C7: Kiểm tra tổng quát hoá (`995d981`)
- **Những gì đã làm:** Giữ riêng toàn bộ dữ liệu hãng **Juniper** cho tập test (không cho xuất hiện trong train), đo lường riêng theo nhóm.
- **Kết quả:** DL sót `7/334` TP của Juniper; TF-IDF sót `0/334` và giảm `86,8%` FP.
- **Tại sao phải làm cách này:** Để biết giới hạn thực sự của hệ thống khi gặp hãng thiết bị mới chưa từng thấy lúc huấn luyện, từ đó củng cố thêm lý do phải kết hợp DL với TF-IDF (C3).

### Mục C8: Xuất ONNX & Đo độ trễ CPU (`50102c3`)
- **Những gì đã làm:** Xuất mô hình `--cua-so-v2` sang ONNX, thử lượng tử hoá INT8 động, đo độ trễ trên CPU 4 luồng khi máy rảnh (3% CPU).
- **Kết quả:**
  - ONNX FP32 khớp PyTorch (lệch tối đa `2,7e-6`) nhưng **không nhanh hơn PyTorch**.
  - INT8 không nhanh hơn (`99 ms`) mà lại làm điểm lệch tới `0,33` $\rightarrow$ **Loại INT8**.
  - PyTorch FP32 trên CPU 4 luồng đạt trung bình `105 ms`, p95 `229 ms` mỗi incident.
- **Tại sao phải làm cách này:** Để kiểm chứng thực tế thay vì đoán mò rằng "ONNX/INT8 luôn nhanh hơn". Đo thực tế thì ONNX/INT8 không nhanh hơn, còn INT8 làm lệch điểm, nên giữ PyTorch FP32. Lý do vì sao ONNX không nhanh hơn thì chưa phân tích.

---

## 3. Nhận xét chung (bổ sung khi rà soát)

- **RQ4:** trên benchmark này, DL dùng riêng **chưa hơn** TF-IDF. Với payload dài (B3), TF-IDF giảm 97,1% FP, DL chỉ 68,4%. Với hãng chưa thấy (C7), TF-IDF sót 0 TP, DL sót 7. Giá trị của DL nằm ở việc **kết hợp** với TF-IDF (C3 + C5).
- Mọi số liệu đều đo trên benchmark tổng hợp từ nguồn công khai. Chỉ dùng để so sánh phương pháp, không dùng để suy ra mức giảm FP khi vận hành thật.

## 4. Các điểm cần bạn kiểm tra & quyết định
1. **B4:** Có cho phép chạy script tải Samsung CredData (`git fetch` ~300 repo ở commit cố định) hay không?
2. **Nhãn v4:** Các đoạn cấu hình $\ge 10$ dòng từ file test parser của `batfish` nhưng **không chứa bí mật** (ví dụ `pub-001089`, `pub-005137`) có nên chuyển sang nhãn FP không? (Đây là loại TP mà mọi backbone đều sót).
3. **Quyền push Git:** Tài khoản `nguyen220905` trước đó bị HTTP 403 khi push lên `andangiudayne/nexus`. Nhánh mới đã được tạo ở local và thử push theo yêu cầu của bạn.
