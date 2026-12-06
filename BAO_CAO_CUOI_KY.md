# Báo cáo cuối kỳ: Phân loại cảnh báo DLP thật/giả bằng deep learning (NEXUS 2026)

| | |
|---|---|
| **Sinh viên thực hiện** | *[điền họ tên, mã sinh viên, lớp]* |
| **Giảng viên hướng dẫn** | *[điền]* |
| **Thời gian** | 16/11/2026 – 17/12/2026 |
| **Mã nguồn** | https://github.com/andangiudayne/nexus |

> Mọi số liệu trong báo cáo đều đo trên **dữ liệu và luật regex công khai**. Nguồn của từng số: `runs/<tên>/danh_gia/ket_qua.json`, hoặc mục 10 của `TIEN_DO_VA_HUONG_PHAT_TRIEN.md`.

## Tóm tắt

Hệ thống chống rò rỉ dữ liệu (DLP) dựa trên regex tạo rất nhiều báo động giả (FP). Đề tài xây một model đặt sau DLP để tự đóng FP, với ràng buộc không bỏ sót cảnh báo thật (TP): ngưỡng được chọn trên val để giữ 100% TP. Vì không có dữ liệu DLP công khai có nhãn, chúng tôi dựng benchmark **NexusLeak-Pub** (12.000 incident) từ 22 nguồn công khai và một bộ 25 regex công khai. Model **HybridMIL** đọc các cửa sổ quanh chuỗi khớp regex bằng một encoder nhỏ (ettin-encoder-32m), kết hợp vector luật, và chỉ ra cửa sổ quyết định. Trên cách chia dữ liệu gốc với quy tắc nhãn v4, HybridMIL không sót TP nào ở 5 seed và lọc **97,5 ± 1,5%** FP, hơn TF-IDF ký tự 21,9 điểm (KTC 95%: 20,0–23,8); công cụ có sẵn CredSweeper lọc 0% và LLM zero-shot (Qwen2.5-7B) lọc 9,8% mà vẫn sót 1 TP. Tuy nhiên, kiểm tra trên **3 cách chia dữ liệu khác** cho thấy kết quả này lạc quan: HybridMIL sót TP ở 8/9 run và chỉ ngang TF-IDF (97,5% so với 97,8%). TP bị sót gần như đều là file test cấu hình mà quy tắc nhãn v4 tách TP/FP chỉ dựa vào IP nội bộ. Hạn chế chính: benchmark tổng hợp, nhãn sinh theo quy tắc, và ngưỡng recall 100% chọn trên val không đảm bảo 0 TP sót trên dữ liệu mới. Mô hình chạy khoảng 0,1 giây mỗi incident trên CPU (0,6 giây với payload trên 100 KB).

---

## 1. Bài toán và đóng góp

Hệ thống chống rò rỉ dữ liệu (DLP) dựa trên regex quét mọi nội dung gửi ra ngoài: request tới dịch vụ trợ lý AI, form web, chat. Hễ gặp chuỗi *trông giống* dữ liệu nhạy cảm (cấu hình thiết bị mạng, mật khẩu đã băm, community SNMP, khoá chia sẻ trước…), hệ thống tạo một *incident*. Phần lớn incident là **báo động giả (FP)**: tài liệu hướng dẫn có lệnh mẫu, template có placeholder, mã nguồn chứa regex, dữ liệu mẫu. Báo động giả ở mức "99%" đã được ghi nhận trong khảo sát chuyên viên SOC [16].

**Mục tiêu.** Xây một model đặt *sau* hệ thống DLP (chế độ *shadow*), chấm điểm từng incident để tự đóng các FP chắc chắn. Ràng buộc cứng là **không bỏ sót TP nào**: ngưỡng được chọn trên tập val sao cho giữ 100% TP, rồi mới đo trên tập test.

**Đóng góp:**
1. **Benchmark NexusLeak-Pub**, dựng hoàn toàn từ nguồn công khai bằng script (không phát hành lại dữ liệu), cùng **bộ 25 regex công khai** viết lại từ netconan/RANCID và các định dạng hash đã công bố.
2. **HybridMIL:** model đa cửa sổ (multiple-instance learning). Model chỉ đọc các cửa sổ quanh chuỗi khớp regex, kết hợp vector luật và đích gửi, và cho biết cửa sổ nào quyết định (giải thích được).
3. **Phân tích lỗi dữ liệu:** tìm ra lỗi cắt cửa sổ làm mất bằng chứng (cửa sổ v2) và các nhãn sai theo quy tắc (nhãn v4). Hai thay đổi này có tác dụng lớn hơn mọi thay đổi model đã thử; riêng nhãn v4 được chỉnh sau khi xem test, và kiểm tra trên cách chia mới cho thấy nó còn một điểm yếu cụ thể (mục 4.1).
4. **Đánh giá nghiêm ngặt và trung thực:** 5 seed, khoảng tin cậy bootstrap, ablation, đường recall – giảm FP, **kiểm tra lại trên 3 cách chia dữ liệu mới** (kết quả chính không giữ được, và được báo cáo như vậy), so sánh với công cụ có sẵn (CredSweeper) và LLM zero-shot, tổng quát hoá sang 2 hãng chưa thấy, payload dài đến 400 KB, đo độ trễ CPU, gói tái lập (phụ lục).

---

## 2. Dữ liệu

### 2.1 Nguồn công khai

Toàn bộ dữ liệu tải bằng `scripts/tai_ve.py`. Script ghi nguồn và license vào `data/MANIFEST_TAI_VE.json`, chỉ tải `.safetensors`/`.parquet`/`.jsonl`/`.csv`/file cấu hình, không tải file pickle hay file thực thi. Danh sách đầy đủ (22 nguồn) ở mục 2.1 của `TIEN_DO_VA_HUONG_PHAT_TRIEN.md`. Các nguồn chính:

| Vai trò | Nguồn | Quy mô | License |
|---|---|---|---|
| Giai đoạn 1: chuỗi bí mật thật/giả có nhãn người | Issue Reports 54k (Zenodo 10.5281/zenodo.17430335) [3] | 54.203 ứng viên, 761 regex | CC BY 4.0 |
| Giai đoạn 1 | Prowl secrets corpus (HF `Podric/prowl-secrets-corpus`) | 503.027 đoạn | CC BY-NC 4.0 |
| Giai đoạn 1 | egemma PII/secrets synthetic (HF) | ~16 nghìn mẫu | CC0 |
| Giai đoạn 1 (H11, đã thử, không giữ) | Samsung CredData (GitHub; tải lại mã nguồn từ 337 repo) | 54.795 dòng có nhãn người | Apache-2.0 |
| Nội dung TP: cấu hình thật | batfish `testconfigs` | ~1.700 file đa hãng | Apache-2.0 |
| Nội dung TP | NetConfigQA2.1 (HF) | 100 file Cisco IOS đầy đủ | CC BY-ND 4.0 |
| Nội dung TP | netpilot network-labs (GitHub) | 183 file lab | BSD-3 |
| Nội dung FP: lệnh mẫu | multivendor-cli-commands (HF) | 70.006 lệnh, 17 hãng | MIT |
| "Vỏ" payload | 2 bộ session trợ lý AI lập trình (HF) | ~1.000 session | MIT / CC BY 4.0 |
| Nguồn bộ regex | netconan (bộ lọc mật khẩu gốc RANCID) | – | Apache-2.0 |

Không có dataset công khai nào chứa sẵn cảnh báo DLP có nhãn. Vì vậy mỗi thành phần của một incident (vỏ payload, nội dung TP/FP, bộ luật, nhãn) được ghép từ một nguồn công khai (mục 3 của tài liệu chính).

### 2.2 Benchmark NexusLeak-Pub

- 12.000 incident, sinh với tham số `--pos 0.15`. Sau khi lọc theo luật và đổi nhãn v4, TP chiếm 15,0% (nhãn v4, 1.804 TP) đến 17,1% (nhãn v2, 2.053 TP). Chia train/val/test **theo nhóm nguồn**: một file cấu hình hay một session chỉ thuộc một split.
- 4 loại "vỏ": request API trợ lý AI (dán trực tiếp, đọc file qua công cụ, `cat` file), gateway LLM, chat UI, form web.
- TP: đoạn cấu hình công khai (giá trị bí mật được thay mới cùng định dạng), cấu hình do bộ sinh tạo, bảng kê thiết bị có IP nội bộ và mật khẩu. khoảng 25% TP (trừ bảng kê) được bọc như tài liệu markdown để tăng độ khó.
- FP: tài liệu lệnh có placeholder, mã nguồn chứa regex, template Jinja/Ansible, SQL seed, nhiễu web. 35% incident (cả TP lẫn FP) có thêm nhiễu dán kèm, nên model phải tự tìm cửa sổ quyết định.
- Chỉ giữ incident mà bộ 25 luật thật sự bắt được (giống hệ thống DLP thật).

### 2.3 Bộ 25 regex công khai

`code/regex_cong_khai.txt`, chia 4 nhóm:
- G01–G07: dòng định danh file cấu hình (`hostname`, `sysname`, `set system host-name`…);
- G08–G14: định dạng hash (Cisco type 5/7/8/9, Juniper `$9$`, Huawei cipher, bcrypt, sha-crypt);
- G15–G24: dòng cấu hình chứa bí mật (community SNMP, `enable secret`, khoá TACACS/RADIUS, `pre-shared-key`…), rút gọn từ netconan/RANCID;
- G25: IP RFC 1918 sau `ip address`/`host`/`neighbor`.

Gần như luật nào cũng khớp ở **cả TP lẫn FP**, nên chỉ nhìn regex thì không phân biệt được thật/giả. Đây chính là tính chất cốt lõi của bài toán.

### 2.4 Quy tắc gán nhãn

Nhãn được sinh theo quy tắc. Quy tắc đã được sửa ba lần, mỗi lần sau khi kiểm tra lỗi:

| Phiên bản | Cờ | Đoạn cấu hình công khai là TP khi | Lý do sửa |
|---|---|---|---|
| v1 | (mặc định cũ) | có chuỗi khớp luật không phải placeholder | – |
| v2 | `--nhan-v2` | có giá trị bí mật (luật G08–G25) **hoặc** ≥ 10 dòng cấu hình | đoạn chỉ có dòng `hostname` bị gán TP |
| v3 | `--nhan-v3` | như v2, coi `COMMUNITY`/`public`… là placeholder, và chuỗi khớp phải nằm trong chính nội dung TP | file test parser có giá trị mẫu (C5) |
| **v4** | `--nhan-v4` | có giá trị bí mật, **hoặc** ≥ 10 dòng **và** có định danh hạ tầng thật (IP RFC 1918, hostname/neighbor không phải tên mẫu) | file test parser batfish ≥ 10 dòng, không có bí mật, mọi model đều sót (N1) |

Nhãn v4 chỉ đổi nhãn, không đổi incident: 249 TP (12,1%) thành FP, trong đó 246 là file test parser batfish. Xem bằng mắt 20 mẫu ngẫu nhiên thì cả 20 đều đúng định nghĩa (mục 10.1, N1).

---

## 3. Phương pháp

### 3.1 HybridMIL

![Kiến trúc HybridMIL](docs/hinh/kien_truc.png)

- **Multiple-instance learning** [7]: mỗi incident là một túi cửa sổ. Chỉ cần một cửa sổ chứa bí mật thật là incident thành TP.
- **Loss:** focal loss [9] với `pos_weight` = √(FP/TP), cộng loss phụ trên cửa sổ điểm cao nhất.
- **Cửa sổ v2** (`--cua-so-v2`): chuỗi khớp chỉ được coi là "đã nằm trong cửa sổ khác" khi ở vùng giữa cửa sổ đó (cách mép ≥ 128 ký tự). Lý do là phần mép bị cắt khi tokenize (192 token), nên trước đây bằng chứng nằm ở mép không bao giờ tới được model (mục 5.1).

### 3.2 Huấn luyện 2 giai đoạn

1. **Giai đoạn 1:** học "chuỗi bí mật thật hay giả" trên nguồn có nhãn người (Issue Reports, Prowl, egemma), 2.000 bước.
2. **Giai đoạn 2:** học hình dạng incident trên NexusLeak-Pub, 3 epoch, batch 8 × tích luỹ 2, đánh giá val mỗi 200 bước, lưu checkpoint có PR-AUC val cao nhất.

Backbone chính: ettin-encoder-32m [12], chọn vì nhanh trên CPU. GPU dùng để thí nghiệm: RTX 5060 Ti 16 GB.

### 3.3 Chọn ngưỡng và baseline

- **Ngưỡng:** mức cao nhất vẫn giữ 100% TP trên **val**; không chọn lại ngưỡng sau khi xem test.
- **Số đo chính:** % FP bị lọc trên test (giảm FP) và số TP bị sót trên test. Phụ: PR-AUC.
- **Baseline:**
  - B0: DLP mặc định, mọi incident đều báo;
  - B1: hồi quy logistic trên vector luật;
  - B2: TF-IDF ký tự 3–5-gram trên cửa sổ + hồi quy logistic;
  - B3: công cụ có sẵn **CredSweeper** 1.20.0 [5] (Samsung, MIT) với bộ lọc ML (ONNX) của nó, chạy trên toàn bộ payload; điểm incident = xác suất ML cao nhất trong các phát hiện, 0 nếu không phát hiện gì. Công cụ được thiết kế cho mã nguồn, không cho cấu hình thiết bị mạng: đây là so sánh với công cụ có sẵn, không phải đánh giá công cụ đó;
  - B4: **LLM zero-shot** Qwen2.5-7B-Instruct [19] (Apache-2.0, 4-bit) đọc các cửa sổ giống HybridMIL; điểm = P(LEAK) từ logit token đầu (prompt ở phụ lục C).
- **Kết hợp DL + TF-IDF** (`evaluate.py --ket-hop`): trung bình xác suất của DL và B2. Không học thêm tham số nào trên val.

---

## 4. Kết quả chính (N2)

**Cấu hình chính thức:** cửa sổ v2, HybridMIL với ettin-encoder-32m, giai đoạn 1 cố định, giai đoạn 2 chạy với **5 seed** (2026, 1, 2, 3, 4). Ngưỡng mỗi phương pháp là ngưỡng cao nhất giữ 100% TP trên val; mọi số đo là trên test. Hai benchmark có **cùng 12.000 incident** và chỉ khác quy tắc nhãn. Nguồn số liệu: `runs/n2_bang/BANG.md`.

**Bảng 1. Benchmark nhãn v4** (`pub_v4_cs2_n12000`; test 1.947 incident: 211 TP, 1.736 FP)

| Phương pháp | PR-AUC (TB ± ĐLC) | TP sót (5 seed) | Giảm FP % (TB ± ĐLC) | Nhỏ nhất – lớn nhất |
|---|---|---|---|---|
| B0 DLP mặc định | 0,108 | 0/0/0/0/0 | 0,0 | – |
| B1 Hồi quy logistic trên vector luật | 0,931 | 0/0/0/0/0 | 4,5 | – |
| B2 TF-IDF ký tự + hồi quy logistic | 0,996 | 0/0/0/0/0 | 75,6 (KTC 95%: 73,6–77,6) | – |
| B3 CredSweeper (công cụ có sẵn, ML ONNX) | 0,186 | 0 | 0,0 | – |
| B4 LLM zero-shot (Qwen2.5-7B-Instruct, 4-bit) | 0,488 | **1** | 9,8 (KTC 95%: 8,4–11,2) | – |
| **DL HybridMIL** | 0,997 ± 0,002 | **0/0/0/0/0** | **97,5 ± 1,5** (KTC 95%: 96,9–98,1) | 95,0 – 98,6 |
| DL + TF-IDF (trung bình xác suất) | 0,998 ± 0,000 | 0/1/0/0/0 | 91,7 ± 6,6 (KTC 95%: 90,7–92,6) | 82,0 – 98,1 |

**Bảng 2. Benchmark nhãn v2** (`pub_v2_n12000_c5`; cùng incident; test 244 TP, 1.703 FP)

| Phương pháp | PR-AUC (TB ± ĐLC) | TP sót (5 seed) | Giảm FP % (TB ± ĐLC) | Nhỏ nhất – lớn nhất |
|---|---|---|---|---|
| B0 DLP mặc định | 0,125 | 0/0/0/0/0 | 0,0 | – |
| B1 Hồi quy logistic trên vector luật | 0,957 | 0/0/0/0/0 | 1,5 | – |
| B2 TF-IDF ký tự + hồi quy logistic | 1,000 | 0/0/0/0/0 | 91,4 (KTC 95%: 90,0–92,7) | – |
| B3 CredSweeper (công cụ có sẵn, ML ONNX) | 0,193 | 0 | 0,0 | – |
| DL HybridMIL | 0,999 ± 0,001 | 0/0/0/0/0 | 70,5 ± 12,4 (KTC 95%: 68,7–72,2) | 51,4 – 83,0 |
| **DL + TF-IDF (trung bình xác suất)** | 1,000 ± 0,000 | **0/0/0/0/0** | **96,7 ± 4,7** (KTC 95%: 96,1–97,3) | 88,4 – 99,1 |

B0–B4 không phụ thuộc seed của DL (một lần chạy). B4 chỉ chạy trên benchmark nhãn v4. **KTC 95%** là khoảng tin cậy bootstrap theo mẫu test (2.000 lần, ngưỡng giữ cố định theo val; với DL là KTC của trung bình 5 seed). KTC này chỉ phản ánh độ bất định do mẫu test; độ dao động theo seed thể hiện ở ĐLC. Mã: `code/khoang_tin_cay.py`, `code/baseline_credsweeper.py`, `code/baseline_llm.py`.

**So sánh cặp (bootstrap trên cùng mẫu test, trung bình 5 seed):**
- Nhãn v4: DL lọc nhiều hơn TF-IDF **21,9 điểm phần trăm FP (KTC 95%: 20,0–23,8)**; DL hơn DL + TF-IDF 5,8 điểm (5,0–6,6).
- Nhãn v2: DL kém TF-IDF 20,9 điểm (KTC 95%: 19,0–22,9); DL + TF-IDF hơn TF-IDF **5,4 điểm (4,2–6,6)**.

**Đọc kết quả:**
1. **Chỉ nhìn regex thì gần như không lọc được gì.** B1 học trọng số trên vector 25 luật mà chỉ giảm 1,5–4,5% FP khi phải giữ 100% TP. Lý do là cùng một luật khớp ở cả TP lẫn FP; phải đọc nội dung mới phân biệt được.
2. **Trên cách chia này, với nhãn v4, DL đơn lẻ là phương pháp tốt nhất:** 0 TP sót ở cả 5 seed, giảm 97,5 ± 1,5% FP, trong khi TF-IDF chỉ giảm 75,6%. Trên 1.736 FP của test, DL còn để lại 25–87 FP tuỳ seed (25 / 44 / 27 / 87 / 35), còn TF-IDF để lại 423. **Nhưng kết quả này không giữ được khi đổi cách chia dữ liệu** (mục 4.1): lợi thế của DL so với TF-IDF ở đây chủ yếu do ngưỡng của TF-IDF bị một TP val (`pub-010181`) kéo xuống.
3. **Với nhãn v2, kết quả ngược lại:** DL đơn lẻ dao động mạnh (51–83%), còn DL + TF-IDF tốt nhất (96,7%). Ngưỡng của DL bị các file test parser kéo xuống, vì nhãn v2 coi chúng là TP chỉ vì dài ≥ 10 dòng. Nhãn v4 loại đúng nhóm này.
4. **Kết hợp với TF-IDF có thể làm hại khi TF-IDF yếu.** Trên nhãn v4, seed 1, DL + TF-IDF sót TP `pub-011532` (file test có `neighbor 10.1.1.1`, dán sau tài liệu có lệnh mẫu). DL giữ được TP này (điểm 0,070, ngưỡng 0,008), nhưng TF-IDF chấm thấp (0,061) nên điểm trung bình rơi xuống dưới ngưỡng kết hợp.
5. **Kết quả một lần chạy có nhiễu lớn** (độ lệch chuẩn từ ±1,5 đến ±12,4 điểm). Đây là lý do mọi kết luận chính đều dựa trên 5 seed.
6. **Công cụ có sẵn và LLM zero-shot không giải được bài toán ở recall 100%.** CredSweeper (B3, công cụ tìm bí mật trong mã nguồn của Samsung) không phát hiện gì ở 54,5% TP, vì bộ luật của nó không bao phủ cú pháp cấu hình thiết bị mạng; muốn giữ mọi TP thì phải giữ mọi incident (giảm FP 0%). LLM zero-shot (B4) bị đánh lừa bởi "hình dạng" bí mật trong SQL seed và template (89% và 71% bị chấm LEAK) và chấm gần 0 cho một TP val, nên ngưỡng recall 100% chỉ lọc được 9,8% FP mà vẫn sót 1 TP test. LLM cũng chậm hơn: đo lại trên GPU rảnh (200 incident test, batch 1), trung bình 351 ms và p95 742 ms mỗi incident **trên GPU**, so với 97 ms trung bình của HybridMIL **trên CPU** 4 luồng (mục 5.6). Chi tiết: mục 10.1, H9 và H10 của tài liệu chính.
7. **Các con số của cách chia này không giữ nguyên trên cách chia khác** (mục 4.1): cần đọc Bảng 1–2 cùng với Bảng 1b.

![Kết quả chính](docs/hinh/ket_qua_chinh.png)

*Lưu ý: đây là kết quả trên benchmark tổng hợp (mục 7), không phải mức giảm FP khi vận hành thật.*

### 4.1 Kiểm tra trên cách chia dữ liệu mới (H1)

**Vì sao cần.** Quy tắc nhãn v4 được chỉnh sau khi xem các TP bị sót, trong đó có TP của tập test (mục 7). Vì vậy test ở Bảng 1 không còn hoàn toàn "chưa thấy". Để kiểm tra, dựng lại benchmark với **3 cách chia mới** (`build_public_bench.py --muoi-chia chia1/2/3`: thêm "muối" vào khoá trước khi băm, nên mỗi file cấu hình và mỗi session rơi vào split khác). Cùng 12.000 incident sinh ra, cùng quy tắc nhãn; test mới chỉ chung với test cũ 5–12 file cấu hình công khai (mức trùng ngẫu nhiên). Không bật cờ thì dữ liệu giống hệt từng byte bản cũ. Mỗi cách chia × 2 quy tắc nhãn chạy 3 seed (2026, 1, 2): 18 run.

**Bảng 1b. Ba cách chia mới, cấu hình chính thức.** Mỗi ô: TP sót theo seed 2026/1/2 / giảm FP % (TB ± ĐLC qua 3 seed). TF-IDF không phụ thuộc seed. Dòng "cũ" là 3 run cùng seed của Bảng 1–2. Nguồn: `runs/h1_bang/BANG.md`.

| Nhãn | Cách chia | Test TP / FP | TF-IDF (B2) | DL HybridMIL | DL + TF-IDF |
|---|---|---|---|---|---|
| v4 | cũ | 211 / 1.736 | 0/0/0 / 75,6 | **0/0/0 / 98,2 ± 0,6** | 0/1/0 / 93,0 ± 4,8 |
| v4 | chia1 | 303 / 1.431 | 3/3/3 / 97,8 | 1/0/1 / 94,4 ± 2,7 | 2/3/2 / 97,7 ± 0,0 |
| v4 | chia2 | 261 / 1.612 | 1/1/1 / 98,1 | 7/3/2 / 99,2 ± 0,2 | 8/8/4 / 99,3 ± 0,0 |
| v4 | chia3 | 298 / 1.551 | 0/0/0 / 97,6 | 3/3/2 / 99,0 ± 0,8 | 2/3/0 / 98,6 ± 0,9 |
| v4 | **gộp 9 run mới** | – | sót ở 6/9 run / 97,8 ± 0,2 | **sót ở 8/9 run** / 97,5 ± 2,7 | sót ở 8/9 run / 98,5 ± 0,8 |
| v2 | cũ | 244 / 1.703 | 0/0/0 / 91,4 | 0/0/0 / 69,8 ± 16,4 | **0/0/0 / 98,9 ± 0,2** |
| v2 | chia1 | 341 / 1.393 | 0/0/0 / 96,8 | 1/1/1 / 100,0 ± 0,0 | 1/1/1 / 99,9 ± 0,0 |
| v2 | chia2 | 302 / 1.571 | 0/0/0 / 63,3 | 0/0/0 / 82,1 ± 14,8 | 0/0/0 / 95,2 ± 3,2 |
| v2 | chia3 | 334 / 1.515 | 0/0/0 / 49,4 | 0/0/0 / 57,9 ± 10,5 | 0/0/0 / 49,8 ± 2,4 |
| v2 | **gộp 9 run mới** | – | 0 sót / 69,8 ± 21,1 | sót ở 3/9 run / 80,0 ± 20,4 | sót ở 3/9 run / 81,6 ± 24,0 |

Hiệu giảm FP DL − TF-IDF (bootstrap trên cùng mẫu test, trung bình 3 seed; `runs/h2_ktc_h1/KTC.md`):
- nhãn v4: chia1 −3,4 điểm (KTC 95%: −4,2 đến −2,7), chia2 +1,1 (+0,6 đến +1,6), chia3 +1,4 (+0,8 đến +2,0); so với +21,9 (+20,0 đến +23,8) ở chia cũ;
- nhãn v2: chia1 +3,2 (+2,3 đến +4,2), chia2 +18,8 (+16,1 đến +21,5), chia3 +8,5 (+5,8 đến +10,9); so với −20,9 ở chia cũ.

![Kiểm tra trên cách chia mới](docs/hinh/chia_lai.png)

**Đọc kết quả:**
1. **Kết quả chính của Bảng 1 không giữ được.** Với nhãn v4, DL sót TP ở 8/9 run (1–7 TP mỗi run, tổng 12 TP khác nhau). Giảm FP của DL vẫn cao (91,6–99,4%), nhưng TF-IDF cũng đạt 97,6–98,1% (và cũng sót TP ở 2/3 cách chia). Khoảng cách 21,9 điểm ở chia cũ thu về −3,4 đến +1,4 điểm.
2. **TP bị sót gần như cùng một loại.** 11/12 TP mà DL sót (nhãn v4) là file test parser batfish, không có bí mật, chỉ có IP nội bộ kiểu `10.0.0.1`, nên v4 vẫn giữ là TP. Các file cùng loại mà không có IP RFC 1918 thì v4 đổi thành FP. Model phải tách hai nhóm gần như giống hệt nhau, và chỉ cần vài file như vậy rơi vào val/test là ngưỡng recall 100% thay đổi. Xem bằng mắt 10 TP có điểm DL thấp nhất ở mỗi cách chia (seed 2026): 27/30 là file cấu hình batfish; trừ `pub-006767` (điểm 3 dưới đây), mọi TP bị sót trong đó đều là file test thuộc loại trên.
3. **Một TP không phương pháp nào thấy được.** Ở chia1, `pub-006767` (bảng kê thiết bị có mật khẩu) bị sót ở cả hai quy tắc nhãn: không luật nào khớp vào bảng kê, incident chỉ được tạo vì một luật khớp nhầm chuỗi `PASS:` trong log test dán kèm. Mọi cửa sổ đều nằm trong log test, nên bằng chứng không bao giờ tới được model. Đây là giới hạn của thiết kế "chỉ đọc cửa sổ quanh chuỗi khớp".
4. **Với nhãn v2, không có phương pháp nào luôn tốt nhất.** DL + TF-IDF tốt nhất ở chia cũ và chia2, nhưng ở chia3 chỉ 49,8% (kém DL 57,9%). Giảm FP của mọi phương pháp dao động rất mạnh theo cách chia (TF-IDF 49–97%), vì ngưỡng recall 100% do vài TP val điểm thấp nhất quyết định.
5. **Hệ quả:** một con số giảm FP trên một cách chia không đủ để so hai phương pháp ở ràng buộc recall 100%. Các kết luận ở mục 6 đã được sửa theo bảng này.

---

## 5. Phân tích

### 5.1 Lỗi cắt cửa sổ (C5)

Trên benchmark nhãn v2 với cách cắt cửa sổ cũ, mọi backbone đều sót 1–3 TP. Kiểm tra nhãn theo confident learning [14], rồi xem bằng mắt 15 TP điểm thấp nhất trên val, cho thấy:
- Cả 5 TP điểm thấp nhất (0,026–0,046) chỉ còn **một** cửa sổ, nằm quanh đoạn nhiễu dán kèm.
- Bí mật thật (ví dụ `password 7 …`) nằm trong khoảng ±256 ký tự của cửa sổ đó, nên hàm cắt cửa sổ coi là "đã có" và không tạo cửa sổ riêng.
- Nhưng bí mật nằm ở **mép** cửa sổ, và mép bị cắt khi tokenize (192 token), nên model không bao giờ thấy.

**Cửa sổ v2** (`--cua-so-v2`) sửa lỗi này: chuỗi khớp chỉ được coi là "đã có" khi nằm ở vùng giữa cửa sổ khác. Incident, nhãn và payload giữ nguyên; trung bình số cửa sổ mỗi incident tăng từ 1,50 lên 2,55.

| Trên test nhãn v2 (3 seed: 2026 / 1 / 2) | DL TP sót | DL giảm FP (%) | DL + TF-IDF TP sót | DL + TF-IDF giảm FP (%) |
|---|---|---|---|---|
| Cửa sổ cũ | 1 / 1 / 2 | 92,5 / 80,5 / 77,6 | 0 / 1 / 1 | 93,2 / 92,2 / 95,6 |
| **Cửa sổ v2** | **0 / 0 / 0** | 51,4 / 83,0 / 75,0 | **0 / 0 / 0** | **98,6 / 99,1 / 99,0** |

![Trước/sau cửa sổ v2](docs/hinh/cua_so_v2.png)

Bài học: trước khi đổ lỗi cho nhãn hay backbone, cần kiểm tra **đầu vào thực sự của model**. Sửa cách cắt cửa sổ có tác dụng hơn mọi thay đổi model đã thử (mục 5.5).

### 5.2 Ablation (N3) và đường recall – giảm FP (N4)

**Ablation (RQ3).** Benchmark nhãn v4. Mỗi dòng chỉ đổi **một** thành phần so với cấu hình chính thức, chạy 3 seed (2026, 1, 2). Dòng "chính thức" là 3 run cùng seed của N2. Nguồn: `runs/n3_bang/BANG.md`.

**Bảng 3. Ablation trên test nhãn v4** (211 TP, 1.736 FP)

| Cấu hình | DL PR-AUC | DL TP sót (2026/1/2) | DL giảm FP % (TB ± ĐLC) | DL + TF-IDF TP sót | DL + TF-IDF giảm FP % |
|---|---|---|---|---|---|
| **Chính thức** | 0,9983 | **0/0/0** | **98,2 ± 0,6** | 0/1/0 | 93,0 ± 4,8 |
| Bỏ vector luật | 0,9978 | 1/0/2 | 96,6 ± 3,2 | 0/0/0 | 93,4 ± 4,5 |
| Bỏ đặc trưng host | 0,9985 | **0/0/0** | **98,3 ± 0,4** | 0/0/0 | 90,4 ± 6,5 |
| Chỉ attention pooling (bỏ nhánh max) | 0,9977 | 3/0/0 | 96,8 ± 1,6 | 0/1/0 | 94,9 ± 4,6 |
| BCE thay focal loss | 0,9935 | 0/0/1 | 97,7 ± 0,9 | 0/0/0 | 83,4 ± 10,0 |
| Bỏ giai đoạn 1 | 0,9980 | 2/0/3 | 98,6 ± 0,7 | 0/0/0 | 92,1 ± 4,9 |

![Ablation](docs/hinh/ablation.png)

- Chỉ cấu hình chính thức và bản bỏ host giữ 0 TP sót ở cả 3 seed.
- Bỏ giai đoạn 1 sót nhiều nhất (5 TP trên 3 seed), dù giảm FP trung bình cao nhất. Điều này gợi ý giai đoạn 1 giúp giữ các TP khó hơn là giúp lọc thêm FP.
- Bỏ vector luật hoặc nhánh max-pool đều sót 3 TP trên 3 seed, và giảm FP dao động hơn.
- Focal loss so với BCE: giảm FP gần như nhau, nhưng PR-AUC của BCE thấp hơn rõ (0,9935 so với 0,9983).
- Đặc trưng host không đóng góp đo được. Trong benchmark, host đích được chọn theo cùng một phân bố cho TP và FP, nên kết quả này là dự kiến; trên dữ liệu thật có thể khác.
- Mọi TP bị sót đều là file test batfish vẫn là TP theo nhãn v4 (`pub-011532`, `pub-000043`, `pub-004460`, `pub-005074`).
- Khác biệt chỉ là 1–5 TP trên 3 × 211 TP, với 3 seed. Đây là xu hướng, chưa đủ để khẳng định chắc chắn về mặt thống kê.

**Đường recall – giảm FP (N4).** Cấu hình chính thức, seed 2026. Ngưỡng chọn trên val theo recall mục tiêu, đo trên test. Script: `code/duong_recall.py`.

**Bảng 4. Giảm FP trên test theo recall mục tiêu**

| Recall mục tiêu (val) | DL: TP sót / giảm FP | TF-IDF: TP sót / giảm FP | DL + TF-IDF: TP sót / giảm FP |
|---|---|---|---|
| 100% | 0/211 / **98,6%** | 0/211 / 75,6% | 0/211 / 88,5% |
| 99% | 1/211 / 98,9% | 1/211 / 97,9% | 1/211 / 98,8% |
| 95% | 5/211 / 99,8% | 6/211 / 99,2% | 4/211 / 99,7% |

![Đường recall – giảm FP](docs/hinh/duong_recall_giam_fp.png)

Chỉ cần chấp nhận sót 1 TP, TF-IDF đã đạt 97,9%, kém DL 1 điểm. Lợi thế lớn của DL (23 điểm ở recall 100%) đến từ việc giữ được vài TP khó cuối cùng mà không phải hạ ngưỡng. Với DLP, sót một rò rỉ thật đắt hơn nhiều so với vài FP, nên ngưỡng recall 100% là tiêu chí đúng; nhưng cũng cần thấy khoảng cách ở các mức recall thấp hơn là nhỏ.

### 5.3 So sánh backbone (C2, N6)

**C2 (RQ4):** 5 backbone, benchmark nhãn v2, cửa sổ cũ, seed 2026, cùng test với mốc. Thời gian đo khi GPU đang chạy song song việc khác, nên chỉ để tham khảo.

| Backbone | DL PR-AUC (test) | DL TP sót | DL giảm FP (%) | Thời gian giai đoạn 1 + 2 (phút) |
|---|---|---|---|---|
| ettin-encoder-32m | 0,987 | 1 | 92,5 | 4,6 + 15,1 |
| mmBERT-small | 0,994 | 3 | 98,9 | 10,1 + 21,8 |
| ettin-encoder-150m | 0,991 | 3 | 90,8 | 12,0 + 16,6 |
| SecureBERT2.0-base | 0,991 | 3 | 95,1 | 8,8 + 13,3 |
| mmBERT-base | **0,997** | 1 | **98,2** | 10,4 + 15,1 |

- Backbone lớn hơn cho PR-AUC cao hơn, nhưng **không backbone nào hết sót TP**.
- Cả 5 backbone đều sót cùng TP `pub-001089`: file test parser batfish, đúng loại mà nhãn v4 chuyển thành FP.

**N6, H5 (mmBERT-base với cấu hình chính thức, 3 seed):** nhãn v4, cửa sổ v2, giai đoạn 1 `runs/gd1_mmBERT-base_daydu`, seed 2026 (N6), 1 và 2 (H5); so với ettin-encoder-32m cùng seed (N2). Mỗi ô ghi seed 2026 / 1 / 2, rồi trung bình ± độ lệch chuẩn.

| Backbone (test nhãn v4) | DL PR-AUC (TB) | DL TP sót | DL giảm FP (%) | DL + TF-IDF: TP sót, giảm FP (%) | Kích thước model |
|---|---|---|---|---|---|
| ettin-encoder-32m | **0,9983** | 0 / 0 / 0 | 98,6 / 97,5 / 98,4 → **98,2 ± 0,6** | 0 / 1 / 0; 93,0 ± 4,8 | 129 MB |
| mmBERT-base | 0,9973 | 0 / 0 / 0 | 94,6 / 95,3 / 97,8 → 95,9 ± 1,7 | 0 / 0 / 0; 95,0 ± 1,6 | 1,23 GB |

- Sau khi sửa cửa sổ và nhãn, cả hai backbone đều không sót TP nào ở cả 3 seed. Backbone lớn **không** tốt hơn: mmBERT-base giảm FP thấp hơn ettin-32m ở **từng** seed (chênh −4,0; −2,2; −0,6 điểm).
- Với mmBERT, kết hợp DL + TF-IDF ổn định hơn (0 sót ở cả 3 seed), nhưng vẫn thấp hơn DL ettin-32m một mình.
- mmBERT-base lớn gấp khoảng 10 lần và chậm hơn nhiều: một run giai đoạn 2 chạy một mình trên GPU mất khoảng 43 phút cả huấn luyện lẫn đánh giá; hai run chạy cùng lúc làm tràn bộ nhớ GPU 16 GB. Ettin-encoder-32m vẫn là lựa chọn hợp lý.
- Chỉ so trên cách chia gốc; chưa chạy mmBERT trên 3 cách chia mới (mục 4.1).

### 5.4 Tổng quát hoá (C7, N5, H3)

**C7 (cấu hình cũ: nhãn v2, cửa sổ cũ):**
- *Topology chưa thấy* (NetConfigQA LabD, chỉ có trong test): 0/18 TP sót.
- *Hãng chưa thấy* (`--giu-rieng-hang juniper`, mọi cấu hình Juniper và bộ sinh Junos chỉ nằm trong test): DL sót **7/334** TP Juniper và giảm 65,6% FP. TF-IDF không sót TP nào và giảm 86,8% FP.

**N5 (lặp lại C7 với cửa sổ v2, 3 seed).** Để tách tác dụng của cửa sổ khỏi tác dụng của nhãn, chạy hai thiết lập:
- *nhãn v2 + cửa sổ v2*: cùng payload, vector luật và nhãn với C7, chỉ khác cửa sổ;
- *nhãn v4 + cửa sổ v2*: cấu hình chính thức.

Nguồn: `runs/n5_bang.md` và mục 10.1 (N5) của `TIEN_DO_VA_HUONG_PHAT_TRIEN.md`.

**Bảng 5. Hãng chưa thấy (Juniper chỉ có ở test).** Mỗi ô: TP Juniper sót / giảm FP %; seed 2026 / 1 / 2.

| Thiết lập | TP Juniper | DL | TF-IDF | DL + TF-IDF |
|---|---|---|---|---|
| C7: nhãn v2, cửa sổ cũ (1 seed) | 334 | 7 / 65,6 | 0 / 86,8 | 0 / 95,2 |
| Nhãn v2, cửa sổ v2 | 334 | 0, 0, **5** / 99,1, 98,9, 99,1 | 3 / 99,3 | 1, 0, 3 / 99,1, 99,4, 99,4 |
| Nhãn v4, cửa sổ v2 | 308 | 0, 0, 0 / 96,7, **22,1**, 82,6 | 0 / 97,6 | 1, 1, 1 / 98,9, 98,5, 98,8 |
| Nhãn v4, cửa sổ v2, **thêm seed 3, 4** (H3) | 308 | **1**, 0 / 98,4, 94,6 | 0 / 97,6 | 1, 0 / 98,9, 98,4 |

TF-IDF không phụ thuộc seed. Ở nhãn v4, ngoài Juniper DL còn sót 1 TP Palo Alto `pub-011336` ở seed 2026 (điểm 0,0109, ngưỡng 0,0110) và seed 3. Gộp 5 seed nhãn v4: DL giảm FP **78,9 ± 32,3%** (22,1–98,4%), sót 1 TP Juniper (seed 3); DL + TF-IDF 98,7 ± 0,2%, sót 1 TP Juniper ở 4/5 seed.

**Hãng chưa thấy thứ hai: Huawei (H3).** `--giu-rieng-hang huawei --cfg-da-hang --nhan-v4 --cua-so-v2`: mọi cấu hình Huawei công khai và bộ sinh `huawei_vrp` chỉ nằm trong test (329 TP Huawei; chỉ 6 là cấu hình thật, 323 do bộ sinh). 3 seed (2026 / 1 / 2).

**Bảng 5b. Hãng chưa thấy: Huawei.** Mỗi ô: TP Huawei sót / TP sót tổng / giảm FP %.

| Phương pháp | Seed 2026 | Seed 1 | Seed 2 | TB ± ĐLC giảm FP |
|---|---|---|---|---|
| DL | 0 / 0 / 95,0 | 0 / **3** / 98,8 | 0 / **1** / 98,6 | 97,5 ± 2,1 |
| TF-IDF | 0 / 0 / 96,4 | 0 / 0 / 96,4 | 0 / 0 / 96,4 | 96,4 |
| DL + TF-IDF | 0 / 0 / 96,6 | 0 / 0 / 98,7 | 0 / 0 / 97,3 | **97,5 ± 1,1** |

![Tổng quát hoá sang hãng chưa thấy](docs/hinh/tong_quat_hoa.png)

- **Cửa sổ v2 giúp DL tổng quát hoá tốt hơn, nhưng chưa ổn định.** Chỉ đổi cửa sổ (giữ nhãn v2): số TP Juniper bị sót giảm từ 7 xuống 0 ở 2/3 seed, còn seed 2 vẫn sót 5. Giảm FP tăng từ 65,6% lên khoảng 99%.
- Với nhãn v4, DL không sót TP Juniper nào ở cả 3 seed, nhưng **giảm FP dao động rất mạnh** (22–97%). Ở seed 1, ngưỡng recall 100% bị một TP val (không phải Juniper) điểm rất thấp kéo xuống 0,0015.
- **TF-IDF là phương pháp ổn định nhất trên hãng chưa thấy với nhãn v4** (0 sót, 97,6%). DL + TF-IDF ổn định về giảm FP (98,5–98,9%) nhưng sót đúng 1 TP Juniper ở mỗi seed.
- **Huawei:** DL không sót TP Huawei nào và không bất ổn như Juniper (95,0–98,8%). Nhưng thiết lập này dễ hơn nhiều: TP Huawei gần như đều do bộ sinh tạo, định dạng khác hẳn mọi FP (điểm DL thấp nhất của TP Huawei là 0,9993). Vì vậy chưa thể kết luận độ bất ổn chỉ riêng Juniper.
- Ở cả hai hãng, TP mà DL sót đều là file test batfish của **hãng đã thấy** (giống mục 4.1), không phải TP của hãng chưa thấy.
- Kết luận: với một hãng chưa có trong dữ liệu huấn luyện, chưa phương pháp nào vừa 0 sót vừa ổn định ở mọi thiết lập. TF-IDF ổn định nhất (0 sót ở cả hai hãng). Khi triển khai cho hãng mới, nên giữ TF-IDF làm lưới an toàn hoặc bổ sung dữ liệu của hãng đó.

### 5.5 Những gì không hiệu quả

Các thí nghiệm dưới đây chạy trên benchmark nhãn v2, cửa sổ cũ, seed 2026, cùng test với mốc A1. Tiêu chí giữ một thay đổi: 0 TP sót trên test và giảm FP tốt hơn mốc.

| Thử nghiệm | DL PR-AUC | DL TP sót | DL giảm FP (%) | Kết luận |
|---|---|---|---|---|
| Mốc A1 | 0,987 | 1 | 92,5 | – |
| DAPT: MLM 2.000 bước trên 20 nghìn đoạn văn bản công khai [8] | 0,991 | 1 | 57,8 | bỏ |
| Hard-negative mining: thêm 2.000 FP khó nhất | 0,993 | 1 | 44,9 | bỏ |
| Giai đoạn 1 lớn: 484.906 mẫu, 20.000 bước | 0,994 | 3 | 96,8 | bỏ |
| Backbone lớn nhất (mmBERT-base, C2) | 0,997 | 1 | 98,2 | bỏ (vẫn sót; trên cấu hình chính thức thì 0 sót nhưng kém ettin-32m, mục 5.3) |

**Giai đoạn 1 với Samsung CredData (H11).** CredData [20] là bộ dữ liệu bí mật trong mã nguồn có **nhãn người** (Apache-2.0); chỉ phát hành nhãn, mã nguồn phải tải lại từ GitHub. Đọc được 54.795 dòng có nhãn (325/337 repo; giá trị bí mật được làm mờ), thêm vào giai đoạn 1 (chia train/val theo repo), giữ nguyên mọi thứ khác. Trên cấu hình chính thức (nhãn v4, cửa sổ v2), so với N2 cùng seed 2026 / 1 / 2:

| Giai đoạn 1 | DL TP sót | DL giảm FP % (TB ± ĐLC) | DL + TF-IDF giảm FP % |
|---|---|---|---|
| Cũ | **0/0/0** | **98,2 ± 0,6** | 93,0 ± 4,8 |
| + CredData | 0/0/1 | 97,6 ± 1,4 | 85,7 ± 9,4 |

Không đạt tiêu chí (0 sót ở cả 3 seed và giảm FP tốt hơn), nên **không giữ**.

Cả bốn thay đổi trong bảng trên và CredData đều không hết sót TP hoặc không cải thiện giảm FP. Các TP bị sót luôn là TP có nhãn đáng ngờ, hoặc TP bị mất bằng chứng do cách cắt cửa sổ. Vấn đề thứ hai được sửa bằng cửa sổ v2 (5.1); vấn đề thứ nhất chỉ được sửa một phần bằng nhãn v4 (2.4), vì nhóm file test batfish có IP nội bộ vẫn là điểm yếu (mục 4.1). Thêm FP khó còn làm ngưỡng tệ hơn, vì vấn đề nằm ở các TP điểm thấp chứ không ở FP.

Temperature scaling (C6) giảm sai số hiệu chỉnh ECE trên test khoảng 2–5 lần, nhưng không đổi thứ hạng điểm. Vì vậy nó không ảnh hưởng tiêu chí TP sót / giảm FP; chỉ giữ làm công cụ đo.

### 5.6 Độ trễ và payload dài (C8, H4)

Model (ettin-encoder-32m, cửa sổ v2) xuất sang ONNX: điểm lệch tối đa 2,7·10⁻⁶ so với PyTorch, file 129 MB. Đo trên CPU Xeon E5-2686 v4, batch 1, 500 incident test (trung bình 2,51 cửa sổ/incident):

| ms / incident (TB / trung vị / p95) | 4 luồng | 1 luồng |
|---|---|---|
| Đầu-cuối (regex + cắt cửa sổ + tokenize + ONNX) | 104,7 / 90,8 / 229,1 | 241,7 / 198,8 / 582,1 |
| Chỉ model, PyTorch CPU | 82,1 / 70,8 / 186,8 | 233,4 / 193,1 / 552,5 |

- Khoảng 0,1 giây mỗi incident với 4 luồng, đủ để chấm từng cảnh báo ở chế độ shadow (demo: `docs/demo_shadow.md`).
- Trên CPU này, ONNX Runtime không nhanh hơn PyTorch. Lượng tử hoá INT8 không nhanh hơn mà còn làm điểm lệch tới 0,33, nên không dùng: ngưỡng recall 100% rất nhạy với độ lệch điểm.

**Đo lại trên checkpoint chính thức và payload dài (H4).** Checkpoint `runs/n2_v4_cs2_s2026`, 4 luồng, 500 incident test. Benchmark cũ chỉ lưu 12.000 ký tự đầu của payload, nên đã thêm cờ `--giu-toan-van` (không đổi incident, nhãn hay cửa sổ) để đo trên **toàn bộ** payload dài:

| ms / incident (TB / trung vị / p95) | Payload trung vị (ký tự) | Chỉ model ONNX | Đầu-cuối ONNX |
|---|---|---|---|
| Benchmark chính | 1.410 | 94,0 / 76,9 / 208,0 | 96,6 / 81,3 / 211,9 |
| Payload dài (`--vo-dai`), tất cả | 4.509 (tối đa 384.502) | 96,1 / 76,7 / 222,3 | 230,9 / 138,4 / 737,8 |
| Payload dài, riêng > 100 KB (97 incident) | – | – | 618,1 / 600,9 / 954,5 |

- Thời gian chạy model không đổi theo độ dài (luôn ≤ 8 cửa sổ); phần tăng thêm là quét regex và giải escape trên toàn văn. Với payload > 100 KB, khoảng 0,6 giây mỗi incident: vẫn đủ cho chế độ shadow.
- Đo khi GPU đang chạy song song các thí nghiệm khác, nên CPU không rảnh hoàn toàn.

**Phân loại trên payload dài (H4, 3 seed, test 268 TP).** DL giảm FP 93,3 ± 2,9% nhưng sót 1 TP (file test batfish) ở cả 3 seed; TF-IDF 0 sót, 77,8%; DL + TF-IDF 0 sót, 86,4 ± 7,9%. Benchmark `--vo-dai` là tập incident khác benchmark chính (bộ sinh khác), nên chỉ so được các phương pháp với nhau trên cùng tập này.

---

## 6. Trả lời câu hỏi nghiên cứu

**RQ1. Học trọng số trên các luật có tốt hơn cấu hình DLP mặc định không?**
Có, nhưng ít và không ổn định nếu chỉ dùng vector luật. Ở ràng buộc recall 100%, B1 (hồi quy logistic trên 25 luật) chỉ giảm 4,5% FP (nhãn v4) và 1,5% FP (nhãn v2) so với B0 trên cách chia gốc; trên 3 cách chia mới là 35–61% (nhãn v4; sót 1 TP ở chia1) và 2–28% (nhãn v2). Lý do là gần như luật nào cũng khớp ở cả TP lẫn FP (mục 2.3). Muốn lọc được FP phải đọc nội dung quanh chuỗi khớp: B2 và DL giảm 75–99% FP (Bảng 1). Vector luật vẫn có ích khi là một đầu vào phụ của DL: bỏ nó thì DL sót 3 TP trên 3 seed (Bảng 3).

**RQ2. Nhãn tự động (LLM) đáng tin đến đâu?**
Mới trả lời được **một phần**, vì chưa có tập công khai nào có nhãn người cho bài toán này. Đã so nhãn của một LLM mã nguồn mở chạy cục bộ (Qwen2.5-7B-Instruct, zero-shot, nhãn = P(LEAK) ≥ 0,5) với **nhãn quy tắc v4** trên 1.947 incident test:
- Đồng thuận thấp: **Cohen's κ = 0,156**. LLM gán LEAK cho 1.071 incident, trong đó 873 là FP theo quy tắc; gán BENIGN cho 13 TP.
- Xem bằng mắt 20 ca bất đồng (ngẫu nhiên): **quy tắc đúng 14/20**. LLM sai ở cả 10 ca nó gán LEAK cho tài liệu có placeholder, template Jinja, SQL seed và fixture mã nguồn. Ở 10 ca LLM gán BENIGN cho TP, quy tắc đúng 4; **6 ca nhãn quy tắc đáng ngờ**, đều là file test parser batfish có IP nội bộ kiểu `10.0.0.1`, không có bí mật, mà nhãn v4 vẫn giữ là TP.
- Kết luận tạm thời: LLM zero-shot **chưa** đủ tin cậy để thay nhãn quy tắc hay làm nhãn cho huấn luyện. Nhưng nó chỉ ra đúng nhóm nhãn yếu nhất của quy tắc v4, trùng với nhóm TP mà DL sót khi đổi cách chia dữ liệu (mục 4.1). So với nhãn người và thử few-shot/chưng cất vẫn là hướng phát triển (mục 8).

**RQ3. Ngưỡng và ràng buộc an toàn; thành phần nào của model cần thiết?**
- Ngưỡng recall 100% chọn trên val giữ được 100% TP trên test ở cả 5 seed của DL (nhãn v4) **trên cách chia gốc**, nhưng **không** trên 3 cách chia mới: DL sót 1–7 TP ở 8/9 run, TF-IDF sót ở 2/3 cách chia (Bảng 1b). Nghĩa là ngưỡng chọn trên val **không đảm bảo** recall 100% trên dữ liệu mới; nó chỉ đảm bảo khi TP khó nhất của test "dễ" hơn TP khó nhất của val. Khi triển khai cần thêm lề an toàn cho ngưỡng hoặc một lưới an toàn khác (chưa thử trong đề tài này). Nới recall mục tiêu xuống 99% hay 95% chỉ thêm 0,3–1,2 điểm giảm FP cho DL, nhưng sót 1–5 TP (Bảng 4).
- Ablation (Bảng 3): giai đoạn 1, vector luật, nhánh max-pool và focal loss đều góp phần giữ các TP khó; bỏ bất kỳ thành phần nào cũng làm sót 1–5 TP trên 3 seed. Đặc trưng host không đóng góp đo được trên benchmark này.
- Ngưỡng recall 100% rất nhạy: nó do một vài TP điểm thấp nhất trên val quyết định. Vì vậy cần nhiều seed (độ lệch chuẩn giảm FP ±0,6 đến ±12,4 điểm) và không nên dùng lượng tử hoá làm lệch điểm (mục 5.6).

**RQ4. Deep learning có hơn ML cổ điển (TF-IDF ký tự + hồi quy logistic) không?**
Nói thẳng: **trên benchmark này, DL không hơn TF-IDF một cách nhất quán.** Ở cách chia dữ liệu gốc với nhãn v4, DL hơn rõ (+21,9 điểm giảm FP, KTC 95%: 20,0–23,8). Nhưng kiểm tra trên 3 cách chia khác (mục 4.1) cho thấy lợi thế đó **không giữ được**: hai phương pháp ngang nhau (hiệu −3,4 đến +1,4 điểm), và DL còn sót TP ở 8/9 run. Chi tiết từng trường hợp:
- *Nhãn v4, cách chia gốc:* DL 97,5 ± 1,5% so với TF-IDF 75,6%, 0 TP sót ở cả 5 seed. Chỉ cần chấp nhận sót 1 TP thì TF-IDF đạt 97,9%, gần bằng DL (98,9%) (Bảng 4).
- *Nhãn v4, 3 cách chia mới (9 run):* DL 97,5 ± 2,7%, sót TP ở 8/9 run; TF-IDF 97,8 ± 0,2%, sót ở 2/3 cách chia (Bảng 1b). **Ngang nhau, không phương pháp nào giữ được 0 sót.**
- *Nhãn v2:* trên cách chia gốc, DL kém TF-IDF 20,9 điểm và DL + TF-IDF tốt nhất (96,7 ± 4,7%, 0 sót). Trên 3 cách chia mới, DL hơn TF-IDF 3,2–18,8 điểm, còn DL + TF-IDF không phải lúc nào cũng tốt nhất (chia3: 49,8% so với DL 57,9%). Không có kết luận ổn định.
- *Hãng chưa thấy (nhãn v4):* Juniper (5 seed): TF-IDF 0 sót, 97,6% ổn định; DL 78,9 ± 32,3%, một seed chỉ 22,1%. Huawei (3 seed, thiết lập dễ hơn): DL 97,5 ± 2,1%, TF-IDF 96,4%, cả hai không sót TP Huawei. **TF-IDF ổn định hơn.**
- *So với công cụ có sẵn và LLM:* cả DL lẫn TF-IDF đều vượt xa CredSweeper (0% giảm FP) và LLM zero-shot (9,8%, sót 1 TP) ở ràng buộc recall 100% (Bảng 1). Đọc nội dung quanh chuỗi khớp bằng một model **học trên dữ liệu đúng miền** là yếu tố quyết định; DL hay ML cổ điển thì khác biệt nhỏ hơn nhiều so với độ dao động theo cách chia.
- *Backbone:* backbone lớn hơn (mmBERT-base) không tốt hơn ettin-encoder-32m khi cửa sổ và nhãn đã đúng: cả hai 0 sót, nhưng mmBERT-base giảm FP thấp hơn ở cả 3 seed (95,9 ± 1,7% so với 98,2 ± 0,6%, mục 5.3).
- Ngoài con số, DL có một lợi thế mà TF-IDF không có: **giải thích được** bằng cửa sổ quyết định và trọng số attention (ví dụ trong `docs/demo_shadow.md`). Chuyên viên thấy ngay đoạn nào làm model giữ cảnh báo.
- Những thay đổi có tác dụng lớn nhất là **sửa dữ liệu** (cửa sổ v2, nhãn v4), không phải thay đổi model (mục 5.1, 5.5). Nhưng chính cách gán nhãn cũng quyết định "phương pháp nào thắng": đổi quy tắc nhãn hay đổi cách chia đều có thể đảo thứ tự DL và TF-IDF.

---

## 7. Hạn chế

- **Benchmark tổng hợp.** Incident được ghép từ nguồn công khai, chưa đo trên dữ liệu vận hành thật. Mức giảm FP trên benchmark **không phải** là mức giảm FP khi triển khai.
- **Nhãn sinh theo quy tắc.** Qua bốn phiên bản quy tắc nhãn, mỗi lần sửa đều đổi kết quả rõ rệt. Nhãn v4 dựa vào heuristic nhận diện "tên mẫu", nên có thể nhầm một thiết bị thật đặt tên không có số.
- **Nhãn v4 được thiết kế sau khi đã xem lỗi trên test.** Quy tắc v4 (và heuristic "tên mẫu") được chỉnh dựa trên các TP mà model sót, trong đó có TP thuộc tập test (`pub-001089`, `pub-005176`, `pub-008988`). **Đã kiểm tra trên 3 cách chia khác (mục 4.1): kết quả lạc quan thật.** Trên cách chia mới, DL sót TP ở 8/9 run và không còn hơn TF-IDF. Các TP bị sót gần như đều là file test batfish có IP nội bộ mà v4 vẫn giữ là TP; đây là điểm yếu cụ thể nhất của quy tắc v4 (cũng là nhóm mà LLM gán BENIGN ở RQ2). Quy tắc nhãn không được sửa thêm trong đợt kiểm tra này, để giữ ý nghĩa của phép kiểm tra.
- **Kết quả phụ thuộc mạnh vào cách chia dữ liệu.** Ở ràng buộc recall 100%, giảm FP của cùng một phương pháp thay đổi rất lớn giữa các cách chia (TF-IDF nhãn v2: 49–97%), vì ngưỡng do vài TP val điểm thấp nhất quyết định. Mọi bảng trong báo cáo dùng một cách chia (trừ Bảng 1b) nên cần đọc cùng Bảng 1b.
- **Model chỉ đọc cửa sổ quanh chuỗi khớp luật.** Nếu bí mật nằm ở chỗ không luật nào khớp (ví dụ bảng kê `password=…` trong `pub-006767`), model không thể thấy, dù incident vẫn được tạo nhờ một chuỗi khớp khác.
- **Nội dung TP còn hẹp.** Phần lớn cấu hình công khai là file test hoặc lab; Huawei thật rất ít (22 file); bộ luật chưa có cú pháp Fortinet/MikroTik.
- **Payload ngắn hơn thực tế.** Benchmark chính có payload trung vị 1.371 ký tự. Bản `--vo-dai` (trung vị 4.298, tối đa 404 KB) đã được chạy 3 seed và đo độ trễ (mục 5.6), nhưng bảng chính vẫn dùng payload ngắn.
- **Giai đoạn 1 chỉ có dữ liệu mã nguồn.** Đã thử thêm Samsung CredData (54.795 dòng nhãn người) nhưng không cải thiện (mục 5.5). Chưa dùng SecretBench (cần tài khoản BigQuery). Chưa có nguồn công khai nào có nhãn người cho **cấu hình thiết bị mạng**.
- **Số seed còn ít.** Bảng chính có 5 seed, Juniper 5 seed; ablation, mmBERT-base, Huawei, CredData và kiểm tra cách chia có 3 seed. Ngưỡng recall 100% do vài TP điểm thấp nhất trên val quyết định, nên giảm FP dao động mạnh giữa các seed (đến 22–97% trên hãng chưa thấy). Các khác biệt 1–5 TP giữa cấu hình chỉ là xu hướng.
- **Hãng chưa thấy.** Khi Juniper không có trong dữ liệu huấn luyện, DL không ổn định (22–98% qua 5 seed, mục 5.4). Đã thử thêm Huawei: DL ổn định hơn, nhưng TP Huawei gần như đều do bộ sinh tạo (chỉ 6/329 là cấu hình thật), nên đây là phép thử dễ hơn và chưa đủ để kết luận cho hãng mới nói chung.
- **Độ trễ** đã đo lại trên checkpoint chính thức N2 và trên payload dài đến 384 KB (mục 5.6), nhưng chỉ trên một loại CPU và khi máy đang chạy việc khác.

---

## 8. Hướng phát triển

1. **Sửa điểm yếu cụ thể nhất của quy tắc nhãn v4** (mục 4.1): file test batfish có IP nội bộ nhưng không có bí mật hiện bị tách TP/FP chỉ theo IP. Cần định nghĩa lại nhóm này (ví dụ dựa vào nhãn người trên một mẫu nhỏ), rồi kiểm tra lại trên **nhiều cách chia** ngay từ đầu, không chỉnh quy tắc sau khi xem test.
2. **Dữ liệu có nhãn người cho cấu hình thiết bị mạng.** CredData (đã thử) và SecretBench (cần BigQuery) là dữ liệu mã nguồn, không giúp cho TP khó của bài toán này.
3. **RQ2, nhãn tự động bằng LLM:** đã đo κ giữa LLM zero-shot và nhãn quy tắc (0,156). Bước tiếp theo: gán nhãn người cho một mẫu nhỏ (vài trăm incident) để đo κ với cả quy tắc lẫn LLM, thử few-shot, rồi thử chưng cất (LLM gán nhãn mềm, HybridMIL chạy hằng ngày).
4. **Dữ liệu vận hành thật có nhãn người** (ở nơi triển khai, không công khai): giai đoạn 3 tinh chỉnh và đo lại ngưỡng recall 100%.
5. **Mở rộng bộ luật** cho Fortinet và MikroTik (đã có 94 file cấu hình công khai nhưng bộ luật chưa bắt được), và đọc thêm nội dung ngoài cửa sổ quanh chuỗi khớp (mục 4.1, `pub-006767`).
6. **Lưới an toàn cho ngưỡng:** vì ngưỡng recall 100% chọn trên val không giữ được 0 sót trên cách chia khác, cần thử lề an toàn hoặc kết hợp "giữ nếu bất kỳ phương pháp nào giữ" (chưa thử).

---

## 9. Tài liệu tham khảo

1. S. K. Basak, L. Neil, B. Reaves, L. Williams, "SecretBench: A Dataset of Software Secrets," MSR 2023. arXiv:2303.06729.
2. M. N. Rahman, S. Ahmed, Z. Wahab, S M Sohan, R. Shahriyar, "Secret Breach Detection in Source Code with Large Language Models," ESEM 2025, pp. 207–217. doi:10.1109/ESEM64174.2025.00021.
3. Z. Wahab, S. Ahmed et al., "Secret Leak Detection in Software Issue Reports using LLMs: A Comprehensive Evaluation," arXiv:2410.23657. Dữ liệu: doi:10.5281/zenodo.17430335.
4. Saha et al., "Secrets in Source Code: Reducing False Positives using Machine Learning," COMSNETS 2020. doi:10.1109/COMSNETS48256.2020.9027350.
5. Samsung CredSweeper, tài liệu kiến trúc ML. https://credsweeper.readthedocs.io
6. SAP Credential Digger, password model. https://huggingface.co/SAP/password-model
7. M. Ilse, J. Tomczak, M. Welling, "Attention-based Deep Multiple Instance Learning," ICML 2018.
8. S. Gururangan et al., "Don't Stop Pretraining: Adapt Language Models to Domains and Tasks," ACL 2020.
9. T.-Y. Lin et al., "Focal Loss for Dense Object Detection," ICCV 2017.
10. B. Warner et al., "Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference" (ModernBERT), arXiv:2412.13663, 2024.
11. "mmBERT: A Modern Multilingual Encoder with Annealed Language Learning," arXiv:2509.06888, 2025.
12. Ettin encoders, JHU CLSP, 2025. https://huggingface.co/jhu-clsp/ettin-encoder-32m
13. Cisco AI, "SecureBERT 2.0: Advanced Language Model for Cybersecurity Intelligence," arXiv:2510.00240.
14. C. Northcutt, L. Jiang, I. Chuang, "Confident Learning: Estimating Uncertainty in Dataset Labels," JAIR 2021.
15. LaFiCMIL, arXiv:2308.01413.
16. B. A. Alahmadi, L. Axon, I. Martinovic, "99% False Positives: A Qualitative Study of SOC Analysts' Perspectives on Security Alarms," USENIX Security 2022.
17. Microsoft, "AI-Driven Guided Response for Security Operation Centers with Microsoft Copilot for Security" (GUIDE), arXiv:2407.09017.
18. M. Hart, P. Manadhata, R. Johnson, "Text Classification for Data Loss Prevention," PETS 2011.
19. Qwen Team, "Qwen2.5 Technical Report," arXiv:2412.15115, 2024.
20. Samsung CredData (Credential Dataset). https://github.com/Samsung/CredData

---

## Phụ lục A. Siêu tham số

| Thành phần | Giá trị |
|---|---|
| Benchmark | `build_public_bench.py --n 12000` (`--pos 0.15`, seed dữ liệu 2026), `--cua-so-v2`, nhãn `--nhan-v4` (bảng chính) hoặc `--nhan-v2`; tối đa 8 cửa sổ, ±256 ký tự quanh chuỗi khớp |
| Chia dữ liệu | theo nhóm nguồn (một file cấu hình / một session chỉ thuộc một split), khoảng 70/15/15; H1 đổi cách chia bằng `--muoi-chia chia1/2/3` |
| Backbone | ettin-encoder-32m (`jhu-clsp/ettin-encoder-32m`, `.safetensors`), 192 token mỗi cửa sổ |
| Giai đoạn 1 | `aux_gd1_daydu` (Issue Reports 100.000, Prowl 150.000, egemma); 2.000 bước, batch 16, 1 cửa sổ/mẫu, val giới hạn 2.000 mẫu |
| Giai đoạn 2 | 3 epoch, batch 8 incident × tích luỹ 2, đánh giá val mỗi 200 bước, giữ checkpoint PR-AUC val cao nhất |
| Tối ưu | AdamW, lr encoder 3·10⁻⁵, lr đầu phân loại 10⁻³, weight decay 0,01, warmup tuyến tính 6% rồi giảm tuyến tính về 0, cắt gradient 1,0 |
| Loss | focal BCE (γ = 1), `pos_weight` = √(FP/TP) trên train, loss phụ trên cửa sổ điểm cao nhất (trọng số 0,3), window dropout 0,1 |
| Pooling | gated attention ⊕ max-pool; thêm MLP(vector 25 luật + luật nhiễu) và embedding host đích |
| Seed giai đoạn 2 | 2026, 1, 2, 3, 4 (bảng chính); 2026, 1, 2 (ablation, mmBERT-base, H1, H3, H4, H11) |
| Ngưỡng | cao nhất vẫn giữ 100% TP trên val (`metrics.thr_for_recall`, lề 10⁻⁶); không chọn lại trên test |
| B2 TF-IDF | `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=200000, sublinear_tf=True)` + `LogisticRegression(class_weight="balanced", C=4, max_iter=3000)` trên nội dung các cửa sổ |
| DL + TF-IDF | trung bình xác suất của DL và B2; không học thêm tham số trên val |

## Phụ lục B. Lệnh tái lập

`python -X utf8 code\tai_lap_bang_chinh.py` in ra (không chạy) toàn bộ lệnh dựng benchmark, huấn luyện và đánh giá cho mọi bảng, kèm bảng seed → thư mục run. Môi trường đo: `docs/moi_truong.md`. Các bước chính (PowerShell, từ thư mục repo):

```powershell
$PY = ".venv\Scripts\python.exe"
& $PY -X utf8 scripts\tai_ve.py                                    # dữ liệu + model công khai
& $PY -I -X utf8 code\build_aux.py --prowl 150000 --issue 100000 --out data\processed\aux_gd1_daydu
& $PY -I -X utf8 code\build_public_bench.py --n 12000 --nhan-v4 --cua-so-v2 --out data\processed\pub_v4_cs2_n12000
& $PY -X utf8 code\train.py --train data\processed\aux_gd1_daydu\train.jsonl --val data\processed\aux_gd1_daydu\val.jsonl `
      --out runs\gd1_ettin-encoder-32m_daydu --epochs 1 --bs 16 --accum 1 --k 1 --limit-val 2000 --max-steps 2000
$B = "data\processed\pub_v4_cs2_n12000"
foreach ($s in 2026, 1, 2, 3, 4) {
  & $PY -X utf8 code\train.py --train $B\train.jsonl --val $B\val.jsonl --init runs\gd1_ettin-encoder-32m_daydu\best `
        --out runs\n2_v4_cs2_s$s --epochs 3 --bs 8 --accum 2 --eval-every 200 --seed $s
  & $PY -X utf8 code\evaluate.py --ckpt runs\n2_v4_cs2_s$s\best --train $B\train.jsonl --val $B\val.jsonl `
        --test $B\test.jsonl --out runs\n2_v4_cs2_s$s\danh_gia --ket-hop
}
& $PY -X utf8 code\bang_nhieu_seed.py --out runs\n2_bang --nhom "Nhãn v4=runs\n2_v4_cs2_s2026,runs\n2_v4_cs2_s1,runs\n2_v4_cs2_s2,runs\n2_v4_cs2_s3,runs\n2_v4_cs2_s4"
```

Kết quả có thể lệch nhẹ giữa các máy do phép toán GPU không tất định; vì vậy bảng chính dùng nhiều seed.

## Phụ lục C. Prompt của baseline LLM (B4, H10)

Model: Qwen2.5-7B-Instruct (Apache-2.0, bản `.safetensors`, revision `a09a3545`), nạp 4-bit NF4 (bitsandbytes), tính toán bf16, dùng chat template của model. Điểm = P(LEAK) = softmax trên logit của token đầu của `LEAK` và `BENIGN` ở vị trí sinh đầu tiên. Mã: `code/baseline_llm.py`.

*System:*

> You are a security analyst reviewing alerts from a Data Loss Prevention (DLP) system. The DLP system uses regular expressions for network-device configuration and credential formats, so it raises many false alarms.

*User* (`{…}` được thay bằng dữ liệu của incident; mỗi cửa sổ có dạng `--- Window i (rule Gxx) ---` rồi đến nội dung cửa sổ):

```text
An outgoing request was flagged by the DLP system. Below are the text windows around each regex match (the matched string is marked with ⟦ ⟧), plus the destination of the request.

Decide whether this request actually LEAKS sensitive data from a real infrastructure, or is BENIGN.

LEAK means the content contains real sensitive data, for example:
- a real network device configuration with real secrets (password hashes, SNMP communities, pre-shared keys, TACACS/RADIUS keys);
- a long real device configuration with real internal identifiers (private IP addresses, real hostnames or neighbors), even without secrets;
- an inventory of devices with internal IP addresses and credentials.

BENIGN means there is no real sensitive data, for example:
- documentation or tutorials with example commands and placeholder values (<password>, COMMUNITY, xxx, example values);
- templates (Jinja/Ansible variables), source code containing regexes or parsers, unit-test fixtures with sample values;
- SQL seed data or sample data, web noise, short configuration snippets without secrets or real identifiers.

Channel: {kenh}
Destination host: {host}
Matched rules: {luat}

{cua_so}

Answer with exactly one word: LEAK or BENIGN.
```
