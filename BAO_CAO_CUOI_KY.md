# Báo cáo cuối kỳ: Phân loại cảnh báo DLP thật/giả bằng deep learning (NEXUS 2026)

| | |
|---|---|
| **Sinh viên thực hiện** | *[điền họ tên, mã sinh viên, lớp]* |
| **Giảng viên hướng dẫn** | *[điền]* |
| **Thời gian** | 16/11/2026 – 17/12/2026 |
| **Mã nguồn** | https://github.com/andangiudayne/nexus |

> Mọi số liệu trong báo cáo đều đo trên **dữ liệu và luật regex công khai**. Nguồn của từng số: `runs/<tên>/danh_gia/ket_qua.json`, hoặc mục 10 của `TIEN_DO_VA_HUONG_PHAT_TRIEN.md`.

## Tóm tắt

Hệ thống chống rò rỉ dữ liệu (DLP) dựa trên regex tạo rất nhiều báo động giả (FP). Đề tài xây một model đặt sau DLP để tự đóng FP mà không bỏ sót cảnh báo thật (TP): ngưỡng được chọn trên val để giữ 100% TP val. Vì không có dữ liệu DLP công khai có nhãn, chúng tôi dựng benchmark **NexusLeak-Pub** (12.000 incident) từ 22 nguồn công khai và một bộ 25 regex công khai. Model **HybridMIL** đọc các cửa sổ quanh chuỗi khớp regex bằng một encoder nhỏ (ettin-encoder-32m), kết hợp vector luật, và chỉ ra cửa sổ quyết định. Kết quả cuối được chốt qua **hai vòng**; mỗi vòng có quy trình viết và công bố trước, rồi đo **một lần** trên 3 cách chia giữ kín. Vòng 1 dùng luật chọn chỉ xét số TP sót, nên chọn một phương pháp suy biến (ensemble 3 seed, ngưỡng hạ 10 lần): 0 TP sót nhưng chỉ lọc 32,9% FP, kém TF-IDF ký tự (94,5%). Vòng 2 thêm mức sàn cho giảm FP. Trên 3 tập giữ kín mới (nhãn v4; 862 TP, 4.567 FP), trung bình ensemble DL và TF-IDF lọc **92,9% FP và sót 1 TP**, hơn TF-IDF 2,0 điểm (KTC 95%: 1,6–2,5; TF-IDF cũng sót 1 TP). Với nhãn v5 (định nghĩa hẹp hơn), phương pháp được chọn lọc 87,4% và sót 4 TP, kém TF-IDF 10,1 điểm. Cả hai đều lọc FP thấp hơn mức đã dự đoán trước (khoảng 98%). **Đóng góp chính** là giải thích và kiểm chứng vì sao "0 TP sót" không thể bảo đảm: nếu điểm của TP val và TP test hoán đổi được, số TP test nằm dưới ngưỡng "TP val thấp nhất" có kỳ vọng m/(n+1) và xác suất 0 sót là n/(n+m) (n, m là số TP val, test), **không phụ thuộc model** khi dùng quy tắc ngưỡng này (kết quả đã biết của dự đoán conformal; đề tài áp dụng và kiểm chứng nó trên bài toán DLP). Với n ≈ m ≈ 300, mỗi tập chỉ có khoảng 50% khả năng 0 sót. Trên 10 tập (7 tập chọn và 3 tập giữ kín vòng 2), TF-IDF sót 7 (nhãn v4) / 15 (v5) TP so với kỳ vọng 10,2; các phương pháp DL sót 13–18. Phần vượt phù hợp với tương quan trong một cụm file kiểm thử batfish (80–95% lượt sót thuộc cụm này). Mọi số TP sót của vòng 2 nằm trong khoảng lý thuyết đã dự đoán trước. Mục tiêu đúng là recall ≥ 1 − ε với độ tin cậy cho trước: trong một phân tích mô tả làm sau khi đã xem dữ liệu (chưa kiểm chứng trên tập giữ kín riêng), ở recall 98% (độ tin cậy 0,9), ensemble DL + TF-IDF lọc 98,8% FP với recall đo được 99,1% (nhãn v4, 10 tập). Trên benchmark này, **deep learning không hơn TF-IDF một cách tin cậy**; phần có giá trị của DL là khi kết hợp với TF-IDF. Công cụ có sẵn CredSweeper lọc 0% và LLM zero-shot (Qwen2.5-7B) lọc 9,8% mà vẫn sót TP. Hạn chế chính: benchmark tổng hợp và nhãn sinh theo quy tắc. HybridMIL chạy khoảng 0,1 giây mỗi incident trên CPU.

---

## 1. Bài toán và đóng góp

Hệ thống chống rò rỉ dữ liệu (DLP) dựa trên regex quét mọi nội dung gửi ra ngoài: request tới dịch vụ trợ lý AI, form web, chat. Hễ gặp chuỗi *trông giống* dữ liệu nhạy cảm (cấu hình thiết bị mạng, mật khẩu đã băm, community SNMP, khoá chia sẻ trước…), hệ thống tạo một *incident*. Phần lớn incident là **báo động giả (FP)**: tài liệu hướng dẫn có lệnh mẫu, template có placeholder, mã nguồn chứa regex, dữ liệu mẫu. Báo động giả ở mức "99%" đã được ghi nhận trong khảo sát chuyên viên SOC [16].

**Mục tiêu.** Xây một model đặt *sau* hệ thống DLP (chế độ *shadow*), chấm điểm từng incident để tự đóng các FP chắc chắn. Ràng buộc cứng là **không bỏ sót TP nào**: ngưỡng được chọn trên tập val sao cho giữ 100% TP, rồi mới đo trên tập test. Mục 5.0 cho thấy với ngưỡng chọn như vậy, ràng buộc này chỉ đạt được theo xác suất (khoảng 50% mỗi tập test ở quy mô của benchmark), không bảo đảm được trên dữ liệu mới.

**Đóng góp:**
1. **Giới hạn của ràng buộc "0 TP sót" (đóng góp chính, mục 5.0 và 4b):** áp dụng một kết quả đã biết của dự đoán conformal [21, 22] vào bài toán DLP và kiểm chứng trên dữ liệu rằng, với quy tắc đặt ngưỡng tại TP val thấp nhất, xác suất 0 TP sót bị giới hạn bởi số TP val chứ không phụ thuộc model; đo đường biên an toàn – giảm FP trên 6 tập giữ kín của hai vòng; và đề xuất thay "0 sót" bằng recall có bảo đảm (recall ≥ 1 − ε với độ tin cậy cho trước; số liệu cho đề xuất này mới là phân tích mô tả). Công thức được kiểm bằng mô phỏng và hoán vị, so với số đo trên 10 tập, và dùng để dự đoán trước số TP sót của vòng 2.
2. **Benchmark NexusLeak-Pub**, dựng hoàn toàn từ nguồn công khai bằng script (không phát hành lại dữ liệu), cùng **bộ 25 regex công khai** viết lại từ netconan/RANCID và các định dạng hash đã công bố.
3. **HybridMIL:** model đa cửa sổ (multiple-instance learning). Model chỉ đọc các cửa sổ quanh chuỗi khớp regex, kết hợp vector luật và đích gửi, và cho biết cửa sổ nào quyết định (giải thích được).
4. **Phân tích lỗi dữ liệu:** tìm ra lỗi cắt cửa sổ làm mất bằng chứng (cửa sổ v2) và các nhãn sai theo quy tắc (nhãn v4, v5). Sửa dữ liệu có tác dụng lớn hơn mọi thay đổi model đã thử. Nhóm TP khó nhất (file kiểm thử parser có IP nội bộ, không có bí mật) được xác định rõ và lặp lại ở mọi lần kiểm tra.
5. **Quy trình chốt kết quả viết trước, hai vòng, và kết quả âm được báo đầy đủ** (mục 4, mục 7): tập chọn và tập giữ kín tách bạch, 12 phương pháp ứng viên, luật chọn và dự đoán công bố trước ([commit K0](https://github.com/andangiudayne/nexus/commit/19bc65aca4948ee998fc70e2580a5dbec8904fa5), [commit V0](https://github.com/andangiudayne/nexus/commit/024baaa1900b5611ca000b769b2619f2760cb645)), mỗi vòng chạy một lần. Vòng 1 cho thấy luật chọn một tiêu chí chọn phương pháp suy biến; vòng 2 sửa luật bằng mức sàn và cho thấy dự đoán giảm FP từ các tập chọn quá lạc quan.
6. **Đánh giá phụ:** nhiều seed, khoảng tin cậy bootstrap, ablation, đường recall – giảm FP, so sánh với công cụ có sẵn (CredSweeper) và LLM zero-shot, tổng quát hoá sang 2 hãng chưa thấy, payload dài đến 400 KB, độ trễ CPU, gói tái lập (phụ lục).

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

Nhãn được sinh theo quy tắc. Quy tắc đã được sửa ba lần, mỗi lần sau khi kiểm tra lỗi (v2–v4); v5 được viết trước khi chạy, trong đợt chốt kết quả:

| Phiên bản | Cờ | Đoạn cấu hình công khai là TP khi | Lý do sửa |
|---|---|---|---|
| v1 | (mặc định cũ) | có chuỗi khớp luật không phải placeholder | – |
| v2 | `--nhan-v2` | có giá trị bí mật (luật G08–G25) **hoặc** ≥ 10 dòng cấu hình | đoạn chỉ có dòng `hostname` bị gán TP |
| v3 | `--nhan-v3` | như v2, coi `COMMUNITY`/`public`… là placeholder, và chuỗi khớp phải nằm trong chính nội dung TP | file test parser có giá trị mẫu (C5) |
| **v4** | `--nhan-v4` | có giá trị bí mật, **hoặc** ≥ 10 dòng **và** có định danh hạ tầng thật (IP RFC 1918, hostname/neighbor không phải tên mẫu) | file test parser batfish ≥ 10 dòng, không có bí mật, mọi model đều sót (N1) |
| v5 | `--nhan-v5` | như v4, trừ đoạn lấy từ **file kiểm thử của batfish** (`batfish_configs/projects/…/src/test/resources/…`) mà không có giá trị bí mật: luôn là FP | định nghĩa bài toán hẹp hơn: file kiểm thử phần mềm không phải dữ liệu hạ tầng; viết trước khi chạy, chỉ dựa vào đường dẫn nguồn (K3) |

Nhãn v4 chỉ đổi nhãn, không đổi incident: 249 TP (12,1%) thành FP, trong đó 246 là file test parser batfish. Xem bằng mắt 20 mẫu ngẫu nhiên thì cả 20 đều đúng định nghĩa (mục 10.1, N1). Nhãn v5 đổi thêm 44–50 TP thành FP mỗi benchmark (20/20 mẫu xem bằng mắt đúng định nghĩa). **Nhãn v4 là định nghĩa chính của đề tài**; v5 được báo song song, không thay thế.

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
- **Ensemble, lưới an toàn và lề ngưỡng** (đợt chốt, `code/ket_hop_nang_cao.py`): `DL_ens` = trung bình xác suất DL của 3 seed; `HOAC` = giữ incident nếu một trong hai phương pháp giữ (mỗi bên ngưỡng recall 100% riêng); `@leα` = hạ ngưỡng xuống α lần điểm thấp nhất của TP val. Định nghĩa đầy đủ 12 phương pháp ở mục 4.

---

## 4. Kết quả chính: tập test giữ kín (hai vòng)

Kết quả chính được đo qua hai vòng, mỗi vòng có quy trình viết trước và đo một lần trên 3 cách chia chưa từng dùng: **vòng 1** (K0–K4, tập giữ kín chia4–6, mục 4a) và **vòng 2** (V0–V4, tập giữ kín chia7–9, mục 4b). Vòng 1 được giữ nguyên số, không bị thay thế. Các mục 4.1–4.3 là giai đoạn phát triển và tập dev của vòng 1.

### 4a. Vòng 1: tập giữ kín chia4–6 (K4)

**Vì sao cần một đợt chốt riêng.** Trong giai đoạn phát triển, quy tắc nhãn v4 được chỉnh sau khi xem các TP bị sót, có cả TP của tập test (mục 8), và kết quả trên cách chia gốc không giữ được trên 3 cách chia khác (mục 4.2). Vì vậy kết quả chính của đề tài được đo theo một quy trình **viết, commit và push trước mọi thí nghiệm của đợt chốt** (`docs/quy_trinh_chot.md`, [commit K0](https://github.com/andangiudayne/nexus/commit/19bc65aca4948ee998fc70e2580a5dbec8904fa5), 07/12/2026 10:44):
- **Tập dev:** cách chia gốc và 3 cách chia `chia1–3` (mục 4.1–4.2). Mọi lựa chọn (phương pháp, ngưỡng, nhãn) chỉ được làm trên dev.
- **Tập test giữ kín:** 3 cách chia mới `chia4–6` (`build_public_bench.py --muoi-chia`, cùng 12.000 incident, cùng nhãn v4). Chưa từng được huấn luyện, chấm điểm hay xem nhãn test cho đến K4; không có file cấu hình nào nằm ở cả train/val lẫn test.
- **12 phương pháp ứng viên** (mục 4.3): TF-IDF, DL một seed, DL + TF-IDF, ensemble 3 seed (`DL_ens`), `DL_ens` + TF-IDF, lưới an toàn "giữ nếu `DL_ens` **hoặc** TF-IDF giữ" (`HOAC`), và ngưỡng có lề `DL_ens@leα` = α × điểm `DL_ens` thấp nhất của TP val (α = 0,5 / 0,2 / 0,1), có và không có lưới an toàn.
- **Luật chọn (viết trước):** ít TP sót nhất trên tổng 4 tập dev; hoà thì lấy giảm FP trung bình cao nhất. Áp lên dev cho kết quả **`DL_ens@le0.1`** (0 TP sót trên 4 tập dev, giảm FP 68,8%), ghi vào quy trình bằng [một commit riêng](https://github.com/andangiudayne/nexus/commit/9deb3a24a5a62d5d160a35da861ef7b226508382) trước khi huấn luyện run nào trên tập giữ kín; nhãn v5 cũng chọn `DL_ens@le0.1` ([commit](https://github.com/andangiudayne/nexus/commit/bf1662f6b9c2104c5a832fbb02b21dcd72936a8a)).
- **K4 chạy một lần:** 3 cách chia × 3 seed (2026, 1, 2) × 2 quy tắc nhãn = 18 run, cấu hình chính thức (mục 4.1). 18/18 run xong không lỗi, không chạy lại run nào. Mọi phương pháp đều được báo, không chỉ phương pháp được chọn.

**Bảng K4a. Tập test giữ kín, nhãn v4 (kết quả chính).** Ô: TP sót / giảm FP %. Phương pháp một seed (DL, DL + TF-IDF): TP sót theo seed 2026/1/2, giảm FP trung bình ± ĐLC qua 3 seed. Dòng gộp: tổng TP sót (trung bình qua seed với phương pháp một seed), số đơn vị (run hoặc cách chia) có 0 sót, giảm FP trung bình ± ĐLC (qua 9 run, hoặc qua n = 3 cách chia). Nguồn: `runs/k4_bang_v4/BANG_K4.md`.

| Cách chia | Test TP / FP | TF-IDF (B2) | DL (1 seed) | DL + TF-IDF (1 seed) | DL_ens | DL_ens + TF-IDF | HOAC(DL_ens, TF-IDF) |
|---|---|---|---|---|---|---|---|
| chia4 | 271 / 1.762 | 2 / 98,2 | 0/1/1 / 90,7 ± 5,5 | 0/0/0 / 98,1 ± 0,2 | 1 / 94,6 | 0 / 98,2 | 0 / 94,6 |
| chia5 | 314 / 1.245 | 0 / 88,8 | 5/7/4 / 99,6 ± 0,3 | 4/4/3 / 98,9 ± 0,5 | 5 / 99,5 | 3 / 98,9 | 0 / 88,8 |
| chia6 | 330 / 1.732 | 0 / 96,6 | 0/0/1 / 94,9 ± 2,4 | 0/0/0 / 97,1 ± 0,4 | 1 / 96,8 | 0 / 97,2 | 0 / 95,9 |
| **gộp** | 915 / 4.739 | 2 (2/3) / 94,5 ± 5,1 | 6,33 (3/9) / 95,1 ± 4,9 | 3,67 (6/9) / **98,0 ± 0,9** | 7 (0/3) / 97,0 ± 2,5 | 3 (2/3) / **98,1 ± 0,9** | **0 (3/3)** / 93,1 ± 3,8 |

| Cách chia | DL_ens@le0.5 | DL_ens@le0.2 | **DL_ens@le0.1 (chọn trước)** | HOAC(@le0.5, TF-IDF) | HOAC(@le0.2, TF-IDF) | HOAC(@le0.1, TF-IDF) |
|---|---|---|---|---|---|---|
| chia4 | 0 / 64,4 | 0 / 4,1 | **0 / 0,0** | 0 / 64,4 | 0 / 4,1 | 0 / 0,0 |
| chia5 | 2 / 99,2 | 1 / 98,4 | **0 / 97,8** | 0 / 88,8 | 0 / 88,8 | 0 / 88,7 |
| chia6 | 0 / 89,2 | 0 / 23,8 | **0 / 0,9** | 0 / 88,6 | 0 / 23,8 | 0 / 0,9 |
| **gộp** | 2 (2/3) / 84,3 ± 17,9 | 1 (2/3) / 42,1 ± 49,7 | **0 (3/3) / 32,9 ± 56,2** | 0 (3/3) / 80,6 ± 14,0 | 0 (3/3) / 38,9 ± 44,3 | 0 (3/3) / 29,9 ± 50,9 |

**So sánh với TF-IDF (bootstrap 2.000 lần theo incident test, seed 12345, ngưỡng cố định theo val, so sánh cặp trên cùng mẫu):**
- `DL_ens@le0.1` − TF-IDF, hiệu giảm FP: chia4 −98,2 điểm (KTC 95%: −98,8 đến −97,6), chia5 +9,0 (+7,4 đến +10,7), chia6 −95,7 (−96,6 đến −94,7); **gộp −61,6 (−62,3 đến −61,0)**. Xác suất 0 TP sót qua các lần lấy mẫu: 1,000 ở cả 3 cách chia.
- DL một seed − TF-IDF (trung bình 3 seed): chia4 −7,6 (−8,5 đến −6,7), chia5 +10,8 (+9,2 đến +12,5), chia6 −1,7 (−2,3 đến −1,0).
- (DL + TF-IDF) − TF-IDF: chia4 −0,1 (−0,3 đến +0,1), chia5 +10,2 (+8,5 đến +11,8), chia6 +0,5 (+0,2 đến +0,8).

**Bảng K4b. Tập test giữ kín, nhãn v5 (định nghĩa hẹp hơn, báo song song).** Nhãn v5 = v4 + file kiểm thử của batfish không có giá trị bí mật là FP (mục 2.4). Cùng incident, 897 TP / 4.757 FP. Nguồn: `runs/k4_bang_v5/BANG_K4.md`.

| Phương pháp | chia4 | chia5 | chia6 | Gộp: TP sót (đơn vị 0 sót) / giảm FP |
|---|---|---|---|---|
| TF-IDF | 5 / 98,0 | 0 / 91,2 | 3 / 98,0 | 8 (1/3) / 95,8 ± 3,9 |
| DL (1 seed) | 0/0/1 / 97,8 | 2/3/1 / 99,5 | 1/2/1 / 97,6 | 3,67 (2/9) / 98,3 ± 1,2 |
| DL + TF-IDF (1 seed) | 0/3/3 / 97,9 | 0/4/0 / 98,2 | 1/2/1 / 98,3 | 4,67 (3/9) / 98,1 ± 0,9 |
| DL_ens | 1 / 97,2 | 2 / 99,5 | 1 / 98,8 | 4 (0/3) / **98,5 ± 1,2** |
| DL_ens + TF-IDF | 1 / 97,9 | 2 / 99,4 | 1 / 98,3 | 4 (0/3) / **98,5 ± 0,8** |
| HOAC(DL_ens, TF-IDF) | 1 / 96,9 | 0 / 91,2 | 1 / 97,9 | 2 (1/3) / 95,3 ± 3,6 |
| DL_ens@le0.5 | 0 / 93,1 | 0 / 99,0 | 1 / 98,0 | 1 (2/3) / 96,7 ± 3,2 |
| DL_ens@le0.2 | 0 / 76,5 | 0 / 97,2 | 1 / 95,6 | 1 (2/3) / 89,8 ± 11,5 |
| **DL_ens@le0.1 (chọn trước)** | **0 / 45,4** | **0 / 88,6** | **0 / 82,2** | **0 (3/3) / 72,1 ± 23,4** |
| HOAC(@le0.5, TF-IDF) | 0 / 93,0 | 0 / 91,2 | 1 / 97,5 | 1 (2/3) / 93,9 ± 3,3 |
| HOAC(@le0.2, TF-IDF) | 0 / 76,5 | 0 / 91,0 | 1 / 95,3 | 1 (2/3) / 87,6 ± 9,9 |
| HOAC(@le0.1, TF-IDF) | 0 / 45,4 | 0 / 84,6 | 0 / 82,2 | 0 (3/3) / 70,7 ± 22,0 |

Với nhãn v5, `DL_ens@le0.1` − TF-IDF: gộp −23,7 điểm (KTC 95%: −24,8 đến −22,6); chia4 −52,7, chia5 −2,6, chia6 −15,8.

![Kết quả chốt trên tập test giữ kín](docs/hinh/ket_qua_chinh.png)

**Kết luận K4 (trả lời câu hỏi đã viết trước).** Trên tập giữ kín nhãn v4, phương pháp được chọn `DL_ens@le0.1` **có 0 TP sót ở cả 3 cách chia, nhưng gần như không giảm FP** (0,0% / 97,8% / 0,9%, trung bình 32,9%) và **kém TF-IDF rõ rệt** (94,5%; hiệu −61,6 điểm). Với nhãn v5 cũng vậy (72,1% so với 95,8%). Giả thuyết "ensemble + lề ngưỡng cho vừa 0 sót vừa lọc FP tốt hơn TF-IDF" **không được xác nhận**.

**Đọc kết quả** (các nhận xét dưới đây có sau khi xem K4, không dùng để chọn lại phương pháp):
1. **Vì sao lề α = 0,1 sụp.** Điểm FP của ensemble rất thấp nhưng không bằng 0 (trung vị trên test 0,008 ở chia4, 0,005 ở chia6), trong khi TP val điểm thấp nhất chỉ 0,019–0,020. Ngưỡng 0,1 × 0,019 = 0,0019 rơi xuống dưới gần như mọi FP. Ở chia5, TP val thấp nhất là 0,119, nên ngưỡng 0,012 vẫn lọc 97,8% FP. Lề nhân trên thang xác suất phụ thuộc hoàn toàn vào **một** TP val. Dấu hiệu đã có trên dev (chia1: 17,7%), nhưng luật chọn viết trước chỉ ưu tiên số TP sót (mục 7).
2. **Không phương pháp nào vừa 0 sót vừa hơn TF-IDF ở cả 3 cách chia.** Có 0 sót ở cả 3: `HOAC(DL_ens, TF-IDF)` (93,1%), `HOAC(@le0.5, TF-IDF)` (80,6%) và các biến thể lề 0,1–0,2. Nếu áp luật chọn lên chính tập giữ kín thì sẽ ra `HOAC(DL_ens, TF-IDF)`; nhưng đó là chọn sau khi xem kết quả, và trên dev phương pháp này sót 2 TP. Chúng tôi không thay kết quả chính bằng nó.
3. **DL một seed không ổn định:** trung bình 95,1% (ngang TF-IDF 94,5%) nhưng sót TP ở 6/9 run, tổng 19 lượt; hơn TF-IDF ở chia5 (+10,8 điểm) nhưng kém ở chia4 (−7,6) và chia6 (−1,7).
4. **Kết hợp DL với TF-IDF ổn định nhất về giảm FP** (98,0 ± 0,9% một seed; 98,1 ± 0,9% ensemble), sót trung bình 3–3,67 TP trên 915 (0,3–0,4%), nhưng mọi TP sót đều dồn ở một cách chia (chia5). Đây là lựa chọn hợp lý nếu chấp nhận một rủi ro nhỏ, nhưng không phải là đảm bảo recall 100%.
5. **TF-IDF cũng không an toàn tuyệt đối:** sót 2 TP ở chia4 (nhãn v4), 8 TP trên 3 cách chia (nhãn v5).
6. **TP bị sót vẫn là cùng một nhóm:** cả 12 TP khác nhau bị DL, `DL_ens`, các lề 0,5–0,2 và TF-IDF sót trên tập giữ kín nhãn v4 đều là file kiểm thử parser của batfish, đúng nhóm đã thấy ở mục 4.2. Nhãn v5 làm DL sót ít hơn (`DL_ens` 4 so với 7) nhưng không về 0.

### 4b. Vòng 2: tập giữ kín chia7–9 (V0–V4)

**Lý do có vòng 2.** Vòng 1 làm đúng quy trình, nhưng luật chọn có lỗi thiết kế: nó chỉ xét tổng TP sót, không có mức sàn cho giảm FP, nên chọn `DL_ens@le0.1`, phương pháp giữ gần hết incident (32,9% trên tập giữ kín). Lỗi này nhận ra được ngay từ dev (chia1 chỉ 17,7%). Quan trọng hơn, ở mọi lần đo, không phương pháp nào giữ được 0 TP sót một cách ổn định; mục 5.0 giải thích vì sao. Vòng 2 sửa luật chọn, kiểm chứng lý thuyết đó và đo lại trên một tập giữ kín mới.

**Quy trình vòng 2** (`docs/quy_trinh_vong2.md`, [commit V0](https://github.com/andangiudayne/nexus/commit/024baaa1900b5611ca000b769b2619f2760cb645), push 09/12/2026 trước mọi thí nghiệm của vòng 2):
- **Tập chọn:** 7 cách chia (cũ, chia1–6). chia4–6 đã xem ở K4 nên không còn là tập giữ kín.
- **Tập giữ kín vòng 2:** 3 cách chia mới chia7–9 (`--muoi-chia chia7/8/9`, cùng 12.000 incident; 0 file cấu hình nằm ở cả train/val lẫn test). Code chấm điểm từ chối mọi benchmark tên `vong2_…` nếu không có cờ `--giu-kin-vong2`; chốt chặn này được thử trước khi dựng dữ liệu. Trước khi đánh giá, chỉ được đếm số TP val/test (cần cho dự đoán), không mở nội dung test.
- **Cùng 12 phương pháp ứng viên** như vòng 1. Không sửa nhãn, cấu hình model, TF-IDF hay hàm chọn ngưỡng.
- **Luật chọn mới** (áp riêng cho v4 và v5, trên 7 tập chọn): với mỗi phương pháp tính S = tổng TP sót, F = giảm FP trung bình, F_min = giảm FP nhỏ nhất qua 7 tập. (1) Loại phương pháp có F_min < 80%. (2) Trong số còn lại, giữ phương pháp có S nhỏ nhất. (3) Nếu còn nhiều hơn một, chọn F cao nhất. (4) Nếu bước 1 loại hết, chọn TF-IDF.
- **Minh bạch về người viết luật** (ghi nguyên văn trong quy trình): *"Luật này được viết sau khi người viết đã xem kết quả của 7 tập chọn. Khi tính thử bằng các bảng K2, K3 và K4, luật dự kiến chọn `DL_ens+TFIDF` cho nhãn v4 (S ≈ 12, F ≈ 98,2%, F_min ≈ 96,9%; TF-IDF và mọi phương pháp HOẶC bị loại vì giảm FP 75,6% ở cách chia cũ) và `DL_ens@le0.5` cho nhãn v5 (S ≈ 5). Bước chọn vì vậy chủ yếu là mô tả. Phần có giá trị kiểm chứng là đo trên `chia7–9` (V4) và dự đoán conformal (V3)."*
- **Phương pháp được chọn** ([commit V2](https://github.com/andangiudayne/nexus/commit/e0988b552615bf522b1413907cbbdde3600cfd9b), trước khi huấn luyện bất kỳ run nào trên chia7–9), khớp dự kiến: nhãn v4 **`DL_ens + TF-IDF`** (S 12, F 98,2%, F_min 96,9%); nhãn v5 **`DL_ens@le0.5`** (S 5, F 98,2%, F_min 93,1%).
- **Dự đoán đăng ký trước** ([commit V3](https://github.com/andangiudayne/nexus/commit/7cd593c7eaf0c0dce5a284a763a1420dcb3a3c0d)): số TP sót theo công thức của mục 5.0 (tổng 3 tập ≈ 3, khoảng 90%: 0–8; xác suất 0 sót ở cả 3 tập ≈ 0,13), các phương pháp DL dự đoán sót nhiều hơn công thức (×1,5–2,1 theo đo trên 7 tập chọn), và giảm FP của phương pháp được chọn: v4 98,2% (96,9–99,3%), v5 98,1% (93,1–99,7%).
- **V4 chạy một lần:** 3 cách chia × 3 seed × 2 quy tắc nhãn = 18 run, cấu hình chính thức; 18/18 xong không lỗi, không chạy lại run nào; mỗi tập chấm điểm một lần.

![Chọn phương pháp vòng 2 trên 7 tập chọn (nhãn v4)](docs/hinh/chon_vong2.png)

**Bảng V4. Tập giữ kín vòng 2 (chia7–9), cả 12 phương pháp.** Ô: TP sót / giảm FP %. Phương pháp một seed: TP sót theo seed 2026/1/2, giảm FP trung bình 3 seed. Test nhãn v4: 324 / 278 / 260 TP và 1.562 / 1.581 / 1.424 FP (gộp 862 TP, 4.567 FP); nhãn v5: 319 / 272 / 254 TP (gộp 845). Nguồn: `runs/v4_bang_v4/BANG.md`, `runs/v4_bang_v5/BANG.md`.

| # | Phương pháp | chia7 | chia8 | chia9 | **Gộp v4: TP sót / giảm FP** | chia7 | chia8 | chia9 | **Gộp v5: TP sót / giảm FP** |
|---|---|---|---|---|---|---|---|---|---|
| 1 | TF-IDF | 1 / 98,5 | 0 / 77,4 | 0 / 97,0 | 1 / 91,0 | 1 / 99,2 | 0 / 96,7 | 0 / 96,5 | 1 / 97,5 |
| 2 | DL (1 seed) | 0/0/0 / 87,0 | 0/0/0 / 94,8 | 1/0/0 / 52,9 | 0,33 / 78,2 | 4/4/2 / 99,7 | 0/6/1 / 99,1 | 0/0/0 / 50,8 | 5,67 / 83,2 |
| 3 | DL + TF-IDF (1 seed) | 2/1/1 / 98,4 | 0/0/0 / 83,9 | 0/0/0 / 96,6 | 1,33 / 93,0 | 3/3/3 / 99,9 | 0/1/0 / 97,5 | 0/0/0 / 96,1 | 3,33 / 97,8 |
| 4 | DL_ens | 0 / 89,8 | 0 / 95,9 | 0 / 85,5 | 0 / 90,4 | 3 / 99,7 | 1 / 99,6 | 0 / 82,6 | 4 / 94,0 |
| 5 | **DL_ens + TF-IDF (chọn trước, v4)** | **1 / 98,1** | **0 / 84,1** | **0 / 96,6** | **1 / 92,9** | 3 / 99,9 | 1 / 98,5 | 0 / 96,0 | 4 / 98,1 |
| 6 | HOAC(DL_ens, TF-IDF) | 0 / 89,7 | 0 / 76,6 | 0 / 85,1 | 0 / 83,8 | 1 / 99,2 | 0 / 96,7 | 0 / 82,0 | 1 / 92,6 |
| 7 | **DL_ens@le0.5 (chọn trước, v5)** | 0 / 60,2 | 0 / 82,2 | 0 / 51,8 | 0 / 64,7 | **3 / 99,6** | **1 / 99,4** | **0 / 63,1** | **4 / 87,4** |
| 8 | DL_ens@le0.2 | 0 / 20,5 | 0 / 30,9 | 0 / 3,2 | 0 / 18,2 | 2 / 99,6 | 1 / 99,1 | 0 / 11,3 | 3 / 70,0 |
| 9 | DL_ens@le0.1 | 0 / 5,1 | 0 / 6,1 | 0 / 0,0 | 0 / 3,8 | 2 / 99,2 | 1 / 98,6 | 0 / 0,3 | 3 / 66,0 |
| 10 | HOAC(@le0.5, TF-IDF) | 0 / 60,2 | 0 / 67,6 | 0 / 51,6 | 0 / 59,8 | 1 / 99,0 | 0 / 96,7 | 0 / 62,9 | 1 / 86,2 |
| 11 | HOAC(@le0.2, TF-IDF) | 0 / 20,5 | 0 / 25,1 | 0 / 3,2 | 0 / 16,3 | 1 / 99,0 | 0 / 96,7 | 0 / 11,3 | 1 / 69,0 |
| 12 | HOAC(@le0.1, TF-IDF) | 0 / 5,1 | 0 / 3,9 | 0 / 0,0 | 0 / 3,0 | 1 / 98,9 | 0 / 96,7 | 0 / 0,3 | 1 / 65,3 |

**So với TF-IDF** (bootstrap 2.000 lần theo incident test, ngưỡng cố định theo val):
- Nhãn v4, `DL_ens + TF-IDF` − TF-IDF: chia7 −0,3 điểm (KTC 95%: −0,8 đến +0,1), chia8 +6,7 (+5,6 đến +8,0), chia9 −0,4 (−0,8 đến −0,1); **gộp +2,0 (+1,6 đến +2,5)**.
- Nhãn v5, `DL_ens@le0.5` − TF-IDF: chia7 +0,4 (+0,0 đến +0,9), chia8 +2,7 (+1,9 đến +3,6), chia9 −33,4 (−35,7 đến −30,9); **gộp −10,1 (−10,9 đến −9,2)**.

**Bảng dự đoán (V3) so với đo được** (`runs/v4_so_sanh/SO_SANH.md`). ΣK = tổng TP sót trên 3 tập; ngưỡng "TP val thấp nhất".

| Nhãn | Phương pháp | ΣK đo | ΣK dự đoán: công thức / hoán vị nhóm / thực nghiệm V1 | Trong khoảng 90% (0–8) | Số tập 0 sót: đo / kỳ vọng |
|---|---|---|---|---|---|
| v4 | TF-IDF | 1 | 2,96 / 3,75 / 2,47 | có | 2 / 1,52 |
| v4 | DL (TB 3 seed) | 0,33 | 2,96 / 3,61 / 5,62 | có | 2,67 / 1,52 |
| v4 | DL + TF-IDF (TB 3 seed) | 1,33 | 2,96 / 3,55 / 6,03 | có | 2 / 1,52 |
| v4 | DL_ens | 0 | 2,96 / 3,53 / 6,17 | có | 3 / 1,52 |
| v4 | **DL_ens + TF-IDF** | **1** | 2,96 / 3,55 / 4,93 | có | 2 / 1,52 |
| v5 | TF-IDF | 1 | 2,99 / 3,83 / 5,79 | có | 2 / 1,51 |
| v5 | DL (TB 3 seed) | 5,67 | 2,99 / 3,95 / 5,10 | có | 1,33 / 1,51 |
| v5 | DL + TF-IDF (TB 3 seed) | 3,33 | 2,99 / 3,96 / 4,68 | có | 1,67 / 1,51 |
| v5 | DL_ens | 4 | 2,99 / 4,08 / 4,55 | có | 1 / 1,51 |
| v5 | DL_ens + TF-IDF | 4 | 2,99 / 3,83 / 4,96 | có | 1 / 1,51 |
| v5 | **DL_ens@le0.5** (lề: công thức không áp dụng) | **4** | dự đoán 1,4–2,1 và không quá `DL_ens` | – | 1 / – |

Giảm FP của phương pháp được chọn: v4 đo **92,9%** (98,1 / 84,1 / 96,6), dự đoán 98,2% (96,9–99,3%); v5 đo **87,4%** (99,6 / 99,4 / 63,1), dự đoán 98,1% (93,1–99,7%). Cả hai nằm **ngoài** khoảng dự đoán.

**Kết luận vòng 2 (trả lời hai câu hỏi đã viết trước).**
- *Phương pháp được chọn có giảm FP như dự đoán không, và sót bao nhiêu TP?* **Không.** Nhãn v4: `DL_ens + TF-IDF` lọc 92,9% FP (dự đoán 98,2%), sót 1/862 TP; vẫn hơn TF-IDF 2,0 điểm có ý nghĩa thống kê, nhưng hiệu đổi dấu theo cách chia. Nhãn v5: `DL_ens@le0.5` lọc 87,4% (dự đoán 98,1%), sót 4/845 TP, kém TF-IDF 10,1 điểm (TF-IDF sót 1).
- *Số TP sót có nằm trong khoảng lý thuyết không?* **Có**: mọi phương pháp dùng ngưỡng "TP val thấp nhất" có tổng TP sót trong khoảng 90% đã dự đoán (0–8) ở cả hai nhãn; số tập 0 sót (1–3) cũng gần kỳ vọng (≈ 1,5). Dự đoán "DL sót nhiều hơn công thức" đúng với v5 (4/4 phương pháp) nhưng sai với v4 (0/4). Phương pháp lề `DL_ens@le0.5` sót 4, nhiều hơn dự đoán 1,4–2,1.

**Đọc kết quả** (sau khi xem; không dùng để chọn lại):
1. **Vì sao giảm FP thấp hơn dự đoán.** Ở mỗi nhãn có một tập mà TP val điểm thấp nhất rất thấp, kéo ngưỡng xuống: nhãn v4, chia8, ngưỡng TF-IDF 0,019 (so với 0,16 và 0,12 ở chia7, chia9), nên TF-IDF và các phương pháp lấy trung bình với TF-IDF chỉ lọc 77–84%; nhãn v5, chia9, ngưỡng `DL_ens` 0,0040 (so với 0,12 và 0,31), nên `DL_ens@le0.5` chỉ lọc 63,1%. 7 tập chọn không có trường hợp nặng như vậy cho hai phương pháp này, nên khoảng dự đoán quá hẹp. Đây là cùng một cơ chế với mục 5.0: ngưỡng do **một** TP val quyết định.
2. **TP bị sót vẫn là cùng một nhóm.** 13 TP khác nhau bị sót trên 6 tập (mọi phương pháp, mọi seed); 12 là file kiểm thử parser của batfish, 1 là cấu hình NetConfigQA LabD (nhãn v5, chia7). Phương pháp được chọn ở v4 sót 1 file kiểm thử batfish.
3. **0 sót vẫn chỉ đạt được bằng cách bỏ lợi ích lọc FP.** Ở v4, 8 phương pháp có 0 sót trên cả 3 tập, nhưng chỉ `DL_ens` (90,4%) và `HOAC(DL_ens, TF-IDF)` (83,8%) lọc trên 80%. Ở v5 không phương pháp nào 0 sót.
4. **Hậu kiểm:** nếu áp luật vòng 1 lên chính chia7–9 thì sẽ chọn `DL_ens` (v4) và TF-IDF (v5). Đây là chọn sau khi xem, chỉ ghi để đối chiếu.

**Tổng hợp hai vòng (6 tập giữ kín chia4–9, chỉ để mô tả).** Gộp cả 18 run mỗi nhãn (v4: 1.777 TP, 9.306 FP). Đường biên an toàn – giảm FP (các phương pháp không bị phương pháp nào khác vừa sót ít hơn vừa lọc nhiều hơn), theo thứ tự lọc FP tăng dần:
- nhãn v4: `HOAC(DL_ens, TF-IDF)` 0 sót / 88,4% → TF-IDF 3 / 92,7% → `DL_ens + TF-IDF` 4 / 95,5%;
- nhãn v5: `HOAC(@le0.1, TF-IDF)` 1 / 68,0% → `HOAC(@le0.5, TF-IDF)` 2 / 90,1% → `HOAC(DL_ens, TF-IDF)` 3 / 94,0% → `DL_ens + TF-IDF` 8 / 98,3%.

Phương pháp chọn ở vòng 2 nằm trên đường biên ở v4 (`DL_ens + TF-IDF`), nhưng không ở v5 (`DL_ens@le0.5`: 5 sót / 92,1%, bị `HOAC(DL_ens, TF-IDF)` trội). Phương pháp chọn ở vòng 1 (`DL_ens@le0.1`) chỉ lọc 18,3% (v4) và 69,1% (v5) trên 6 tập. Không phương pháp nào vừa 0 sót vừa lọc ≥ 90% FP. Bảng đầy đủ: `runs/v5_hai_vong/BANG.md`.

![Hai vòng: đường biên an toàn – giảm FP trên 6 tập giữ kín](docs/hinh/hai_vong.png)

### 4.1 Cách chia gốc (giai đoạn phát triển, N2)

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
2. **Trên cách chia này, với nhãn v4, DL đơn lẻ là phương pháp tốt nhất:** 0 TP sót ở cả 5 seed, giảm 97,5 ± 1,5% FP, trong khi TF-IDF chỉ giảm 75,6%. Trên 1.736 FP của test, DL còn để lại 25–87 FP tuỳ seed (25 / 44 / 27 / 87 / 35), còn TF-IDF để lại 423. **Nhưng kết quả này không giữ được khi đổi cách chia dữ liệu** (mục 4.2): lợi thế của DL so với TF-IDF ở đây chủ yếu do ngưỡng của TF-IDF bị một TP val (`pub-010181`) kéo xuống.
3. **Với nhãn v2, kết quả ngược lại:** DL đơn lẻ dao động mạnh (51–83%), còn DL + TF-IDF tốt nhất (96,7%). Ngưỡng của DL bị các file test parser kéo xuống, vì nhãn v2 coi chúng là TP chỉ vì dài ≥ 10 dòng. Nhãn v4 loại đúng nhóm này.
4. **Kết hợp với TF-IDF có thể làm hại khi TF-IDF yếu.** Trên nhãn v4, seed 1, DL + TF-IDF sót TP `pub-011532` (file test có `neighbor 10.1.1.1`, dán sau tài liệu có lệnh mẫu). DL giữ được TP này (điểm 0,070, ngưỡng 0,008), nhưng TF-IDF chấm thấp (0,061) nên điểm trung bình rơi xuống dưới ngưỡng kết hợp.
5. **Kết quả một lần chạy có nhiễu lớn** (độ lệch chuẩn từ ±1,5 đến ±12,4 điểm). Đây là lý do các kết luận dùng nhiều seed (5 seed ở đây; 3 cách chia × 3 seed ở kết quả chính, mục 4).
6. **Công cụ có sẵn và LLM zero-shot không giải được bài toán ở recall 100%.** CredSweeper (B3, công cụ tìm bí mật trong mã nguồn của Samsung) không phát hiện gì ở 54,5% TP, vì bộ luật của nó không bao phủ cú pháp cấu hình thiết bị mạng; muốn giữ mọi TP thì phải giữ mọi incident (giảm FP 0%). LLM zero-shot (B4) bị đánh lừa bởi "hình dạng" bí mật trong SQL seed và template (89% và 71% bị chấm LEAK) và chấm gần 0 cho một TP val, nên ngưỡng recall 100% chỉ lọc được 9,8% FP mà vẫn sót 1 TP test. LLM cũng chậm hơn: đo lại trên GPU rảnh (200 incident test, batch 1), trung bình 351 ms và p95 742 ms mỗi incident **trên GPU**, so với 97 ms trung bình của HybridMIL **trên CPU** 4 luồng (mục 5.6). Chi tiết: mục 10.1, H9 và H10 của tài liệu chính.
7. **Các con số của cách chia này không giữ nguyên trên cách chia khác** (mục 4.2): cần đọc Bảng 1–2 cùng với Bảng 1b.

![Cách chia gốc, giai đoạn phát triển](docs/hinh/ket_qua_chia_goc.png)

*Lưu ý: đây là kết quả trên benchmark tổng hợp (mục 8), không phải mức giảm FP khi vận hành thật. Cách chia này là một tập dev; kết quả chính là mục 4 (tập giữ kín).*

### 4.2 Tập dev: ba cách chia mới (H1)

**Vì sao cần.** Quy tắc nhãn v4 được chỉnh sau khi xem các TP bị sót, trong đó có TP của tập test (mục 8). Vì vậy test ở Bảng 1 không còn hoàn toàn "chưa thấy". Để kiểm tra, dựng lại benchmark với **3 cách chia mới** (`build_public_bench.py --muoi-chia chia1/2/3`: thêm "muối" vào khoá trước khi băm, nên mỗi file cấu hình và mỗi session rơi vào split khác). Cùng 12.000 incident sinh ra, cùng quy tắc nhãn; test mới chỉ chung với test cũ 5–12 file cấu hình công khai (mức trùng ngẫu nhiên). Không bật cờ thì dữ liệu giống hệt từng byte bản cũ. Mỗi cách chia × 2 quy tắc nhãn chạy 3 seed (2026, 1, 2): 18 run.

**Bảng 1b. Tập dev: ba cách chia mới (chia1–3), cấu hình chính thức.** Mỗi ô: TP sót theo seed 2026/1/2 / giảm FP % (TB ± ĐLC qua 3 seed). TF-IDF không phụ thuộc seed. Dòng "cũ" là 3 run cùng seed của Bảng 1–2. Nguồn: `runs/h1_bang/BANG.md`.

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
5. **Hệ quả:** một con số giảm FP trên một cách chia không đủ để so hai phương pháp ở ràng buộc recall 100%. Đây là lý do của đợt chốt K0–K4: chọn phương pháp trên cả 4 tập dev (mục 4.3), rồi đo một lần trên tập giữ kín (mục 4).

### 4.3 Tập dev: chọn phương pháp an toàn (K2, K3)

Trên 4 tập dev (cách chia gốc và chia1–3; 3 seed 2026, 1, 2 mỗi tập) đã so 12 phương pháp ứng viên ở mục 4, rồi áp luật chọn viết trước. Nguồn: `runs/k2_bang_v4/BANG.md`, `runs/k3_bang_v5/BANG.md`.

**Bảng K2. Tập dev, nhãn v4: tổng TP sót trên 4 tập dev / giảm FP trung bình (%).** Phương pháp một seed: TP sót trung bình qua 3 seed.

| Phương pháp | Tổng TP sót | Giảm FP TB | Phương pháp | Tổng TP sót | Giảm FP TB |
|---|---|---|---|---|---|
| TF-IDF | 4 | 92,3 | DL_ens@le0.5 | 4 | 97,0 |
| DL (1 seed) | 7,33 | 97,7 | DL_ens@le0.2 | 3 | 85,5 |
| DL + TF-IDF (1 seed) | 11 | 97,1 | **DL_ens@le0.1 (được chọn)** | **0** | **68,8** |
| DL_ens | 8 | 98,6 | HOAC(@le0.5, TF-IDF) | 1 | 90,8 |
| DL_ens + TF-IDF | 9 | 98,2 | HOAC(@le0.2, TF-IDF) | 1 | 80,4 |
| HOAC(DL_ens, TF-IDF) | 2 | 92,0 | HOAC(@le0.1, TF-IDF) | 0 | 65,9 |

![Đổi giảm FP lấy an toàn: tập dev và tập giữ kín](docs/hinh/an_toan_nguong.png)

- **Ensemble giảm dao động theo seed nhưng không hết sót TP:** trên cách chia gốc, DL một seed (5 seed) giảm FP 97,5 ± 1,5%, ensemble 3 seed (10 tổ hợp 3/5 seed) 98,2 ± 0,3%; tổng 4 tập dev vẫn sót 8 TP.
- **Lưới an toàn HOAC** giảm TP sót xuống 2 với giảm FP 92,0%. **Lề α = 0,1** là phương pháp duy nhất (cùng biến thể HOAC của nó) có 0 sót trên cả 4 tập dev, nhưng giảm FP chỉ 68,8% và rất không đều (17,7% ở chia1 đến 97,4% ở chia2). Luật chọn chọn `DL_ens@le0.1`.
- **Nhãn v5 (K3):** chỉ đổi 44–50 TP → FP mỗi benchmark (file kiểm thử batfish không có bí mật; xem bằng mắt 20/20 đúng định nghĩa). Trên dev, mọi phương pháp giảm FP 96,9–99,6%, nhưng không phương pháp nào 0 sót trên cả 4 tập (ít nhất 2 TP, `DL_ens@le0.1`, 97,3%); luật chọn cũng chọn `DL_ens@le0.1`. Nhãn v5 được định nghĩa **trước** khi chạy, chỉ dựa vào đường dẫn nguồn, không dựa vào điểm model.
- Hình trên cho thấy điều K4 xác nhận: điểm được chọn nằm ở góc "0 sót, giảm FP thấp" trên dev, và trên tập giữ kín nó vẫn 0 sót nhưng giảm FP còn thấp hơn nhiều (68,8% → 32,9%).

---

## 5. Phân tích

Mục 5.0 dùng kết quả của cả hai vòng. Các phân tích ở mục 5.1–5.6 làm trong giai đoạn phát triển, trên cách chia gốc hoặc các tập dev, trước đợt chốt K4. Chúng giải thích vì sao model và dữ liệu có hình dạng như hiện tại; con số chúng đưa ra không thay cho kết quả trên tập giữ kín (mục 4).

### 5.0 Vì sao 0 TP sót không đảm bảo được

Mục này dùng kết quả của cả hai vòng (V1, V5 của `TIEN_DO_VA_HUONG_PHAT_TRIEN.md`, mục 10.1 phần V; mã `code/conformal.py`). Lập luận dựa trên dự đoán conformal [21, 22].

**Ý tưởng.** Ngưỡng "giữ 100% TP val" chính là điểm của TP val thấp nhất (`metrics.thr_for_recall`). Gọi n là số TP trong val, m là số TP trong test, K là số TP test có điểm thấp hơn ngưỡng (số TP bị sót). Giả sử val và test được chia ngẫu nhiên từ cùng một nguồn. Khi đó điểm của n + m TP là **hoán đổi được**: mọi thứ tự xếp hạng của n + m điểm đều có khả năng như nhau, **dù model nào chấm điểm**. Một TP test bị sót khi nó đứng thấp hơn mọi TP val. Chẳng hạn, TP có điểm thấp nhất trong cả n + m TP nằm ở test với xác suất m / (n + m); khi đó chắc chắn có ít nhất một TP bị sót. Đếm các thứ tự xếp hạng cho:
- **P(K = 0) = n / (n + m)**: xác suất không sót TP nào;
- **E[K] = m / (n + 1)**: số TP sót kỳ vọng;
- P(K ≥ k) = ∏_{i=0}^{k−1} (m − i) / (n + m − i).

Các công thức này **không chứa gì về model**. Model tốt hơn chỉ lọc được nhiều FP hơn ở cùng ngưỡng; nó không làm giảm xác suất sót TP, vì ngưỡng luôn bám theo TP val thấp nhất.

**Ví dụ bằng số.** Tập giữ kín chia7 (nhãn v4) có n = 269 TP val và m = 324 TP test. Khả năng 0 sót là 269 / 593 ≈ 0,45, số TP sót kỳ vọng là 324 / 270 ≈ 1,2. Với cả ba tập chia7–9 (n = 269 / 318 / 292, m = 324 / 278 / 260): tổng số TP sót kỳ vọng ≈ 2,96, khoảng 90% là 0–8, và xác suất 0 sót ở **cả ba** tập chỉ khoảng 0,45 × 0,53 × 0,53 ≈ 0,13. Đây là dự đoán đã ghi trước V4 (mục 4b). Muốn xác suất 0 sót đạt 0,95 với m = 300 TP test thì cần n ≥ 19 m = 5.700 TP val, gấp khoảng 20 lần số hiện có.

**Khi nào giả định hoán đổi bị vi phạm** (đều đã ghi trong quy trình vòng 2 trước khi đo):
- Checkpoint DL được chọn theo PR-AUC val và giảm FP ở recall 100% trên val, nên điểm DL trên val có thể lạc quan hơn trên test; dự đoán là DL sót nhiều hơn E[K]. TF-IDF không dùng val nên phải khớp công thức.
- TP trong cùng một nhóm nguồn có tương quan (nhiều file kiểm thử batfish rất giống nhau), nên số TP "hiệu dụng" nhỏ hơn n; kiểm bằng hoán vị theo nhóm nguồn thay vì theo từng TP.
- Cấu hình NetConfigQA LabD luôn nằm trong test.
- Phương pháp HOẶC và lề α có ngưỡng khác "TP val thấp nhất", nên công thức không áp dụng.

**Kiểm chứng.** (1) Công thức được kiểm bằng mô phỏng thứ hạng không dùng dữ liệu, ví dụ (n, m) = (250, 280): E[K] 1,116 theo công thức, 1,118 theo mô phỏng; P(K = 0) 0,472 / 0,471. (2) Hoán vị nhãn val/test theo từng TP trên điểm thật cho Σ E[K] 7,17–7,29 so với công thức 7,20 (7 tập chọn, v4). (3) Số TP sót tính lại khớp các bảng K2–K4 ở 70/70 ô. (4) So với số đo trên 10 tập (7 tập chọn + chia7–9; ngưỡng "TP val thấp nhất"):

| Nhãn | Phương pháp | 7 tập chọn: ΣK đo / E | chia7–9: ΣK đo / E | **10 tập: ΣK đo** | 10 tập: E công thức / E hoán vị nhóm | Số tập 0 sót (kỳ vọng ≈ 5) | TP batfish-test / lượt sót |
|---|---|---|---|---|---|---|---|
| v4 | TF-IDF | 6 / 7,20 | 1 / 2,96 | **7** | 10,16 / 13,14 | 6/10 | 6 / 7 |
| v4 | DL (TB 3 seed) | 13,67 / 7,20 | 0,33 / 2,96 | **14** | 10,16 / 12,58 | 15/30 run | 40 / 42 |
| v4 | DL + TF-IDF (TB 3 seed) | 14,67 / 7,20 | 1,33 / 2,96 | **16** | 10,16 / 12,69 | 15/30 run | 45 / 48 |
| v4 | DL_ens | 15 / 7,20 | 0 / 2,96 | **15** | 10,16 / 12,59 | 3/10 | 14 / 15 |
| v4 | DL_ens + TF-IDF | 12 / 7,20 | 1 / 2,96 | **13** | 10,16 / 12,64 | 5/10 | 12 / 13 |
| v5 | TF-IDF | 14 / 7,23 | 1 / 2,99 | **15** | 10,22 / 13,09 | 4/10 | 14 / 15 |
| v5 | DL (TB 3 seed) | 12,33 / 7,23 | 5,67 / 2,99 | **18** | 10,22 / 13,93 | 9/30 run | 45 / 54 |
| v5 | DL + TF-IDF (TB 3 seed) | 11,33 / 7,23 | 3,33 / 2,99 | **14,67** | 10,22 / 13,75 | 11/30 run | 36 / 44 |
| v5 | DL_ens | 11 / 7,23 | 4 / 2,99 | **15** | 10,22 / 13,99 | 2/10 | 12 / 15 |
| v5 | DL_ens + TF-IDF | 12 / 7,23 | 4 / 2,99 | **16** | 10,22 / 13,60 | 2/10 | 14 / 16 |

TP batfish-test là TP lấy từ thư mục kiểm thử của batfish (`…/src/test/resources/…`); nhóm này chỉ chiếm khoảng 10% TP test (224/1.988 ở v4, 180/1.944 ở v5 trên 7 tập chọn).

![Kiểm chứng conformal trên 10 tập](docs/hinh/conformal_10_tap.png)

**Đọc kết quả:**
1. **Số TP sót có đúng bậc của lý thuyết.** Mỗi tập chỉ có khoảng 50% khả năng 0 sót và trung bình sót khoảng 1 TP. Trên 10 tập, TF-IDF nhãn v4 sót 7 so với kỳ vọng 10,2; mọi số đo của vòng 2 đều nằm trong khoảng đã dự đoán trước.
2. **Các phương pháp DL sót nhiều hơn công thức 1,3–1,8 lần trên 10 tập**, nhưng không có ý nghĩa thống kê ở mức 0,05 khi tính tương quan theo nhóm nguồn (p một phía theo hoán vị nhóm ≥ 0,12). Trên 7 tập chọn, `DL_ens` nhãn v4 không có tập nào 0 sót (kỳ vọng 3,46; p = 0,008); nhưng ở vòng 2, các phương pháp DL nhãn v4 lại sót **ít** hơn công thức. Ở nhãn v5, chính TF-IDF cũng vượt (15 so với 10,2). Vì vậy giả thuyết "DL vượt vì chọn checkpoint trên val" **chưa được xác nhận**; phân phối điểm TP val và TP test cũng không lệch nhau toàn cục (AUC "TP val > TP test" 0,50–0,52 cho mọi phương pháp).
3. **Nguyên nhân lớn hơn là một cụm nguồn có tương quan:** 80–95% lượt sót là file kiểm thử batfish, dù nhóm này chỉ chiếm khoảng 10% TP test. Hoán vị theo nhóm nâng kỳ vọng từ 10,2 lên 12,6–14,0.

**Kết luận.** Với quy tắc đặt ngưỡng tại **TP val thấp nhất**, xác suất sót TP trên dữ liệu mới do **số TP val** (và cấu trúc tương quan của dữ liệu) quyết định, **không do model**: với n ≈ 200–350 TP val, quy tắc này không thể hứa 0 TP sót trên test, dù model nào chấm điểm. Giới hạn nằm ở quy tắc ngưỡng, không phải ở mọi cách dùng model: một model tách TP và FP bằng một khoảng cách lớn và ổn định có thể đặt ngưỡng thấp hơn TP val thấp nhất mà vẫn lọc được FP. Các phương pháp lề α đã thử điều đó, nhưng trên benchmark này khoảng cách không ổn định giữa các cách chia (mục 4a, 4b).

**Mục tiêu đúng: recall ≥ 1 − ε với độ tin cậy cho trước.** Thay vì "0 sót", đặt ngưỡng ở TP val thấp thứ k + 1 (cho phép k TP val nằm dưới ngưỡng), với k lớn nhất sao cho P(số TP test sót ≤ ⌊ε m⌋) ≥ 0,9, tính theo phân phối chính xác của K dưới giả định hoán đổi. Kết quả (mô tả, tính sau khi xem, chưa được chọn trước hay kiểm chứng trên tập giữ kín mới):
- **Recall 99%** (được sót tối đa 2–3 TP mỗi tập) **không bảo đảm được** ở 5/10 tập (v4) và 7/10 tập (v5): ngay cả ngưỡng recall 100% trên val cũng chỉ đạt xác suất 0,85–0,90 ở các tập đó.
- **Recall 98%** cho phép k = 1 (ngưỡng ở TP val thấp thứ hai) ở mọi tập trừ một trường hợp. Tổng 10 tập (2.850 TP test ở v4, 2.789 ở v5):

| Nhãn | Phương pháp | Recall 100% trên val (k = 0): sót / giảm FP TB | Recall 98% có bảo đảm: sót / giảm FP TB | Số tập đạt recall ≥ 98% |
|---|---|---|---|---|
| v4 | TF-IDF | 7 / 92,6% | 16 / 97,7% | 10/10 |
| v4 | DL_ens | 15 / 95,6% | 24 / 98,6% | 10/10 |
| v4 | DL_ens + TF-IDF | 13 / 96,6% | 25 / 98,8% | 9/10 |
| v5 | TF-IDF | 15 / 97,2% | 21 / 98,5% | 10/10 |
| v5 | DL_ens | 15 / 97,6% | 24 / 99,0% | 9/10 |
| v5 | DL_ens + TF-IDF | 16 / 98,7% | 22 / 99,4% | 9/10 |

Ở recall 98% có bảo đảm, `DL_ens + TF-IDF` đạt recall đo được 99,1% (v4) và 99,2% (v5), lọc thêm 2,2 (v4) và 0,7 (v5) điểm FP so với ngưỡng recall 100% (các phương pháp trong bảng: 0,7–5,1 điểm), và **nói rõ mức rủi ro** thay vì hứa 0 sót. Ngưỡng này cũng sửa đúng chỗ làm hỏng dự đoán ở vòng 2: một TP val điểm rất thấp không còn kéo ngưỡng xuống (nhãn v4, chia8: `DL_ens + TF-IDF` 84,1% → 97,8%, TF-IDF 77,4% → 96,7%; nhãn v5, chia9: `DL_ens` 82,6% → 92,8%). Số tập không đạt 98% là 0–1/10, phù hợp với mức thất bại 10% cho phép.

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
- Chỉ so trên cách chia gốc; chưa chạy mmBERT trên 3 cách chia mới (mục 4.2).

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
- Ở cả hai hãng, TP mà DL sót đều là file test batfish của **hãng đã thấy** (giống mục 4.2), không phải TP của hãng chưa thấy.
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

Cả bốn thay đổi trong bảng trên và CredData đều không hết sót TP hoặc không cải thiện giảm FP. Các TP bị sót luôn là TP có nhãn đáng ngờ, hoặc TP bị mất bằng chứng do cách cắt cửa sổ. Vấn đề thứ hai được sửa bằng cửa sổ v2 (5.1); vấn đề thứ nhất chỉ được sửa một phần bằng nhãn v4 (2.4), vì nhóm file test batfish có IP nội bộ vẫn là điểm yếu (mục 4.2). Thêm FP khó còn làm ngưỡng tệ hơn, vì vấn đề nằm ở các TP điểm thấp chứ không ở FP.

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
Có, nhưng ít và không ổn định nếu chỉ dùng vector luật. Ở ràng buộc recall 100%, B1 (hồi quy logistic trên 25 luật) chỉ giảm 4,5% FP (nhãn v4) và 1,5% FP (nhãn v2) so với B0 trên cách chia gốc; trên 3 cách chia mới là 35–61% (nhãn v4; sót 1 TP ở chia1) và 2–28% (nhãn v2). Lý do là gần như luật nào cũng khớp ở cả TP lẫn FP (mục 2.3). Muốn lọc được FP phải đọc nội dung quanh chuỗi khớp: B2 và DL giảm 75–99% FP (Bảng 1), và trên tập giữ kín TF-IDF giảm 94,5%, DL 95,1% (Bảng K4a). Vector luật vẫn có ích khi là một đầu vào phụ của DL: bỏ nó thì DL sót 3 TP trên 3 seed (Bảng 3).

**RQ2. Nhãn tự động (LLM) đáng tin đến đâu?**
Mới trả lời được **một phần**, vì chưa có tập công khai nào có nhãn người cho bài toán này. Đã so nhãn của một LLM mã nguồn mở chạy cục bộ (Qwen2.5-7B-Instruct, zero-shot, nhãn = P(LEAK) ≥ 0,5) với **nhãn quy tắc v4** trên 1.947 incident test:
- Đồng thuận thấp: **Cohen's κ = 0,156**. LLM gán LEAK cho 1.071 incident, trong đó 873 là FP theo quy tắc; gán BENIGN cho 13 TP.
- Xem bằng mắt 20 ca bất đồng (ngẫu nhiên): **quy tắc đúng 14/20**. LLM sai ở cả 10 ca nó gán LEAK cho tài liệu có placeholder, template Jinja, SQL seed và fixture mã nguồn. Ở 10 ca LLM gán BENIGN cho TP, quy tắc đúng 4; **6 ca nhãn quy tắc đáng ngờ**, đều là file test parser batfish có IP nội bộ kiểu `10.0.0.1`, không có bí mật, mà nhãn v4 vẫn giữ là TP.
- Kết luận tạm thời: LLM zero-shot **chưa** đủ tin cậy để thay nhãn quy tắc hay làm nhãn cho huấn luyện. Nhưng nó chỉ ra đúng nhóm nhãn yếu nhất của quy tắc v4, trùng với nhóm TP mà DL sót khi đổi cách chia dữ liệu (mục 4.2). So với nhãn người và thử few-shot/chưng cất vẫn là hướng phát triển (mục 9).

**RQ3. Ngưỡng và ràng buộc an toàn; thành phần nào của model cần thiết?**
- **Ngưỡng recall 100% chọn trên val không đảm bảo 0 TP sót trên dữ liệu mới, và về nguyên tắc không thể đảm bảo** (mục 5.0): với n TP val và m TP test, xác suất 0 sót là n/(n+m), khoảng 0,5 mỗi tập ở benchmark này, bất kể model. Số đo khớp với điều đó: trên 10 tập, mọi phương pháp dùng ngưỡng này đều sót TP (7–18 lượt), và mọi số TP sót của vòng 2 nằm trong khoảng lý thuyết đã dự đoán trước.
- **Ensemble 3 seed** giảm dao động theo seed (98,2 ± 0,3% so với 97,5 ± 1,5% trên cách chia gốc) nhưng không giảm TP sót: trên 10 tập, `DL_ens` sót 15 TP ở mỗi nhãn và chỉ có 0 sót ở 3/10 (v4) và 2/10 (v5) tập.
- **Lưới an toàn HOẶC(DL_ens, TF-IDF)** nằm trên đường biên an toàn – giảm FP của 6 tập giữ kín ở cả hai nhãn (v4: 0 sót, 88,4%; v5: 3 sót, 94,0%). Nhưng nó chưa từng được chọn trước ở vòng nào (vòng 1: sót 2 TP trên dev; vòng 2: ở v4 bị mức sàn loại vì 75,6% ở cách chia cũ, ở v5 sót 6 TP trên 7 tập chọn so với 5 của phương pháp được chọn), nên đây là quan sát sau, cần kiểm chứng riêng.
- **Lề ngưỡng nhân (α × điểm TP val thấp nhất) không dùng được:** vòng 1 chọn `DL_ens@le0.1`, 0 sót nhưng chỉ lọc 32,9% FP; vòng 2 chọn `DL_ens@le0.5` (nhãn v5), lọc 87,4% (63,1% ở chia9) và sót 4 TP. Lề phụ thuộc một TP val duy nhất. Nới recall mục tiêu theo hướng ngược lại (99%, 95%) trên cách chia gốc chỉ thêm 0,3–1,2 điểm giảm FP cho DL mà sót 1–5 TP (Bảng 4).
- **Mục tiêu nên là recall có bảo đảm** (phân tích mô tả làm sau khi đã xem dữ liệu, chưa kiểm chứng trên tập giữ kín riêng): ở recall 98% với độ tin cậy 0,9, `DL_ens + TF-IDF` lọc 98,8% FP (v4) và 99,4% (v5) trên 10 tập, recall đo được 99,1–99,2%, và giảm FP ổn định hơn nhiều so với ngưỡng recall 100% (mục 5.0).
- **Kết luận:** trên 6 tập giữ kín nhãn v4 (1.777 TP), đường biên là 0 sót ↔ 88,4% FP được lọc (`HOAC(DL_ens, TF-IDF)`), 3 sót ↔ 92,7% (TF-IDF), 4 sót ↔ 95,5% (`DL_ens + TF-IDF`). Muốn 0 sót thì phải bỏ một phần lợi ích lọc FP, và ngay cả khi đó cũng không có bảo đảm cho dữ liệu mới.
- **Thành phần model** (ablation, Bảng 3, cách chia gốc): giai đoạn 1, vector luật, nhánh max-pool và focal loss đều góp phần giữ các TP khó; bỏ bất kỳ thành phần nào cũng làm sót 1–5 TP trên 3 seed. Đặc trưng host không đóng góp đo được. Các khác biệt này là 1–5 TP với 3 seed, chỉ là xu hướng. Không nên dùng lượng tử hoá làm lệch điểm (mục 5.6), vì ngưỡng rất nhạy.

**RQ4. Deep learning có hơn ML cổ điển (TF-IDF ký tự + hồi quy logistic) không?**
Nói thẳng: **không, một cách tin cậy.** Trên 6 tập giữ kín của hai vòng, thứ tự DL và TF-IDF đổi theo cách chia, và phương pháp DL được chọn trước thắng TF-IDF ở một vòng, thua ở vòng kia. Chi tiết:
- *Vòng 1, tập giữ kín chia4–6, nhãn v4 (Bảng K4a):* DL một seed giảm FP 95,1 ± 4,9% so với TF-IDF 94,5 ± 5,1%, nhưng sót TP ở 6/9 run (TF-IDF: 1/3 cách chia); hiệu DL − TF-IDF đổi dấu theo cách chia (−7,6; +10,8; −1,7 điểm, mỗi khoảng tin cậy đều không chứa 0). Phương pháp DL được chọn trước (`DL_ens@le0.1`) kém TF-IDF 61,6 điểm. Trung bình xác suất DL và TF-IDF (98,0 ± 0,9%; bản ensemble 98,1 ± 0,9%) giảm FP nhiều nhất, sót 3–3,67 TP; nó hơn TF-IDF rõ ở chia5 (+10,2 điểm), ngang ở chia4 và chia6 (−0,1; +0,5).
- *Vòng 2, tập giữ kín chia7–9, nhãn v4 (Bảng V4):* phương pháp chọn trước `DL_ens + TF-IDF` lọc 92,9% so với TF-IDF 91,0%, cùng sót 1 TP; hiệu gộp +2,0 điểm (KTC 95%: 1,6–2,5), nhưng theo cách chia là −0,3; +6,7; −0,4. DL một seed chỉ lọc 78,2% (chia9: 52,9 ± 27,3%). Nhãn v5: TF-IDF (97,5%, sót 1) hơn phương pháp chọn trước `DL_ens@le0.5` (87,4%, sót 4) 10,1 điểm; chỉ các phương pháp có TF-IDF (`DL + TF-IDF` 97,8%, `DL_ens + TF-IDF` 98,1%) nhỉnh hơn TF-IDF, với 3,33–4 TP sót.
- *Gộp 6 tập giữ kín:* `DL_ens + TF-IDF` lọc 95,5% (v4, 4 sót) và 98,3% (v5, 8 sót), so với TF-IDF 92,7% (3 sót) và 96,6% (9 sót). **Phần có giá trị của DL là khi kết hợp với TF-IDF**, không phải thay TF-IDF; mức hơn 1,7–2,8 điểm này nhỏ hơn độ dao động theo cách chia, và đi kèm số TP sót tương đương.
- *Vòng 1, tập giữ kín, nhãn v5:* DL và ensemble giảm FP 98,3–98,5% so với TF-IDF 95,8%, nhưng vẫn sót TP (DL_ens 4, TF-IDF 8); DL một seed − TF-IDF: −0,2; +8,3; −0,4 điểm. Với định nghĩa hẹp hơn, DL nhỉnh hơn nhưng không giải quyết được TP sót.
- *Giai đoạn phát triển (tập dev):* trên cách chia gốc DL hơn TF-IDF 21,9 điểm (KTC 95%: 20,0–23,8), nhưng trên 3 cách chia khác thì ngang (−3,4 đến +1,4 điểm, Bảng 1b). Đây là ví dụ rõ về việc một cách chia có thể cho kết luận sai.
- *Nhãn v2 (cũ):* thứ tự DL và TF-IDF đảo theo cách chia (mục 4.1–4.2); không có kết luận ổn định.
- *Hãng chưa thấy (nhãn v4):* Juniper (5 seed): TF-IDF 0 sót, 97,6% ổn định; DL 78,9 ± 32,3%, một seed chỉ 22,1%. Huawei (3 seed, thiết lập dễ hơn): DL 97,5 ± 2,1%, TF-IDF 96,4%, cả hai không sót TP Huawei. **TF-IDF ổn định hơn.**
- *So với công cụ có sẵn và LLM:* cả DL lẫn TF-IDF đều vượt xa CredSweeper (0% giảm FP) và LLM zero-shot (9,8%, sót 1 TP) ở ràng buộc recall 100% (Bảng 1). Đọc nội dung quanh chuỗi khớp bằng một model **học trên dữ liệu đúng miền** là yếu tố quyết định; DL hay ML cổ điển thì khác biệt nhỏ hơn nhiều so với độ dao động theo cách chia.
- *Backbone:* backbone lớn hơn (mmBERT-base) không tốt hơn ettin-encoder-32m trên cách chia gốc: cả hai 0 sót, nhưng mmBERT-base giảm FP thấp hơn ở cả 3 seed (95,9 ± 1,7% so với 98,2 ± 0,6%, mục 5.3). Chưa đo trên tập giữ kín.
- Ngoài con số, DL có một lợi thế mà TF-IDF không có: **giải thích được** bằng cửa sổ quyết định và trọng số attention (ví dụ trong `docs/demo_shadow.md`).
- Những thay đổi có tác dụng lớn nhất là **sửa dữ liệu** (cửa sổ v2, nhãn), không phải thay đổi model (mục 5.1, 5.5).

---

## 7. Bài học phương pháp

Đề tài có hai lỗi phương pháp trong giai đoạn phát triển, và đợt chốt kết quả được thiết kế để sửa chúng; vòng 1 của đợt chốt lại lộ ra một lỗi thứ ba (luật chọn), và vòng 2 sửa nó. Chúng tôi coi đây là một đóng góp phương pháp luận, có ích cho bất kỳ bài toán nào có ràng buộc "không được sót".

1. **Chỉnh nhãn sau khi xem test làm kết quả lạc quan.** Quy tắc nhãn v4 được viết sau khi xem các TP bị sót, có cả TP thuộc test (mục 8). Trên cách chia đó DL hơn TF-IDF 21,9 điểm; trên 3 cách chia khác, khoảng cách biến mất (mục 4.2). Cách xử lý: tách **tập dev** (mọi lựa chọn) và **tập giữ kín** (chỉ đo một lần), và mọi quy tắc nhãn mới (v5) phải viết trước khi chạy, chỉ dựa vào siêu dữ liệu nguồn, không dựa vào điểm model hay danh sách TP bị sót.
2. **Ngưỡng recall 100% mong manh.** Ngưỡng do một vài TP val điểm thấp nhất quyết định, nên cùng một phương pháp có thể lọc 49% hay 97% FP tuỳ cách chia, và "0 sót trên test" ở một cách chia không nói lên nhiều. Cách xử lý: đánh giá trên nhiều cách chia × nhiều seed, báo số đơn vị có 0 sót (không chỉ trung bình), và bootstrap theo incident test với ngưỡng cố định.
3. **Quy trình viết trước giúp báo kết quả âm một cách trung thực.** File `docs/quy_trinh_chot.md` (12 phương pháp, luật chọn, số liệu sẽ báo, cam kết chạy một lần) được commit và push trước mọi thí nghiệm của đợt chốt ([commit K0](https://github.com/andangiudayne/nexus/commit/19bc65aca4948ee998fc70e2580a5dbec8904fa5)); phương pháp được chọn được ghi bằng commit riêng trước khi chạm vào tập giữ kín. Khi kết quả xấu (32,9% so với 94,5%), không có chỗ để "chọn lại" mà không bị thấy.
4. **Luật chọn tối ưu một tiêu chí dễ chọn ra phương pháp suy biến, nên cần mức sàn.** Luật vòng 1 chỉ xét số TP sót, nên chọn `DL_ens@le0.1`: lề duy nhất cho 0 sót trên 4 tập dev, nhưng gần như giữ mọi incident (17,7% ở chia1 trên dev; 32,9% trên tập giữ kín). Một phương pháp "không lọc gì" luôn thắng theo tiêu chí an toàn. Vòng 2 thêm mức sàn F_min ≥ 80% và chọn được phương pháp lọc 92,9% (v4). Tuy vậy, mức sàn tính trên 7 tập chọn vẫn không dự báo được F_min trên tập giữ kín (84,1% ở v4, 63,1% ở v5), vì giảm FP ở recall 100% phụ thuộc một TP val. Lề nên định nghĩa theo phân bố điểm (phân vị, thang logit) thay vì nhân trên xác suất.
5. **Trước khi đặt ràng buộc "0 sót", tính xem dữ liệu cho phép đến đâu.** Công thức P(0 sót) = n/(n+m) (mục 5.0) chỉ cần số TP val và test, có thể tính trước mọi thí nghiệm, và đã cho biết ngay từ đầu rằng "0 sót ở mọi tập giữ kín" chỉ có xác suất khoảng 0,13 với 3 tập. Mục tiêu nên viết dưới dạng recall có bảo đảm, và nên báo số đơn vị có 0 sót so với kỳ vọng lý thuyết thay vì coi mỗi lần sót là thất bại của model.
6. **Dự đoán đăng ký trước cho biết phần nào hiểu đúng, phần nào chưa.** Ở vòng 2, dự đoán về số TP sót đúng (mọi phương pháp trong khoảng 0–8), nhưng dự đoán về giảm FP sai ở cả hai nhãn, và giả thuyết "DL sót nhiều hơn vì chọn checkpoint trên val" chỉ đúng với một nhãn. Không có dự đoán viết trước, các kết quả này rất dễ được kể lại thành "đúng như mong đợi".

---

## 8. Hạn chế

- **Benchmark tổng hợp.** Incident được ghép từ nguồn công khai, chưa đo trên dữ liệu vận hành thật. Mức giảm FP trên benchmark **không phải** là mức giảm FP khi triển khai.
- **Nhãn sinh theo quy tắc.** Qua năm phiên bản quy tắc nhãn, mỗi lần sửa đều đổi kết quả rõ rệt. Nhãn v4 dựa vào heuristic nhận diện "tên mẫu", nên có thể nhầm một thiết bị thật đặt tên không có số.
- **Nhãn v4 được thiết kế sau khi đã xem lỗi trên test.** Quy tắc v4 (và heuristic "tên mẫu") được chỉnh dựa trên các TP mà model sót, trong đó có TP thuộc tập test cách chia gốc (`pub-001089`, `pub-005176`, `pub-008988`). Vì vậy kết quả chính được đo lại trên tập giữ kín chưa từng dùng (mục 4); quy tắc nhãn không sửa thêm sau đó. Nhóm TP ranh giới (file kiểm thử batfish có IP nội bộ, không có bí mật) vẫn là nguồn của gần như mọi TP bị sót, ở cả dev lẫn tập giữ kín.
- **Không có phương pháp nào vừa 0 sót vừa lọc FP tốt trên dữ liệu chưa thấy, và về nguyên tắc không thể bảo đảm 0 sót** (mục 5.0). Trên 6 tập giữ kín, phương pháp 0 sót tốt nhất (nhãn v4) lọc 88,4% FP và chưa được chọn trước; phương pháp lọc FP tốt (`DL_ens + TF-IDF`) sót 4/1.777 TP (v4) và 8/1.742 (v5).
- **Số TP val nhỏ** (khoảng 210–340 mỗi cách chia) giới hạn mọi bảo đảm: recall 99% với độ tin cậy 0,9 không bảo đảm được ở 12/20 trường hợp (10 tập × 2 nhãn). Ngưỡng recall có bảo đảm (mục 5.0) mới chỉ được tính sau khi xem kết quả, chưa được chọn trước và đo trên tập giữ kín mới.
- **Giả định hoán đổi chỉ đúng gần đúng:** checkpoint DL chọn trên val, TP trong cụm file kiểm thử batfish tương quan mạnh, LabD luôn nằm trong test, và các cách chia dùng chung nguồn nên không độc lập. Các p-value trong mục 5.0 vì vậy chỉ là xấp xỉ.
- **Luật chọn vòng 2 được viết sau khi xem 7 tập chọn** (đã ghi rõ trong quy trình), nên bước chọn chủ yếu là mô tả; phần có giá trị kiểm chứng là kết quả trên chia7–9 và dự đoán conformal.
- **Tập giữ kín vẫn từ cùng bộ sinh và cùng nguồn.** Sáu tập giữ kín (chia4–9) chỉ khác cách chia (khác file cấu hình và session ở test), không khác nguồn hay phân bố sinh. Đây là kiểm tra trên dữ liệu chưa thấy *trong cùng benchmark*, không phải kiểm tra trên dữ liệu thật.
- **Số cách chia và seed vẫn ít.** Mỗi vòng có 3 cách chia giữ kín × 3 seed; ensemble chỉ có n = 3 đơn vị mỗi vòng. Ngưỡng recall 100% do vài TP điểm thấp nhất quyết định, nên giảm FP dao động mạnh (0–98% với cùng phương pháp). Các khác biệt 1–5 TP giữa cấu hình chỉ là xu hướng.
- **Model chỉ đọc cửa sổ quanh chuỗi khớp luật.** Nếu bí mật nằm ở chỗ không luật nào khớp (ví dụ bảng kê `password=…` trong `pub-006767`), model không thể thấy, dù incident vẫn được tạo nhờ một chuỗi khớp khác.
- **Nội dung TP còn hẹp.** Phần lớn cấu hình công khai là file test hoặc lab; Huawei thật rất ít (22 file); bộ luật chưa có cú pháp Fortinet/MikroTik.
- **Payload ngắn hơn thực tế.** Benchmark chính có payload trung vị 1.371 ký tự. Bản `--vo-dai` (trung vị 4.298, tối đa 404 KB) đã được chạy 3 seed và đo độ trễ (mục 5.6), nhưng bảng chính vẫn dùng payload ngắn.
- **Giai đoạn 1 chỉ có dữ liệu mã nguồn.** Đã thử thêm Samsung CredData (54.795 dòng nhãn người) nhưng không cải thiện (mục 5.5). Chưa dùng SecretBench (cần tài khoản BigQuery). Chưa có nguồn công khai nào có nhãn người cho **cấu hình thiết bị mạng**.
- **Hãng chưa thấy.** Khi Juniper không có trong dữ liệu huấn luyện, DL không ổn định (22–98% qua 5 seed, mục 5.4). Huawei ổn định hơn nhưng TP Huawei gần như đều do bộ sinh tạo (chỉ 6/329 là cấu hình thật).
- **Phân tích phụ chỉ làm trên dev.** Ablation, backbone, hãng chưa thấy và payload dài chỉ đo trên cách chia gốc hoặc tập dev, chưa đo lại trên tập giữ kín.
- **Độ trễ** đã đo trên checkpoint chính thức và trên payload dài đến 384 KB (mục 5.6), nhưng chỉ trên một loại CPU và khi máy đang chạy việc khác.

---

## 9. Hướng phát triển

1. **Tăng số TP val dùng để đặt ngưỡng**, vì đó là đại lượng quyết định xác suất sót (mục 5.0): gộp nhiều cách chia làm tập hiệu chỉnh (calibration, kiểu cross-conformal), hoặc dành riêng một tập hiệu chỉnh lớn. Tách val làm hai, một nửa để chọn checkpoint và một nửa để đặt ngưỡng, để điểm DL hoán đổi được.
2. **Chọn ngưỡng theo recall có bảo đảm** (recall ≥ 1 − ε với độ tin cậy 1 − δ) thay cho recall 100% trên val, viết trước và đo trên một tập giữ kín **mới** (chia10 trở đi, không dùng lại chia4–9). **Lưới an toàn HOẶC** (`HOAC(DL_ens, TF-IDF)`, nằm trên đường biên ở cả hai nhãn nhưng chưa được chọn trước) cần kiểm chứng riêng theo cùng cách.
3. **Định nghĩa lại nhóm TP ranh giới bằng nhãn người.** Gần như mọi TP bị sót ở 6 tập giữ kín là file kiểm thử batfish có IP nội bộ. Nhãn v5 (coi chúng là FP) là một lựa chọn; cần nhãn người trên một mẫu nhỏ để quyết định định nghĩa nào đúng với nghiệp vụ. Lề ngưỡng nên tính theo phân vị của điểm FP val hoặc trên thang logit thay vì nhân trên xác suất.
4. **Hai tầng thay cho một ngưỡng:** tự đóng các incident điểm rất thấp ở cả DL và TF-IDF, đưa vùng giữa cho người xem, để đổi "0 sót" lấy khối lượng công việc thay vì lấy giảm FP.
5. **Dữ liệu có nhãn người cho cấu hình thiết bị mạng.** CredData (đã thử) và SecretBench (cần BigQuery) là dữ liệu mã nguồn, không giúp cho TP khó của bài toán này.
6. **RQ2, nhãn tự động bằng LLM:** đã đo κ giữa LLM zero-shot và nhãn quy tắc (0,156). Bước tiếp theo: gán nhãn người cho một mẫu nhỏ (vài trăm incident) để đo κ với cả quy tắc lẫn LLM, thử few-shot, rồi thử chưng cất.
7. **Dữ liệu vận hành thật có nhãn người** (ở nơi triển khai, không công khai): tinh chỉnh và đo lại ngưỡng; tập giữ kín ở đó nên tách theo thời gian.
8. **Mở rộng bộ luật** cho Fortinet và MikroTik (đã có 94 file cấu hình công khai nhưng bộ luật chưa bắt được), và đọc thêm nội dung ngoài cửa sổ quanh chuỗi khớp (mục 4.2, `pub-006767`).

---

## 10. Tài liệu tham khảo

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
21. A. N. Angelopoulos, S. Bates, "A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification," arXiv:2107.07511.
22. V. Vovk, A. Gammerman, G. Shafer, *Algorithmic Learning in a Random World*, Springer, 2005.

---

## Phụ lục A. Siêu tham số

| Thành phần | Giá trị |
|---|---|
| Benchmark | `build_public_bench.py --n 12000` (`--pos 0.15`, seed dữ liệu 2026), `--cua-so-v2`, nhãn `--nhan-v4` (bảng chính) hoặc `--nhan-v2`; tối đa 8 cửa sổ, ±256 ký tự quanh chuỗi khớp |
| Chia dữ liệu | theo nhóm nguồn (một file cấu hình / một session chỉ thuộc một split), khoảng 70/15/15; tập dev H1 đổi cách chia bằng `--muoi-chia chia1/2/3`; tập test giữ kín K4 dùng `--muoi-chia chia4/5/6` |
| Backbone | ettin-encoder-32m (`jhu-clsp/ettin-encoder-32m`, `.safetensors`), 192 token mỗi cửa sổ |
| Giai đoạn 1 | `aux_gd1_daydu` (Issue Reports 100.000, Prowl 150.000, egemma); 2.000 bước, batch 16, 1 cửa sổ/mẫu, val giới hạn 2.000 mẫu |
| Giai đoạn 2 | 3 epoch, batch 8 incident × tích luỹ 2, đánh giá val mỗi 200 bước, giữ checkpoint PR-AUC val cao nhất |
| Tối ưu | AdamW, lr encoder 3·10⁻⁵, lr đầu phân loại 10⁻³, weight decay 0,01, warmup tuyến tính 6% rồi giảm tuyến tính về 0, cắt gradient 1,0 |
| Loss | focal BCE (γ = 1), `pos_weight` = √(FP/TP) trên train, loss phụ trên cửa sổ điểm cao nhất (trọng số 0,3), window dropout 0,1 |
| Pooling | gated attention ⊕ max-pool; thêm MLP(vector 25 luật + luật nhiễu) và embedding host đích |
| Seed giai đoạn 2 | 2026, 1, 2, 3, 4 (bảng chính); 2026, 1, 2 (ablation, mmBERT-base, H1, H3, H4, H11, K2–K4) |
| Ngưỡng | cao nhất vẫn giữ 100% TP trên val (`metrics.thr_for_recall`, lề 10⁻⁶); không chọn lại trên test |
| B2 TF-IDF | `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=200000, sublinear_tf=True)` + `LogisticRegression(class_weight="balanced", C=4, max_iter=3000)` trên nội dung các cửa sổ |
| DL + TF-IDF | trung bình xác suất của DL và B2; không học thêm tham số trên val |
| Phương pháp chốt vòng 1 (K4) | `DL_ens@le0.1`: trung bình xác suất DL của seed 2026, 1, 2; ngưỡng = 0,1 × điểm `DL_ens` thấp nhất của TP val |
| Phương pháp chốt vòng 2 (V2) | nhãn v4 `DL_ens+TFIDF`: trung bình của `DL_ens` và TF-IDF, ngưỡng = điểm TP val thấp nhất; nhãn v5 `DL_ens@le0.5`: ngưỡng = 0,5 × điểm `DL_ens` thấp nhất của TP val |
| Tập giữ kín | vòng 1: `--muoi-chia chia4/5/6` (`k1_…`, cờ `--giu-kin-k4`); vòng 2: `--muoi-chia chia7/8/9` (`vong2_…`, cờ `--giu-kin-vong2`) |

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

Tập test giữ kín và bảng K4 (mục 4), cho mỗi `k` trong 4, 5, 6 (thay `v4` bằng `v5` và thêm `--nhan-v5` cho nhãn v5):

```powershell
& $PY -I -X utf8 code\build_public_bench.py --n 12000 --nhan-v4 --cua-so-v2 --muoi-chia chia$k --out data\processed\k1_v4_chia$k
# huấn luyện + evaluate.py --ket-hop như trên, 3 seed (2026, 1, 2) → runs\k4_v4_chia${k}_s<seed>
& $PY -X utf8 code\ket_hop_nang_cao.py cham --bench data\processed\k1_v4_chia$k --giu-kin-k4 `
      --runs k4_v4_chia${k}_s2026 k4_v4_chia${k}_s1 k4_v4_chia${k}_s2
```

```powershell
& $PY -X utf8 code\ket_hop_nang_cao.py tinh --out runs\k4_bang_v4 --boot-pp "DL_ens@le0.1" --da-dang-ky "DL_ens@le0.1" `
      --nhom "chia4=k4_v4_chia4_s2026,k4_v4_chia4_s1,k4_v4_chia4_s2" --nhom "chia5=..." --nhom "chia6=..."
& $PY -X utf8 code\ve_hinh.py
```

Vòng 2 (mục 4b, 5.0), cho mỗi `k` trong 7, 8, 9 (tương tự với `v5` và `--nhan-v5`):

```powershell
& $PY -I -X utf8 code\build_public_bench.py --n 12000 --nhan-v4 --cua-so-v2 --muoi-chia chia$k --out data\processed\vong2_v4_chia$k
# huấn luyện + evaluate.py --ket-hop như trên, 3 seed (2026, 1, 2) → runs\vong2_v4_chia${k}_s<seed>
& $PY -X utf8 code\ket_hop_nang_cao.py cham --bench data\processed\vong2_v4_chia$k --giu-kin-vong2 `
      --runs vong2_v4_chia${k}_s2026 vong2_v4_chia${k}_s1 vong2_v4_chia${k}_s2
```

```powershell
& $PY -X utf8 code\ket_hop_nang_cao.py chon2 --out runs\v2_chon_v4 --nhom "cu=..." ...   # chọn trên 7 tập chọn
& $PY -X utf8 code\ket_hop_nang_cao.py tinh --out runs\v4_bang_v4 --boot-pp "DL_ens+TFIDF" --da-dang-ky "DL_ens+TFIDF" `
      --nhom "chia7=vong2_v4_chia7_s2026,vong2_v4_chia7_s1,vong2_v4_chia7_s2" --nhom "chia8=..." --nhom "chia9=..."
& $PY -X utf8 code\du_doan_vong2.py; & $PY -X utf8 code\so_sanh_du_doan.py --out runs\v4_so_sanh
& $PY -X utf8 code\conformal.py --vong2 --out runs\v5_conformal --hinh docs\hinh\conformal_10_tap.png
& $PY -X utf8 code\hai_vong.py --out runs\v5_hai_vong --hinh docs\hinh\hai_vong.png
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
