# Báo cáo cuối kỳ: Phân loại cảnh báo DLP thật/giả bằng deep learning (NEXUS 2026)

| | |
|---|---|
| **Sinh viên thực hiện** | *[điền họ tên, mã sinh viên, lớp]* |
| **Giảng viên hướng dẫn** | *[điền]* |
| **Thời gian** | 16/11/2026 – 17/12/2026 |
| **Mã nguồn** | https://github.com/andangiudayne/nexus |

> Mọi số liệu trong báo cáo đều đo trên **dữ liệu và luật regex công khai**. Nguồn của từng số: `runs/<tên>/danh_gia/ket_qua.json`, hoặc mục 10 của `TIEN_DO_VA_HUONG_PHAT_TRIEN.md`.

---

## 1. Bài toán và đóng góp

Hệ thống chống rò rỉ dữ liệu (DLP) dựa trên regex quét mọi nội dung gửi ra ngoài: request tới dịch vụ trợ lý AI, form web, chat. Hễ gặp chuỗi *trông giống* dữ liệu nhạy cảm (cấu hình thiết bị mạng, mật khẩu đã băm, community SNMP, khoá chia sẻ trước…), hệ thống tạo một *incident*. Phần lớn incident là **báo động giả (FP)**: tài liệu hướng dẫn có lệnh mẫu, template có placeholder, mã nguồn chứa regex, dữ liệu mẫu. Báo động giả ở mức "99%" đã được ghi nhận trong khảo sát chuyên viên SOC [16].

**Mục tiêu.** Xây một model đặt *sau* hệ thống DLP (chế độ *shadow*), chấm điểm từng incident để tự đóng các FP chắc chắn. Ràng buộc cứng là **không bỏ sót TP nào**: ngưỡng được chọn trên tập val sao cho giữ 100% TP, rồi mới đo trên tập test.

**Đóng góp:**
1. **Benchmark NexusLeak-Pub**, dựng hoàn toàn từ nguồn công khai bằng script (không phát hành lại dữ liệu), cùng **bộ 25 regex công khai** viết lại từ netconan/RANCID và các định dạng hash đã công bố.
2. **HybridMIL:** model đa cửa sổ (multiple-instance learning). Model chỉ đọc các cửa sổ quanh chuỗi khớp regex, kết hợp vector luật và đích gửi, và cho biết cửa sổ nào quyết định (giải thích được).
3. **Phân tích lỗi dữ liệu:** tìm ra lỗi cắt cửa sổ làm mất bằng chứng (cửa sổ v2) và các nhãn sai theo quy tắc (nhãn v4). Đây là hai thay đổi có tác dụng lớn hơn mọi thay đổi model đã thử.
4. **Đánh giá nghiêm ngặt:** 5 seed, ablation, đường recall – giảm FP, kiểm tra tổng quát hoá sang hãng chưa thấy, đo độ trễ CPU.

---

## 2. Dữ liệu

### 2.1 Nguồn công khai

Toàn bộ dữ liệu tải bằng `scripts/tai_ve.py`. Script ghi nguồn và license vào `data/MANIFEST_TAI_VE.json`, chỉ tải `.safetensors`/`.parquet`/`.jsonl`/`.csv`/file cấu hình, không tải file pickle hay file thực thi. Danh sách đầy đủ (21 nguồn) ở mục 2.1 của `TIEN_DO_VA_HUONG_PHAT_TRIEN.md`. Các nguồn chính:

| Vai trò | Nguồn | Quy mô | License |
|---|---|---|---|
| Giai đoạn 1: chuỗi bí mật thật/giả có nhãn người | Issue Reports 54k (Zenodo 10.5281/zenodo.17430335) [3] | 54.203 ứng viên, 761 regex | CC BY 4.0 |
| Giai đoạn 1 | Prowl secrets corpus (HF `Podric/prowl-secrets-corpus`) | 503.027 đoạn | CC BY-NC 4.0 |
| Giai đoạn 1 | egemma PII/secrets synthetic (HF) | ~16 nghìn mẫu | CC0 |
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

```
payload ──25 luật + regex nhiễu──► vector luật ─────────────────────────────┐
   │                                                                        │
   └─ giải escape ─► ≤ 8 cửa sổ ±256 ký tự quanh chuỗi khớp                 │
                       │                                                    │
             Transformer encoder (ettin-encoder-32m) + embedding luật       │
                       │                                                    │
             MIL: gated-attention ⊕ max-pool ──► điểm từng cửa sổ (giải thích)
                       │                                                    │
                       └────────── nối ◄── MLP(vector luật), embedding host ┘
                                         ▼
                                    P(TP) của incident
```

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
  - B2: TF-IDF ký tự 3–5-gram trên cửa sổ + hồi quy logistic.
- **Kết hợp DL + TF-IDF** (`evaluate.py --ket-hop`): trung bình xác suất của DL và B2. Không học thêm tham số nào trên val.

---

## 4. Kết quả chính (N2)

**Cấu hình chính thức:** cửa sổ v2, HybridMIL với ettin-encoder-32m, giai đoạn 1 cố định, giai đoạn 2 chạy với **5 seed** (2026, 1, 2, 3, 4). Ngưỡng mỗi phương pháp là ngưỡng cao nhất giữ 100% TP trên val; mọi số đo là trên test. Hai benchmark có **cùng 12.000 incident** và chỉ khác quy tắc nhãn. Nguồn số liệu: `runs/n2_bang/BANG.md`.

**Bảng 1. Benchmark nhãn v4** (`pub_v4_cs2_n12000`; test 1.947 incident: 211 TP, 1.736 FP)

| Phương pháp | PR-AUC (TB ± ĐLC) | TP sót (5 seed) | Giảm FP % (TB ± ĐLC) | Nhỏ nhất – lớn nhất |
|---|---|---|---|---|
| B0 DLP mặc định | 0,108 | 0/0/0/0/0 | 0,0 | – |
| B1 Hồi quy logistic trên vector luật | 0,931 | 0/0/0/0/0 | 4,5 | – |
| B2 TF-IDF ký tự + hồi quy logistic | 0,996 | 0/0/0/0/0 | 75,6 | – |
| **DL HybridMIL** | 0,997 ± 0,002 | **0/0/0/0/0** | **97,5 ± 1,5** | 95,0 – 98,6 |
| DL + TF-IDF (trung bình xác suất) | 0,998 ± 0,000 | 0/1/0/0/0 | 91,7 ± 6,6 | 82,0 – 98,1 |

**Bảng 2. Benchmark nhãn v2** (`pub_v2_n12000_c5`; cùng incident; test 244 TP, 1.703 FP)

| Phương pháp | PR-AUC (TB ± ĐLC) | TP sót (5 seed) | Giảm FP % (TB ± ĐLC) | Nhỏ nhất – lớn nhất |
|---|---|---|---|---|
| B0 DLP mặc định | 0,125 | 0/0/0/0/0 | 0,0 | – |
| B1 Hồi quy logistic trên vector luật | 0,957 | 0/0/0/0/0 | 1,5 | – |
| B2 TF-IDF ký tự + hồi quy logistic | 1,000 | 0/0/0/0/0 | 91,4 | – |
| DL HybridMIL | 0,999 ± 0,001 | 0/0/0/0/0 | 70,5 ± 12,4 | 51,4 – 83,0 |
| **DL + TF-IDF (trung bình xác suất)** | 1,000 ± 0,000 | **0/0/0/0/0** | **96,7 ± 4,7** | 88,4 – 99,1 |

B0, B1, B2 không phụ thuộc seed của DL.

**Đọc kết quả:**
1. **Chỉ nhìn regex thì gần như không lọc được gì.** B1 học trọng số trên vector 25 luật mà chỉ giảm 1,5–4,5% FP khi phải giữ 100% TP. Lý do là cùng một luật khớp ở cả TP lẫn FP; phải đọc nội dung mới phân biệt được.
2. **Với nhãn v4, DL đơn lẻ là phương pháp tốt nhất:** 0 TP sót ở cả 5 seed, giảm 97,5 ± 1,5% FP, trong khi TF-IDF chỉ giảm 75,6%. Theo nghĩa thực tế, trên 1.736 FP của test, DL còn để lại 25–87 FP tuỳ seed (25 / 44 / 27 / 87 / 35), còn TF-IDF để lại 423.
3. **Với nhãn v2, kết quả ngược lại:** DL đơn lẻ dao động mạnh (51–83%), còn DL + TF-IDF tốt nhất (96,7%). Ngưỡng của DL bị các file test parser kéo xuống, vì nhãn v2 coi chúng là TP chỉ vì dài ≥ 10 dòng. Nhãn v4 loại đúng nhóm này.
4. **Kết hợp với TF-IDF có thể làm hại khi TF-IDF yếu.** Trên nhãn v4, seed 1, DL + TF-IDF sót TP `pub-011532` (file test có `neighbor 10.1.1.1`, dán sau tài liệu có lệnh mẫu). DL giữ được TP này (điểm 0,070, ngưỡng 0,008), nhưng TF-IDF chấm thấp (0,061) nên điểm trung bình rơi xuống dưới ngưỡng kết hợp.
5. **Kết quả một lần chạy có nhiễu lớn** (độ lệch chuẩn từ ±1,5 đến ±12,4 điểm). Đây là lý do mọi kết luận chính đều dựa trên 5 seed.

*Lưu ý: đây là kết quả trên benchmark tổng hợp (mục 7), không phải mức giảm FP khi vận hành thật.*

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

**N6 (mmBERT-base với cấu hình chính thức):** nhãn v4, cửa sổ v2, giai đoạn 1 `runs/gd1_mmBERT-base_daydu`, seed 2026; so với ettin-encoder-32m cùng seed (N2).

| Backbone (seed 2026, test nhãn v4) | DL PR-AUC | DL TP sót | DL giảm FP (%) | DL + TF-IDF giảm FP (%) | Huấn luyện giai đoạn 2 | Kích thước model |
|---|---|---|---|---|---|---|
| ettin-encoder-32m | **0,9984** | 0 | **98,6** | 88,5 | khoảng 12–15 phút | 129 MB |
| mmBERT-base | 0,9967 | 0 | 94,6 | 93,1 | 102 phút | 1,23 GB |

- Sau khi sửa cửa sổ và nhãn, cả hai backbone đều không sót TP nào. Backbone lớn **không** tốt hơn: mmBERT-base giảm 94,6% FP, thấp hơn ettin-32m ở cùng seed (98,6%) và hơi dưới khoảng 5 seed của ettin (95,0–98,6%).
- mmBERT-base huấn luyện chậm hơn khoảng 7 lần và model lớn gấp khoảng 10 lần. Ettin-encoder-32m vẫn là lựa chọn hợp lý.
- Chỉ chạy 1 seed cho mmBERT-base, nên chưa kết luận được về độ dao động của nó. Thời gian huấn luyện đo khi GPU chạy song song việc khác.

### 5.4 Tổng quát hoá (C7, N5)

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

TF-IDF không phụ thuộc seed. Ở nhãn v4 seed 2026, ngoài Juniper DL còn sót 1 TP Palo Alto (`pub-011336`, điểm 0,0109, ngưỡng 0,0110).

- **Cửa sổ v2 giúp DL tổng quát hoá tốt hơn, nhưng chưa ổn định.** Chỉ đổi cửa sổ (giữ nhãn v2): số TP Juniper bị sót giảm từ 7 xuống 0 ở 2/3 seed, còn seed 2 vẫn sót 5. Giảm FP tăng từ 65,6% lên khoảng 99%.
- Với nhãn v4, DL không sót TP Juniper nào ở cả 3 seed, nhưng **giảm FP dao động rất mạnh** (22–97%). Ở seed 1, ngưỡng recall 100% bị một TP val (không phải Juniper) điểm rất thấp kéo xuống 0,0015.
- **TF-IDF là phương pháp ổn định nhất trên hãng chưa thấy với nhãn v4** (0 sót, 97,6%). DL + TF-IDF ổn định về giảm FP (98,5–98,9%) nhưng sót đúng 1 TP Juniper ở mỗi seed.
- Kết luận: với một hãng chưa có trong dữ liệu huấn luyện, chưa phương pháp nào vừa 0 sót vừa ổn định ở mọi thiết lập. Khi triển khai cho hãng mới, nên giữ TF-IDF làm lưới an toàn hoặc bổ sung dữ liệu của hãng đó.

### 5.5 Những gì không hiệu quả

Các thí nghiệm dưới đây chạy trên benchmark nhãn v2, cửa sổ cũ, seed 2026, cùng test với mốc A1. Tiêu chí giữ một thay đổi: 0 TP sót trên test và giảm FP tốt hơn mốc.

| Thử nghiệm | DL PR-AUC | DL TP sót | DL giảm FP (%) | Kết luận |
|---|---|---|---|---|
| Mốc A1 | 0,987 | 1 | 92,5 | – |
| DAPT: MLM 2.000 bước trên 20 nghìn đoạn văn bản công khai [8] | 0,991 | 1 | 57,8 | bỏ |
| Hard-negative mining: thêm 2.000 FP khó nhất | 0,993 | 1 | 44,9 | bỏ |
| Giai đoạn 1 lớn: 484.906 mẫu, 20.000 bước | 0,994 | 3 | 96,8 | bỏ |
| Backbone lớn nhất (mmBERT-base, C2) | 0,997 | 1 | 98,2 | bỏ (vẫn sót) |

Cả bốn thay đổi đều làm PR-AUC tăng nhẹ nhưng không hết sót TP. Các TP bị sót luôn là TP có nhãn đáng ngờ, hoặc TP bị mất bằng chứng do cách cắt cửa sổ. Hai vấn đề này sau đó được sửa bằng cửa sổ v2 (5.1) và nhãn v4 (2.4). Thêm FP khó còn làm ngưỡng tệ hơn, vì vấn đề nằm ở các TP điểm thấp chứ không ở FP.

Temperature scaling (C6) giảm sai số hiệu chỉnh ECE trên test khoảng 2–5 lần, nhưng không đổi thứ hạng điểm. Vì vậy nó không ảnh hưởng tiêu chí TP sót / giảm FP; chỉ giữ làm công cụ đo.

### 5.6 Độ trễ (C8)

Model (ettin-encoder-32m, cửa sổ v2) xuất sang ONNX: điểm lệch tối đa 2,7·10⁻⁶ so với PyTorch, file 129 MB. Đo trên CPU Xeon E5-2686 v4, batch 1, 500 incident test (trung bình 2,51 cửa sổ/incident):

| ms / incident (TB / trung vị / p95) | 4 luồng | 1 luồng |
|---|---|---|
| Đầu-cuối (regex + cắt cửa sổ + tokenize + ONNX) | 104,7 / 90,8 / 229,1 | 241,7 / 198,8 / 582,1 |
| Chỉ model, PyTorch CPU | 82,1 / 70,8 / 186,8 | 233,4 / 193,1 / 552,5 |

- Khoảng 0,1 giây mỗi incident với 4 luồng, đủ để chấm từng cảnh báo ở chế độ shadow (demo: `docs/demo_shadow.md`).
- Trên CPU này, ONNX Runtime không nhanh hơn PyTorch. Lượng tử hoá INT8 không nhanh hơn mà còn làm điểm lệch tới 0,33, nên không dùng: ngưỡng recall 100% rất nhạy với độ lệch điểm.
- Chưa đo trên payload dài hàng trăm KB.

---

## 6. Trả lời câu hỏi nghiên cứu

**RQ1. Học trọng số trên các luật có tốt hơn cấu hình DLP mặc định không?**
Có, nhưng rất ít nếu chỉ dùng vector luật. Ở ràng buộc recall 100%, B1 (hồi quy logistic trên 25 luật) chỉ giảm 4,5% FP (nhãn v4) và 1,5% FP (nhãn v2) so với B0. Lý do là gần như luật nào cũng khớp ở cả TP lẫn FP (mục 2.3). Muốn lọc được FP phải đọc nội dung quanh chuỗi khớp: B2 và DL giảm 75–99% FP (Bảng 1). Vector luật vẫn có ích khi là một đầu vào phụ của DL: bỏ nó thì DL sót 3 TP trên 3 seed (Bảng 3).

**RQ2. Nhãn tự động (LLM) đáng tin đến đâu?**
Chưa trả lời được trong đề tài này. RQ2 cần một tập có cả nhãn người lẫn nhãn LLM, mà chưa tìm được nguồn công khai phù hợp. Vì vậy RQ2 được chuyển sang hướng phát triển (mục 8).

**RQ3. Ngưỡng và ràng buộc an toàn; thành phần nào của model cần thiết?**
- Ngưỡng recall 100% chọn trên val giữ được 100% TP trên test ở cả 5 seed của DL (nhãn v4). Đây là ràng buộc chính; nới xuống 99% hay 95% chỉ thêm 0,3–1,2 điểm giảm FP cho DL, nhưng sót 1–5 TP (Bảng 4).
- Ablation (Bảng 3): giai đoạn 1, vector luật, nhánh max-pool và focal loss đều góp phần giữ các TP khó; bỏ bất kỳ thành phần nào cũng làm sót 1–5 TP trên 3 seed. Đặc trưng host không đóng góp đo được trên benchmark này.
- Ngưỡng recall 100% rất nhạy: nó do một vài TP điểm thấp nhất trên val quyết định. Vì vậy cần nhiều seed (độ lệch chuẩn giảm FP ±0,6 đến ±12,4 điểm) và không nên dùng lượng tử hoá làm lệch điểm (mục 5.6).

**RQ4. Deep learning có hơn ML cổ điển (TF-IDF ký tự + hồi quy logistic) không?**
Nói thẳng: **trên benchmark này, DL dùng riêng chưa hơn TF-IDF một cách nhất quán.** DL chỉ hơn rõ trong một trường hợp: nhãn v4, hãng đã thấy, ở recall 100%. Ở các trường hợp còn lại, DL kém hơn hoặc ngang TF-IDF, hoặc bất ổn hơn. Giá trị chắc chắn của DL nằm ở việc kết hợp với TF-IDF (nhãn v2) và ở khả năng giải thích bằng cửa sổ. Chi tiết từng trường hợp:
- *Nhãn v2:* **DL dùng riêng chưa hơn TF-IDF.** DL giảm 70,5 ± 12,4% FP, TF-IDF 91,4%. Giá trị của DL nằm ở việc **kết hợp** với TF-IDF (96,7 ± 4,7%, 0 TP sót ở cả 5 seed).
- *Nhãn v4:* DL dùng riêng tốt hơn rõ ở recall 100% (97,5 ± 1,5% so với 75,6%, 0 TP sót ở cả 5 seed). Nhưng chỉ cần chấp nhận sót 1 TP thì TF-IDF đạt 97,9%, gần bằng DL (98,9%). Phần lớn lợi thế đến từ vài TP khó cuối cùng.
- *Hãng chưa thấy (Juniper, nhãn v4, 3 seed):* **DL dùng riêng chưa hơn TF-IDF.** Cả hai đều không sót TP Juniper, nhưng TF-IDF giảm 97,6% FP ổn định, còn DL dao động 22–97% tuỳ seed (Bảng 5).
- *Backbone:* backbone lớn hơn (mmBERT-base) không tốt hơn ettin-encoder-32m khi cửa sổ và nhãn đã đúng (mục 5.3).
- Ngoài con số, DL có một lợi thế mà TF-IDF không có: **giải thích được** bằng cửa sổ quyết định và trọng số attention (ví dụ trong `docs/demo_shadow.md`). Chuyên viên thấy ngay đoạn nào làm model giữ cảnh báo.
- Những thay đổi có tác dụng lớn nhất là **sửa dữ liệu** (cửa sổ v2, nhãn v4), không phải thay đổi model (mục 5.1, 5.5).

---

## 7. Hạn chế

- **Benchmark tổng hợp.** Incident được ghép từ nguồn công khai, chưa đo trên dữ liệu vận hành thật. Mức giảm FP trên benchmark **không phải** là mức giảm FP khi triển khai.
- **Nhãn sinh theo quy tắc.** Qua bốn phiên bản quy tắc nhãn, mỗi lần sửa đều đổi kết quả rõ rệt. Nhãn v4 dựa vào heuristic nhận diện "tên mẫu", nên có thể nhầm một thiết bị thật đặt tên không có số.
- **Nhãn v4 được thiết kế sau khi đã xem lỗi trên test.** Quy tắc v4 (và heuristic "tên mẫu") được chỉnh dựa trên các TP mà model sót, trong đó có TP thuộc tập test (`pub-001089`, `pub-005176`, `pub-008988`). Như vậy test không còn hoàn toàn "chưa thấy" đối với người thiết kế nhãn, và kết quả trên nhãn v4 (Bảng 1, 3, 4) có thể lạc quan hơn thực tế. Để đánh giá sạch hơn cần dựng lại benchmark với seed chia dữ liệu khác, hoặc giữ một tập test mới chưa từng được xem. Bảng nhãn v2 (Bảng 2) không bị ảnh hưởng bởi vấn đề này.
- **Nội dung TP còn hẹp.** Phần lớn cấu hình công khai là file test hoặc lab; Huawei thật rất ít (22 file); bộ luật chưa có cú pháp Fortinet/MikroTik.
- **Payload ngắn hơn thực tế.** Benchmark chính có payload trung vị 1.371 ký tự. Bản `--vo-dai` dài hơn chưa dùng cho bảng chính.
- **Giai đoạn 1 nhỏ.** Chưa dùng CredData và SecretBench (cần chạy script tải riêng hoặc tài khoản BigQuery).
- **Số seed còn ít.** Bảng chính có 5 seed, ablation và tổng quát hoá có 3 seed, mmBERT-base (N6) chỉ 1 seed. Ngưỡng recall 100% do vài TP điểm thấp nhất trên val quyết định, nên giảm FP dao động mạnh giữa các seed (đến 22–97% trên hãng chưa thấy). Các khác biệt 1–5 TP giữa cấu hình chỉ là xu hướng.
- **Hãng chưa thấy.** Khi một hãng không có trong dữ liệu huấn luyện, DL không ổn định (mục 5.4). Chưa thử với hãng nào khác ngoài Juniper.
- **Độ trễ** đo trên checkpoint cùng kiến trúc ở C8 (`runs/c5_cua_so_v2`), chưa đo lại cho checkpoint chính thức N2.

---

## 8. Hướng phát triển

1. **Giai đoạn 1 lớn hơn với nhãn người:** Samsung CredData (73.842 dòng có nhãn) và SecretBench (97.479 ứng viên, cần BigQuery).
2. **RQ2, nhãn tự động bằng LLM:** đo độ đồng thuận (Cohen's κ) giữa nhãn người và nhãn LLM, rồi thử chưng cất (LLM gán nhãn mềm, HybridMIL chạy hằng ngày).
3. **Dữ liệu vận hành thật có nhãn người** (ở nơi triển khai, không công khai): giai đoạn 3 tinh chỉnh và đo lại ngưỡng recall 100%.
4. **Mở rộng bộ luật** cho Fortinet và MikroTik (đã có 94 file cấu hình công khai nhưng bộ luật chưa bắt được).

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
