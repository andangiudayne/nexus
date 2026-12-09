# NEXUS 2026: Phân loại cảnh báo DLP thật/giả bằng deep learning

Hướng dẫn đầy đủ: dữ liệu, bộ regex, cách chạy, tiến độ và hướng phát triển.

*Cập nhật: 03/12/2026 (tuần 4; đã chạy A1, B1–B3, Phần 4, C1–C8 trên máy mới, tổng hợp ở mục 10.3). Tài liệu dành cho người tiếp tục đề tài.*

> **Về dữ liệu.** Repo này **chỉ dùng dữ liệu và luật regex công khai** (Hugging Face, Zenodo, GitHub). Mọi con số trong tài liệu đều đo trên dữ liệu công khai.

---

## Mục lục

1. [Bài toán](#1-bài-toán)
2. [Dữ liệu công khai: lấy ở đâu, bao nhiêu](#2-dữ-liệu-công-khai-lấy-ở-đâu-bao-nhiêu)
3. [Benchmark mô phỏng bài toán như thế nào](#3-benchmark-mô-phỏng-bài-toán-như-thế-nào)
4. [Bộ regex công khai: dựng như thế nào](#4-bộ-regex-công-khai-dựng-như-thế-nào)
5. [Dữ liệu có đủ rộng để nghiên cứu không?](#5-dữ-liệu-có-đủ-rộng-để-nghiên-cứu-không)
6. [Kiến trúc model HybridMIL](#6-kiến-trúc-model-hybridmil)
7. [Cấu trúc thư mục](#7-cấu-trúc-thư-mục)
8. [Hướng dẫn chạy từng bước](#8-hướng-dẫn-chạy-từng-bước)
9. [Nhật ký tiến độ](#9-nhật-ký-tiến-độ)
10. [Kết quả hiện có và bài học](#10-kết-quả-hiện-có-và-bài-học)
11. [Hướng phát triển](#11-hướng-phát-triển)
12. [Thiết kế thí nghiệm](#12-thiết-kế-thí-nghiệm)
13. [License, hạn chế và quy tắc làm việc](#13-license-hạn-chế-và-quy-tắc-làm-việc)

---

## 1. Bài toán

Hệ thống chống rò rỉ dữ liệu (DLP) dựa trên **regex** quét mọi nội dung gửi ra ngoài: request HTTP tới các dịch vụ trợ lý AI, form web, email… Hễ thấy thứ gì **trông giống** dữ liệu nhạy cảm (cấu hình thiết bị mạng, mật khẩu đã băm, community SNMP, khóa chia sẻ trước…), hệ thống sinh ra một *incident*. Phần lớn incident là **báo động giả (FP)**: tài liệu hướng dẫn, template có placeholder, mã nguồn chứa regex, dữ liệu mẫu, nhiễu web.

**Mục tiêu:** xây một model đặt **sau** hệ thống DLP (chế độ *shadow*), chấm điểm từng incident để xếp hàng đợi cho chuyên viên và tự đóng các FP chắc chắn. Ràng buộc cứng: **không được bỏ sót TP nào** (recall 100%).

**Khó khăn chính:**

| Đặc điểm | Hệ quả cho thiết kế |
|---|---|
| Lệch lớp nặng (TP chỉ vài %) | PR-AUC, focal loss, chọn ngưỡng theo recall |
| Rất ít nhãn do người xác nhận | Học chuyển giao từ dữ liệu công khai, dùng thêm nhãn mềm |
| Sót 1 TP coi như hỏng | Ngưỡng = mức cao nhất mà vẫn giữ 100% TP trên tập hiệu chỉnh |
| Bằng chứng chỉ nằm trong vài trăm ký tự của một payload rất dài | Model chỉ đọc các **cửa sổ** quanh chuỗi khớp |
| Payload có thể là JSON một dòng, có escape `\n`, nhiều ngôn ngữ | Giải escape trước khi quét; thử cả backbone đa ngữ |
| Cùng một regex khớp cả TP lẫn FP | Vector luật không đủ, phải đọc **nội dung** |

---

## 2. Dữ liệu công khai: lấy ở đâu, bao nhiêu

Toàn bộ được tải bằng một lệnh, `python -I -X utf8 scripts/tai_ve.py`. Script ghi nguồn, license và dung lượng vào `data/MANIFEST_TAI_VE.json`, và **không tải file thực thi/pickle** (chỉ lấy `.safetensors`, `.parquet`, `.jsonl`, `.csv`, file cấu hình).

### 2.1 Bảng nguồn

| # | Tên thư mục (`data/raw/…`) | Trang nguồn | Nội dung, quy mô | Dung lượng | License | Dùng vào |
|---|---|---|---|---|---|---|
| 1 | `zenodo_issue_reports_54k` | Zenodo [10.5281/zenodo.17430335](https://doi.org/10.5281/zenodo.17430335), bài báo [arXiv 2410.23657](https://arxiv.org/abs/2410.23657) | **54.203** ứng viên do **761 regex** bắt trong GitHub issue, kèm ngữ cảnh và **nhãn người** (5.873 TP / 48.330 FP, khoảng 11% TP) | 128 MB | CC BY 4.0 | Giai đoạn 1: dùng 26.666 mẫu |
| 2 | `prowl_secrets` | Hugging Face [Podric/prowl-secrets-corpus](https://huggingface.co/datasets/Podric/prowl-secrets-corpus) | **503.027** đoạn (code, Jira, Confluence, log, chat), 181.530 đoạn có secret; nhiều hard negative (hash, UUID, base64, git sha) | 72 MB | **CC BY-NC 4.0** | Giai đoạn 1: dùng 23.735 mẫu |
| 3 | `egemma_synthetic` | HF [nekomimi-llc/egemma-pii-secrets-synthetic](https://huggingface.co/datasets/nekomimi-llc/egemma-pii-secrets-synthetic) | Secret ẩn trong ngữ cảnh hội thoại của agent + 2.337 đoạn "trông giống secret nhưng không phải" | 6,3 MB | CC0 | Giai đoạn 1: dùng 16.274 mẫu |
| 4 | `batfish_configs` | GitHub [batfish/batfish](https://github.com/batfish/batfish) (thư mục `testconfigs` và `networks/*/configs`) | **~1.700 file cấu hình đa hãng**: Cisco IOS/XR/ASA, Juniper, Arista, Palo Alto, Fortinet, F5, Cumulus… | 1,6 MB | Apache-2.0 | Nội dung TP |
| 5 | `netconfigqa21` | HF [hbnunlp/NetConfigQA2.1](https://huggingface.co/datasets/hbnunlp/NetConfigQA2.1) | **100 file `.cfg` Cisco IOS đầy đủ** thuộc 4 topology (SP/DC), có `secret 5 $1$…` và BGP neighbor | 4,9 MB | **CC BY-ND 4.0** | Nội dung TP; topology LabD chỉ dùng cho test |
| 6 | `netpilot_labs` | GitHub [netpilot-labs/network-labs](https://github.com/netpilot-labs/network-labs) | Cấu hình lab: Cisco IOS, vJunos, Arista, MikroTik, SONiC (183 file) | 1,8 MB | BSD-3 | Nội dung TP |
| 7 | `netconan` | GitHub [intentionet/netconan](https://github.com/intentionet/netconan) | Công cụ ẩn danh cấu hình mạng; chứa bộ regex mật khẩu/community **gốc RANCID** và file mẫu | 0,4 MB | Apache-2.0 | **Nguồn của bộ regex** (mục 4); ẩn danh ví dụ thật nếu cần |
| 8 | `claude_code_traces_mimo` | HF [choucsan/mimo-claude-code-traces-1k](https://huggingface.co/datasets/choucsan/mimo-claude-code-traces-1k) | ~1.000 session trợ lý AI lập trình (user/assistant/`tool_use`/`tool_result`) | 39 MB | MIT | "Vỏ" payload: dựng request JSON |
| 9 | `claude_code_traces_fable5` | HF [AlinCiocan/fable-5-claude-code-traces](https://huggingface.co/datasets/AlinCiocan/fable-5-claude-code-traces) | 18 session dài cùng dạng | 48 MB | CC BY 4.0 | "Vỏ" payload |
| 10 | `multivendor_cli` | HF [gesh75/multivendor-cli-commands](https://huggingface.co/datasets/gesh75/multivendor-cli-commands) | **70.006 lệnh CLI** của 17 hãng; 2.852 lệnh có từ khóa nhạy cảm (password/secret/community/key…) kèm placeholder | 0,9 MB | MIT | Nội dung FP "tài liệu lệnh mẫu" |
| 11 | `um_dlp_benchmark` | HF [alibustami/UM-DLP-Public-Benchmarking-Dataset](https://huggingface.co/datasets/alibustami/UM-DLP-Public-Benchmarking-Dataset) | 1.343 bản ghi DLP (tài chính/PCI/PII), phân loại kiểu "từ khóa sai" / "ngữ cảnh đúng" | 0,5 MB | CC BY 4.0 | Tham khảo cách thiết kế hard negative |
| 12 | `synthetic_sensitive_code` | HF [nisaefendioglu/synthetic-sensitive-data-in-source-code-n300](https://huggingface.co/datasets/nisaefendioglu/synthetic-sensitive-data-in-source-code-n300) | 300 đoạn code/config có secret + bộ hard negative | 0,9 MB | MIT | Kiểm thử nhanh |
| 13 | `telecom_intent_config` | HF [nraptisss/telecom-intent-config-sft-10k](https://huggingface.co/datasets/nraptisss/telecom-intent-config-sft-10k) | 10.000 cặp ý định → cấu hình mạng (JSON) | 15 MB | Apache-2.0 | Nội dung FP khó `y_dinh_cau_hinh` và khung ticket cho TP (B1, cờ `--fp-y-dinh`) |
| 14 | `zenodo_esem2025_secretbench_llm` | Zenodo [10.5281/zenodo.15273217](https://doi.org/10.5281/zenodo.15273217) | Mã nguồn fine-tune LLM trên SecretBench (bài ESEM 2025) | 4,8 MB | CC BY 4.0 | Tham khảo |
| 15 | `cfg_netutils` | GitHub [networktocode/netutils](https://github.com/networktocode/netutils) (`tests/unit/mock/config`) | ~220 file cấu hình mẫu nhiều hãng (Cisco, Juniper, Arista, Huawei, Nokia, Palo Alto, Fortinet…) | 2,4 MB | Apache-2.0 | Nội dung TP (B2) |
| 16 | `cfg_hier_config` | GitHub [netdevops/hier_config](https://github.com/netdevops/hier_config) (`testdata/cases`) | ~245 file running/intended config của 14 nền tảng (có `huawei_vrp`, `nokia_srl`, `vyos`…) | < 0,1 MB | MIT | Nội dung TP (B2) |
| 17 | `cfg_napalm` | GitHub [napalm-automation/napalm](https://github.com/napalm-automation/napalm) (`mocked_data/test_get_config*`) | 24 file running/startup config (IOS, IOS-XR, NX-OS, EOS, Junos) | 0,1 MB | Apache-2.0 | Nội dung TP (B2) |
| 18 | `cfg_napalm_huawei_vrp` | GitHub [napalm-automation-community/napalm-huawei-vrp](https://github.com/napalm-automation-community/napalm-huawei-vrp) | Cấu hình Huawei VRP5 mẫu (`display current-configuration`) | < 0,1 MB | Apache-2.0 | Nội dung TP (B2) |
| 19 | `cfg_ensp_lab` | GitHub [dashen491/ensp-lab](https://github.com/dashen491/ensp-lab) | 18 file `.cfg` lab Huawei eNSP | < 0,1 MB | MIT | Nội dung TP (B2) |
| 20 | `cfg_containerlab` | GitHub [srl-labs/containerlab](https://github.com/srl-labs/containerlab) (`lab-examples`) | ~35 file cấu hình lab (Nokia SR Linux/SR OS, FRR, Arista, XRd…) | < 0,1 MB | BSD-3-Clause | Nội dung TP (B2) |
| 21 | `swe_agent_trajectories` | HF [nebius/SWE-agent-trajectories](https://huggingface.co/datasets/nebius/SWE-agent-trajectories) | 80.036 trajectory agent sửa lỗi GitHub; tải 2/12 file (13.394 trajectory, trung vị ~41 KB/trajectory) | 184 MB | CC BY 4.0 | "Vỏ" payload dài (B3, cờ `--vo-dai`); tải bằng `--chi mo_rong` |
| 22 | `creddata` | GitHub [Samsung/CredData](https://github.com/Samsung/CredData) (repo chỉ có nhãn + script; mã nguồn tải lại từ 337 repo GitHub công khai theo `snapshot.json`) | **54.795 dòng có nhãn người** đọc được (T 14.255, F 40.540; bỏ 3.903 dòng nhãn X) từ 325/337 repo; 12 repo không còn commit trên GitHub. Đọc bằng `code/creddata_doc.py` (giá trị bí mật được làm mờ cho cả T và F) | 165 MB repo + mã nguồn tải về; `creddata_dong.jsonl` 23 MB | Apache-2.0 (repo CredData); mỗi file theo license của repo gốc | Giai đoạn 1 (H11, cờ `build_aux.py --creddata`) |

**Tổng dữ liệu:** khoảng **340 MB**. Cộng thêm **6 model** (khoảng 1,6 GB, chỉ `.safetensors`):

| Model | Nguồn (Hugging Face) | Vai trò |
|---|---|---|
| ettin-encoder-32m | `jhu-clsp/ettin-encoder-32m` | Backbone chính (nhanh trên CPU) |
| mmBERT-small | `jhu-clsp/mmBERT-small` | Backbone đa ngữ, có tiếng Việt |
| prowl-secret-encoder | `Podric/prowl-secret-encoder` | Backbone đã biết phát hiện secret (CC BY-NC) |
| cbx-secrets-detector-32M | `CobuildX-AI/cbx-secrets-detector-32M` | Baseline / ý kiến thứ hai |
| credential-line-32m | `zaindanaharper/credential-line-32m` | Baseline mức dòng |
| dlp-tier2-en-electra | `querypieai/dlp-tier2-en-electra-auto-f2` | Baseline kiến trúc "regex → model xét lại" |

### 2.2 Nguồn biết nhưng chưa tải (để mở rộng)

| Nguồn | Quy mô | Vì sao chưa tải |
|---|---|---|
| SecretBench ([GitHub setu1421/SecretBench](https://github.com/setu1421/SecretBench)) | 97.479 ứng viên regex, 15.084 TP, nhãn tay | Dữ liệu nằm trên Google BigQuery, cần tài khoản Google Cloud |
| misc-merged-claude-code-traces-v1 (HF `nlile/...`) | 32.133 request | License chưa ghi rõ (kiểm tra lại ngày 03/12/2026: thẻ dataset vẫn không có trường license), 1,2 GB → **bỏ qua (B5)** |
| Microsoft GUIDE (Kaggle) | ~1 triệu incident SOC có nhãn TP/BP/FP | Dạng bảng, không có văn bản; chỉ để trích dẫn |

### 2.3 Từ nguồn thô đến dữ liệu huấn luyện

| Bộ dữ liệu xử lý | Script | Dựng từ | Quy mô |
|---|---|---|---|
| `data/processed/aux_gd1` (giai đoạn 1) | `code/build_aux.py` | Nguồn 1, 2, 3 | 54.407 train / 7.416 val / 4.852 test |
| `data/processed/pub` (benchmark NexusLeak-Pub, giai đoạn 2) | `code/build_public_bench.py` | Nguồn 4–10 + bộ sinh `code/sinh_du_lieu.py` | **Tùy chọn `--n`** (xem dưới) |

**Không bắt buộc 12.000 incident.** Số incident chỉ là tham số `--n`; thứ thật sự quan trọng là các *nguồn* ở bảng trên. Benchmark được ghép từ các nguồn đó, nên dựng to hay nhỏ đều cùng dạng. Gợi ý:

| Mục đích | `--n` | Số TP xấp xỉ | Thời gian 1 epoch (CPU) |
|---|---|---|---|
| Thử nhanh code | 600 | ~100 | ~1 phút |
| **Làm thí nghiệm hằng tuần (khuyên dùng)** | **3.000** | ~450 | ~4–5 phút |
| Kết quả cuối để báo cáo | 6.000–12.000 | ~900–1.800 | ~9–17 phút |

Lưu ý: tập val phải có đủ TP (ít nhất vài chục) thì ngưỡng mới ổn định. Với `--n 600`, val chỉ có khoảng 10 TP nên ngưỡng dao động mạnh.

---

## 3. Benchmark mô phỏng bài toán như thế nào

Không có dataset công khai nào chứa sẵn cảnh báo DLP có nhãn TP/FP. Cách làm là **ghép từng thành phần** của một incident DLP từ một nguồn công khai:

| Thành phần của incident | Nguồn công khai | Ghi chú |
|---|---|---|
| **"Vỏ" payload**: request JSON một dòng gửi tới dịch vụ trợ lý AI | Session trợ lý AI lập trình công khai (nguồn 8, 9), dựng lại thành body request | |
| "Vỏ" payload: form web, chat UI, telemetry | Bộ sinh trong `build_public_bench.py` (web, chat UI, gateway LLM dạng OpenAI) | |
| **Nội dung TP**: cấu hình thiết bị mạng có mật khẩu/hash/community/khóa | Cấu hình thật công khai (nguồn 4, 5, 6), với giá trị bí mật thay mới cùng định dạng; cấu hình Cisco/Huawei/Junos/snmpd do bộ sinh tạo; bảng kê thiết bị có IP nội bộ và mật khẩu | |
| **Nội dung FP**: tài liệu hướng dẫn có lệnh mẫu, template, mã nguồn chứa regex, dữ liệu mẫu, nhiễu web | Lệnh CLI có placeholder (nguồn 10), bộ sinh FP khó (template Jinja/Ansible, code quét, SQL seed, CSS/HTTP/base64) | |
| **Bộ luật regex** của hệ thống DLP | Bộ 25 regex công khai (mục 4), viết lại từ netconan/RANCID và các định dạng hash đã công bố | |
| **Nhãn người** TP/FP trên ứng viên do regex bắt | Issue Reports 54k (nguồn 1): đúng dạng "regex bắt → người phân xử" | dùng cho giai đoạn 1 |
| Nhãn tự động từ LLM | egemma (nguồn 3) có phần do LLM kiểm | hạn chế |
| Payload dài | Payload công khai hiện chỉ vài KB | hạn chế, xem mục 5 |

---

## 4. Bộ regex công khai: dựng như thế nào

File: `code/regex_cong_khai.txt`. Mỗi dòng một regex; dòng bắt đầu bằng `#` là chú thích; luật được đặt tên **G01…G25** theo thứ tự. `code/common.py → load_rules()` dùng bộ này **mặc định**.

### 4.1 Quy trình dựng

1. **Liệt kê loại nội dung cần bắt**, giữ đúng ý tưởng của bài toán: dòng đầu file cấu hình, các định dạng mật khẩu/hash, dòng cấu hình chứa bí mật, thông tin đăng nhập dạng khóa=giá trị, IP nội bộ.
2. **Lấy mẫu từ nguồn công khai:**
   - *Dòng cấu hình chứa bí mật* (G15, G17–G23): rút gọn từ `netconan/default_pwd_regexes.py`. File này gồm danh sách `default_pwd_line_regexes` và `default_com_line_regexes`, lấy từ bộ lọc mật khẩu của **RANCID**. Mình bỏ các nhóm `(?P<prefix>…)` dùng để thay thế, chỉ giữ phần nhận dạng, và gộp các mẫu cùng loại.
   - *Định dạng hash* (G08–G14): theo đặc tả crypt chuẩn (`$1$`, `$2b$`, `$5$`, `$6$`), Cisco type 7/8/9, Juniper `$9$` (netconan `utils/juniper_secrets.py`), Huawei `%^%#…%^%#`. Đây đều là định dạng được công bố trong tài liệu hãng, passlib và hashcat.
   - *Dòng đầu/định danh cấu hình* (G01–G07): chuỗi thiết bị tự in ra trong `show running-config` / `display current-configuration` / `show configuration | display set`.
   - *G24*: kiểu luật "generic password" của các công cụ quét secret mã nguồn mở (gitleaks, detect-secrets).
   - *G25*: dải IP nội bộ theo **RFC 1918** khi đứng sau `ip address`/`host`/`neighbor`/`peer`/`mgmt`.
3. **Cố định 25 luật**, để vector luật có số chiều cố định. Đổi số luật thì phải huấn luyện lại.
4. **Kiểm thử:** dựng benchmark 600 incident bằng bộ luật mới. Cả 25 luật đều bắt được nội dung, và gần như luật nào cũng khớp ở **cả TP lẫn FP** (ví dụ G18 `enable password/secret`: 28 lần ở TP, 231 lần ở FP). Như vậy benchmark vẫn giữ đúng tính chất cốt lõi: chỉ nhìn regex thì không phân biệt được thật/giả.

### 4.2 Danh sách luật

| Luật | Bắt cái gì | Nguồn |
|---|---|---|
| G01 | `! NVRAM config last updated` / `! Last configuration change` | Đầu ra Cisco IOS |
| G02 | `Current configuration : N bytes` | Cisco IOS |
| G03 | `Building configuration...` | Cisco IOS |
| G04 | `sysname <tên>` | Huawei VRP |
| G05 | `set version <phiên bản>` | Junos (dạng set) |
| G06 | `hostname <tên>` | Cisco/Arista |
| G07 | `set system host-name <tên>` | Junos |
| G08 | `password/secret/key 7 <hex>` (Cisco type 7) | Định dạng công khai; netconan xử lý type 7 |
| G09 | `$1$salt$hash` (md5crypt / Cisco type 5) | Đặc tả crypt |
| G10 | `$8$…` / `$9$…` (Cisco type 8/9) | Tài liệu Cisco; hashcat 9200/9300 |
| G11 | `$9$…` (Juniper) | netconan `juniper_secrets.py` |
| G12 | `%^%#…%^%#`, `@%@%…%@%@` | Tài liệu Huawei VRP |
| G13 | `$2a$/$2b$/$2y$` (bcrypt) | Đặc tả crypt |
| G14 | `$5$` / `$6$` (sha-crypt) | Đặc tả crypt |
| G15 | `snmp-server community <chuỗi>` | netconan / RANCID |
| G16 | `rocommunity` / `rwcommunity` | Net-SNMP `snmpd.conf(5)` |
| G17 | `set snmp community` / `snmp-agent community` | netconan (JUNOS) / Huawei |
| G18 | `enable password/secret [n] <giá trị>` | netconan / RANCID |
| G19 | `username … password/secret <giá trị>` | netconan / RANCID |
| G20 | `tacacs/radius(-server) … key <giá trị>` | netconan / RANCID |
| G21 | `neighbor <ip> password <giá trị>` | netconan / RANCID |
| G22 | `pre-shared-key` / `isakmp key` | netconan / RANCID |
| G23 | `authentication-key` / `message-digest-key N md5` | netconan / RANCID |
| G24 | `password=…`, `pwd: …` | Kiểu luật của gitleaks / detect-secrets |
| G25 | IP RFC 1918 sau `ip address`/`host`/`neighbor`/`peer`/`mgmt` | RFC 1918 |

Ngoài 25 luật chính còn có các **regex nhiễu `NH_*`** trong `code/common.py`, ví dụ: CSS `nth-child`, header HTTP, base64 dài, markdown tài liệu, câu giải thích "enable password khi…". Chúng chỉ đưa vào vector luật như dấu hiệu FP, **không** sinh incident.

**Quy tắc nhãn v2** (`--nhan-v2`) coi G01–G07 là luật "định danh cấu hình", không chứa bí mật. Một đoạn cấu hình chỉ được tính TP khi khớp ít nhất một luật G08–G25 với giá trị không phải placeholder, hoặc dài từ 10 dòng cấu hình trở lên. **Nếu đổi thứ tự luật, phải sửa `HEADER_RULES` trong `code/build_public_bench.py`.**

**Quy tắc nhãn v3** (`--nhan-v3`, C5): giống v2, thêm hai điều. (a) Giá trị chỉ là tên trường viết hoa (`COMMUNITY`, `PASSWORD`, `SECRET`, `KEY`…) hoặc community `public`/`private` được coi là placeholder. (b) TP phải có ít nhất một chuỗi khớp luật nằm trong chính nội dung TP, đúng dạng nó xuất hiện trong payload (khi dán qua công cụ Read, mỗi dòng có tiền tố số dòng). Kết quả ở mục 10.1 (C5).

### 4.3 Dùng bộ luật khác

Muốn thử bộ luật khác, đặt file luật (cùng định dạng, 25 luật) rồi trỏ tới nó bằng biến môi trường:

```powershell
$env:NEXUS_REGEX = "D:\duong\dan\ngoai\repo\bo_luat_rieng.txt"
```

---

## 5. Dữ liệu có đủ rộng để nghiên cứu không?

**Trả lời ngắn:** đủ cho phần phương pháp (học trước, chọn kiến trúc, so sánh với baseline, ablation). **Không đủ** để kết luận về hiệu quả khi vận hành thật.

| Khía cạnh | Đánh giá | Ghi chú |
|---|---|---|
| Số mẫu có nhãn cho giai đoạn 1 | ✅ Rất đủ | Hơn 557k mẫu có nhãn (nguồn 1–3), hiện mới dùng khoảng 67k |
| Độ đa dạng "vỏ" payload | ✅ Đủ | Khoảng 1.000 session trợ lý AI, cùng web/chat/gateway |
| Độ đa dạng nội dung TP | ⚠ Trung bình | Khoảng 1.900 file cấu hình, phần lớn là file test/lab; Cisco và Juniper nhiều, **Huawei thật ít** (chủ yếu từ bộ sinh) |
| Độ đa dạng nội dung FP | ⚠ Trung bình | Lệnh CLI thật cùng 5 loại FP do bộ sinh tạo; FP ngoài đời đa dạng hơn |
| Độ dài payload | ❌ Lệch | Payload công khai chỉ vài KB. Model đọc cửa sổ nên ít ảnh hưởng, nhưng số luật nhiễu khớp sẽ khác |
| Độ khó | ❌ Còn dễ | Nhãn sinh theo quy tắc; TF-IDF đã đạt PR-AUC ~1,0 trên benchmark cũ |
| Nhãn LLM | ❌ Chưa có nguồn công khai phù hợp | RQ2 cần tập có cả nhãn người và nhãn LLM |

**Muốn mở rộng thì làm theo thứ tự này:**
1. **Tăng độ khó FP:** thêm tài liệu kỹ thuật thật, ví dụ đoạn hướng dẫn cấu hình lấy từ `telecom_intent_config` (đã tải) và các trang tài liệu hãng có lệnh mẫu.
2. **Tăng nội dung TP Huawei thật:** tìm thêm file cấu hình lab Huawei VRP công khai trên GitHub (lọc license cho phép).
3. **Giai đoạn 1 lớn hơn:** SecretBench (cần BigQuery), CredData (chạy script tải).
4. **Payload dài hơn:** ghép nhiều lượt session, hoặc dùng SWE-agent trajectories để chèn nội dung vào payload dài.

---

## 6. Kiến trúc model HybridMIL

```
payload thô ──25 luật + regex nhiễu─────► vector luật ───────────────────────────┐
     │                                                                          │
     └─ giải escape JSON ─► K cửa sổ ±256 ký tự quanh chuỗi khớp (đánh dấu ⟦ ⟧) │
                              │                                                 │
                    Transformer encoder (ettin-32m / mmBERT-small / prowl)      │
                              │ + embedding "luật nào sinh ra cửa sổ"           │
                    MIL: gated-attention ⊕ max-pool ──► điểm từng cửa sổ (để giải thích)
                              │                                                 │
                              └──────────── nối ◄── MLP(vector luật) ◄──────────┘
                                             ◄── embedding đích gửi (host)
                                             ▼
                                       P(TP) của incident
```

- **Multiple-Instance Learning:** mỗi incident là một "túi" gồm nhiều cửa sổ. Chỉ cần một cửa sổ chứa bí mật thật là incident thành TP. Trọng số attention cho biết cửa sổ nào quyết định, dùng để giải thích cho chuyên viên.
- **Huấn luyện 3 giai đoạn:** (1) học "chuỗi bí mật thật hay giả" trên nguồn 1–3; (2) học hình dạng incident trên benchmark NexusLeak-Pub; (3) tùy chọn: tinh chỉnh trên dữ liệu có nhãn của nơi triển khai (không nằm trong repo). DAPT (MLM trên văn bản không nhãn) là bước tùy chọn.
- **Loss:** focal BCE với `pos_weight`; nhãn mềm; trọng số theo nguồn nhãn (người: 1,0; nhãn tự động đồng thuận: 0,8; mâu thuẫn: 0,5); loss phụ trên cửa sổ có điểm cao nhất.
- **Chọn ngưỡng:** mức cao nhất mà vẫn giữ 100% TP trên val; báo cáo trên test kèm CI95 bằng bootstrap.

---

## 7. Cấu trúc thư mục

```
nexus/
├── TIEN_DO_VA_HUONG_PHAT_TRIEN.md   ← tài liệu này
├── README.md
├── .gitignore                       chặn data/, models/, runs/ và file cục bộ
├── scripts/tai_ve.py                tải 14 nguồn dữ liệu + 6 model, ghi MANIFEST
├── code/
│   ├── regex_cong_khai.txt          25 luật regex công khai (mục 4)
│   ├── common.py                    nạp luật, regex nhiễu, giải escape JSON, cắt cửa sổ, vector luật, JSONL
│   ├── sinh_du_lieu.py              bộ sinh khóa/hash đúng định dạng, cấu hình đa hãng, bảng kê thiết bị, FP khó
│   ├── build_public_bench.py        dựng benchmark NexusLeak-Pub (--n, --nhan-v2)
│   ├── build_aux.py                 dữ liệu giai đoạn 1
│   ├── model.py                     HybridMIL
│   ├── data.py, train.py            huấn luyện
│   ├── evaluate.py, metrics.py      đánh giá với baseline B0/B1/B2, CI95
│   ├── predict.py                   chấm điểm chế độ shadow → CSV
│   └── dapt_mlm.py                  pretrain tiếp (MLM)
├── docs/
│   ├── 04_HUONG_DAN_CHAY.md         lệnh chi tiết, gồm cả ablation và GPU
│   └── 05_NGUON_THAM_KHAO.md        tài liệu tham khảo
├── data/    (không commit)          raw/, processed/aux_gd1, processed/pub_*
├── models/  (không commit)          6 model tải về
└── runs/    (không commit)          log, checkpoint, kết quả đánh giá
```

**Schema một incident (JSONL):**

```json
{"id": "pub-000123", "source": "pub:cisco_ios", "dest_host": "api.example.com", "channel": "web_post",
 "text": "<payload thô>", "label": 1, "label_soft": 1.0, "label_src": "synthetic",
 "group": "<khóa nhóm để chia tập>", "rules": {"G01": 0, "G08": 1},
 "windows": [{"rule": "G08", "match": "...", "window": "...⟦...⟧..."}], "meta": {}}
```

---

## 8. Hướng dẫn chạy từng bước

### 8.0 Cách nhanh nhất: một lệnh chạy trọn gói

```powershell
git clone https://github.com/andangiudayne/nexus.git
cd nexus
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python chay_tat_ca.py --nhanh   # kiểm tra máy: dựng 600 incident, mỗi giai đoạn 20 bước (~5 phút sau khi tải xong)
python chay_tat_ca.py           # chạy chuẩn
```

`chay_tat_ca.py` làm lần lượt 6 bước của mục 8.2–8.4: tải → dữ liệu giai đoạn 1 → benchmark → giai đoạn 1 → giai đoạn 2 → đánh giá. Cuối cùng nó in bảng kết quả. Bước nào đã có đầu ra thì tự bỏ qua, nên bị ngắt thì cứ chạy lại lệnh cũ; muốn làm lại một bước thì xoá thư mục đầu ra của bước đó.

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `--n` | 3000 (`--day-du`: 12000) | Số incident của benchmark |
| `--epochs` | 2 (`--day-du`: 3) | Số epoch giai đoạn 2 |
| `--nhan` | v2 | Quy tắc nhãn (`v1` / `v2`) |
| `--encoder` | `models/ettin-encoder-32m` | Đổi backbone |
| `--nhanh` | tắt | Chạy thử để kiểm tra máy |
| `--day-du` | tắt | **Chế độ đầy đủ cho máy nhiều dung lượng:** dùng toàn bộ Issue Reports, 150k mẫu Prowl, benchmark 12.000, giai đoạn 1 chạy 2.000 bước |
| `--so-sanh-backbone` | tắt | Lặp qua 5 backbone (ettin-32m, mmBERT-small, ettin-150m, SecureBERT 2.0, mmBERT-base) rồi in kết quả từng cái (RQ4). Trên CPU rất lâu; nên dùng GPU |
| `--bo-qua-tai` | tắt | Bỏ bước tải khi đã có dữ liệu |
| `--ten` | trống | Tên thí nghiệm, thêm vào tên thư mục benchmark và giai đoạn 2 (ví dụ `--ten b1` → `pub_v2_n12000_b1`, `runs/gd2_…_v2_n12000_b1`) |
| `--fp-y-dinh`, `--fp-cfg-ngan` | 0 (tắt) | (B1) Tỉ lệ 2 loại FP khó mới trong các FP, ví dụ `0.2` |
| `--cfg-da-hang` | tắt | (B2) Thêm cấu hình đa hãng công khai (nguồn 15–20) |
| `--prowl`, `--issue`, `--buoc-gd1` | theo chế độ | (Phần 4) Số mẫu Prowl / Issue Reports và số bước giai đoạn 1; đổi thì thư mục dữ liệu và run có hậu tố riêng |
| `--vo-dai` | tắt | (B3) Vỏ SWE-agent (nguồn 21) và payload `llm_api` dài 20–400 KB. Cần tải trước: `python -I -X utf8 scripts/tai_ve.py --chi mo_rong` |

Đầu ra: `data/processed/pub_v2_n3000/`, `runs/gd1_<backbone>/`, `runs/gd2_<backbone>_v2_n3000/danh_gia/BANG_KET_QUA.md`. Thư mục checkpoint có tên backbone, nên đổi backbone sẽ không dùng nhầm checkpoint cũ.

**Khuyên dùng trên máy mới (1 TB):** `python chay_tat_ca.py --nhanh` để kiểm tra, rồi `python chay_tat_ca.py --day-du`. Bước tải lấy khoảng 4,3 GB: dữ liệu 340 MB, cộng 9 model gồm 3 backbone lớn (ettin-encoder-150m, mmBERT-base, SecureBERT 2.0, khoảng 2,4 GB). Cả 3 backbone lớn đã được tải thử và nạp thành công qua `load_encoder` ngày 03/12/2026.

Đã chạy thử `--nhanh` thành công trên máy gốc ngày 03/12/2026. Chế độ `--day-du` đã chạy thành công trên máy mới ngày 03/12/2026: 23,5 phút với GPU RTX 5060 Ti (kết quả ở mục 10.1). Chưa đo thời gian `--day-du` trên máy chỉ có CPU.

Thời gian ước tính trên CPU (12–18 luồng), chưa tính bước tải: giai đoạn 1 khoảng 5 phút; benchmark 3.000 khoảng vài phút; giai đoạn 2 khoảng 4–5 phút mỗi epoch.

Các mục 8.1–8.4 dưới đây là **từng bước thủ công**, dành cho khi muốn chạy riêng một bước.

### 8.1 Cài đặt (một lần)

```powershell
git clone https://github.com/andangiudayne/nexus.git
cd nexus
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Môi trường đã dùng: Windows, Python 3.12 (Anaconda), torch 2.x bản CPU, transformers 5.x. Máy chỉ có CPU, 12–18 luồng. Mọi lệnh chạy **từ thư mục gốc của repo**. Dùng `-X utf8` vì log có tiếng Việt; dùng `-I` cho các script đọc dữ liệu tải về.

### 8.2 Tải dữ liệu và model (một lần, ~1,9 GB, thời gian tùy tốc độ mạng)

```powershell
python -I -X utf8 scripts\tai_ve.py                  # tất cả
python -I -X utf8 scripts\tai_ve.py --chi datasets   # chỉ dữ liệu
python -I -X utf8 scripts\tai_ve.py --ten batfish_configs   # một nguồn
```

Kiểm tra `data\MANIFEST_TAI_VE.json`: mục nào `"trang_thai": "OK"` là đã tải xong.

### 8.3 Dựng dữ liệu

```powershell
# Giai đoạn 1 (~2 phút)
python -I -X utf8 code\build_aux.py --prowl 20000 --issue 20000

# Benchmark: cỡ vừa cho thí nghiệm hằng tuần, nhãn v2
python -I -X utf8 code\build_public_bench.py --n 3000 --nhan-v2 --out data\processed\pub_v2
# (tuỳ chọn) bản nhãn v1 để so sánh
python -I -X utf8 code\build_public_bench.py --n 3000 --out data\processed\pub_v1
```

Sau khi dựng, xem `data\processed\pub_v2\stats.json` (số TP/FP, luật khớp theo nhãn) và thư mục `examples\` (vài incident mẫu để đọc bằng mắt).

### 8.4 Huấn luyện và đánh giá

```powershell
# Giai đoạn 1 (~5 phút / 300 bước)
python -X utf8 code\train.py --train data\processed\aux_gd1\train.jsonl --val data\processed\aux_gd1\val.jsonl --out runs\stage1_aux --epochs 1 --bs 16 --accum 1 --k 1 --limit-val 2000 --max-steps 300

# Giai đoạn 2
python -X utf8 code\train.py --train data\processed\pub_v2\train.jsonl --val data\processed\pub_v2\val.jsonl --init runs\stage1_aux\best --out runs\stage2_v2 --epochs 2 --bs 8 --accum 2 --eval-every 200

# Đánh giá với 3 baseline
python -X utf8 code\evaluate.py --ckpt runs\stage2_v2\best --train data\processed\pub_v2\train.jsonl --val data\processed\pub_v2\val.jsonl --test data\processed\pub_v2\test.jsonl --out runs\stage2_v2\danh_gia
```

Kết quả nằm ở `runs\stage2_v2\danh_gia\BANG_KET_QUA.md` (bảng so sánh) và `ket_qua.json` (có danh sách TP bị sót). Log huấn luyện phải có dòng `[i] vá trọng số encoder ...`; nếu không có mà lại báo thiếu tham số thì dừng lại kiểm tra (xem bài học 1, mục 10.2).

**Đổi backbone:** thêm `--encoder models\mmBERT-small` (đa ngữ, chậm hơn 3–4 lần) hoặc `--encoder models\prowl-secret-encoder`.

### 8.5 Mẹo khi chạy trên CPU

- Đóng trình duyệt và ứng dụng nặng trước khi huấn luyện, vì RAM là giới hạn chính.
- Muốn batch hiệu dụng lớn hơn thì tăng `--accum` thay vì `--bs`; đặt `--threads` bằng số nhân thật.
- Thử code với `--n 600` trước, chạy thật với `--n 3000`.
- Mỗi lần chạy ghi vào một thư mục `runs\<tên>` riêng để không ghi đè kết quả cũ.

---

## 9. Nhật ký tiến độ

**Tuần 1: Xác định đề tài.** Chốt bài toán phân loại TP/FP cho cảnh báo DLP dựa trên regex; xác định 4 câu hỏi nghiên cứu (mục 12).

**Tuần 2 (16–22/11/2026): Dựng toàn bộ pipeline, chạy thử end-to-end trên dữ liệu công khai.** tải 14 nguồn dữ liệu và 6 model; dựng benchmark và dữ liệu giai đoạn 1; cài đặt HybridMIL cùng pipeline huấn luyện, đánh giá và chấm shadow; huấn luyện giai đoạn 1 và 2; phát hiện và sửa 2 lỗi.

**Tuần 3 (23–29/11/2026): Sửa quy tắc gán nhãn benchmark.** Phát hiện một số đoạn cấu hình rất ngắn, chỉ có dòng đầu cấu hình, bị gán TP và kéo ngưỡng xuống. Thêm quy tắc nhãn v2 (`la_tp_that`, cờ `--nhan-v2`).

**Tuần 4 (30/11–06/12/2026): Chuyển toàn bộ pipeline sang dữ liệu và luật công khai.**
- Thêm bộ 25 regex công khai (mục 4), dùng mặc định; có thể trỏ bộ luật khác qua `NEXUS_REGEX`.
- Bộ sinh dữ liệu: dùng tên thiết bị chung chung và **bảng kê thiết bị** (hostname, IP quản lý RFC 1918, tài khoản, mật khẩu).
- Chạy thử benchmark 600 incident bằng bộ luật mới: mọi luật đều hoạt động và khớp ở cả TP lẫn FP.
- Đưa code và tài liệu lên GitHub.

**03/12/2026 – Máy mới: cài môi trường, chạy thử và đo mốc A1.**
- Cài `.venv` với torch 2.14.1+cu130 (GPU RTX 5060 Ti). `chay_tat_ca.py --nhanh` chạy hết 6 bước, tải 4,37 GB dữ liệu và model công khai (23/23 nguồn OK).
- Sửa lỗi chạy thử: API GitHub hết lượt (HTTP 403) làm hỏng bước tải batfish; nay tự chuyển sang `git sparse clone` (1.743 file, giống bản dùng API).
- **A1:** chạy `--day-du` lần đầu, không lỗi, mất 23,5 phút trên GPU. Kết quả ở mục 10.1: DL đạt PR-AUC 0,987 và giảm 92,5% FP nhưng sót 1 TP (nhãn của TP này đáng ngờ, xem C5).
- Sửa lỗi chạy thử: transformers 5.25 tự tải "hub kernel" từ Hugging Face mỗi lần gọi `model.train()`, và bị lỗi HTTP 429 khi chạy hai thí nghiệm song song. Đã tắt (`USE_HUB_KERNELS=NO`). Không có mã kernel nào đã được tải về; tắt xong, giai đoạn 2 nhanh gấp đôi (0,2 giây/bước) với cùng giá trị loss.
- **B1:** thêm 2 loại FP khó từ tài liệu thật, sau cờ `--fp-y-dinh`, `--fp-cfg-ngan`: ý định→cấu hình (telecom) và đoạn cấu hình công khai ngắn không có bí mật. B2 (TF-IDF) giảm từ PR-AUC 0,998 xuống 0,980 (mục 10.1). `chay_tat_ca.py` có thêm `--ten` để mỗi thí nghiệm dùng thư mục benchmark/run riêng.
- **B2:** thêm 6 nguồn cấu hình đa hãng công khai (Apache-2.0/MIT/BSD-3), sau cờ `--cfg-da-hang`. Số file cấu hình có khớp luật tăng từ 1.597 lên 1.849 (+16%), có thống kê theo hãng (`thong_ke_hang.json`). Huawei thật tăng từ 0 lên 22 file. Fortinet/MikroTik có file nhưng bộ luật không bắt được.
- **B3:** thêm "vỏ" từ SWE-agent-trajectories (CC BY 4.0) và payload `llm_api` dài 20–400 KB (ghép nhiều lượt/nhiều session), sau cờ `--vo-dai`. Độ dài payload trung vị tăng từ 1.371 lên 4.299 ký tự (riêng `llm_api`: 5,3 KB → 93 KB). DL không sót TP nào trên test B3 và cả trên test mốc A1 (mục 10.1).
- **B4, B5:** chưa làm. B4 cần người dùng đồng ý chạy script tải của CredData, hoặc có tài khoản BigQuery cho SecretBench; B5 không rõ license.
- **Phần 4:** thêm cờ `--prowl/--issue/--buoc-gd1`; chạy giai đoạn 1 với toàn bộ Prowl (484.906 mẫu train, 20.000 bước, 59 phút). Trên cùng test với A1: DL PR-AUC 0,994, giảm 96,8% FP nhưng sót 3 TP, nên không giữ làm mặc định.
- **C1 (DAPT):** MLM 2.000 bước trên 20 nghìn đoạn văn bản công khai không nhãn (chỉ split train). DL PR-AUC 0,991 nhưng sót 1 TP, giảm 57,8% FP, nên không giữ.
- **C2 (RQ4):** so sánh 5 backbone trên GPU. mmBERT-base tốt nhất (PR-AUC 0,997, giảm 98,2% FP) nhưng mọi backbone đều sót ít nhất 1 TP, và đều sót cùng TP có nhãn đáng ngờ.
- **C3:** thêm phương pháp kết hợp DL + TF-IDF vào `evaluate.py` (cờ `--ket-hop`). Trung bình xác suất cho 0 TP sót, giảm 93,2% FP trên test mốc, nên giữ.
- **C4:** khai thác 2.000 FP khó từ một kho FP mới (chỉ nguồn split train) rồi huấn luyện lại. PR-AUC 0,993 nhưng sót 1 TP, giảm 44,9% FP, nên không giữ.
- **C5:** kiểm tra nhãn phát hiện lỗi cắt cửa sổ (bằng chứng ở mép cửa sổ nhiễu bị bỏ qua) và hai kiểu nhãn sai. Thêm `--cua-so-v2` (giữ) và `--nhan-v3` (giữ cờ, không khuyên dùng). Cửa sổ v2 + C3: **0 TP sót ở cả 3 seed, giảm khoảng 99% FP**, là cấu hình tốt nhất hiện có.
- **C6:** temperature scaling (T ≈ 0,72–0,79) giảm ECE trên test khoảng 2–5 lần. Qua 3 seed của cấu hình mốc, mức giảm FP là 83,5 ± 7,9%: kết quả một lần chạy có nhiễu lớn.
- **C7:** topology LabD chưa thấy: 0/18 TP sót. Khi giữ riêng Juniper cho test (`--giu-rieng-hang juniper`), DL sót 7/334 TP Juniper, còn TF-IDF không sót TP nào. DL tổng quát hoá sang hãng mới kém hơn TF-IDF.
- **C8:** xuất ONNX (lệch điểm tối đa 2,7e-6). Đầu-cuối trên CPU 4 luồng: trung bình 105 ms, p95 229 ms mỗi incident. ONNX và INT8 không nhanh hơn PyTorch trên CPU này; INT8 làm lệch điểm nên không dùng.

**04/12/2026 – Nước rút đến hạn 17/12 (`NUOC_RUT_17_12.md`).**
- **N1 (nhãn v4):** thêm cờ `--nhan-v4`. Đoạn cấu hình công khai không có giá trị bí mật chỉ là TP khi dài ≥ 10 dòng **và** có định danh hạ tầng thật (IP RFC 1918, hoặc hostname/neighbor không phải tên mẫu). Cờ chỉ đổi nhãn, không đổi incident: 249 TP thành FP (train 185 / val 31 / test 33). 246 trong số đó là file test parser batfish, kể cả `pub-001089` và `pub-005176`. Xem bằng mắt 20 mẫu ngẫu nhiên: cả 20 đều đúng định nghĩa.
- **N2 (kết quả chính thức, 5 seed):** cửa sổ v2, ettin-encoder-32m, giai đoạn 1 mốc, seed 2026/1/2/3/4, trên 2 benchmark. Kết quả:
  - *Nhãn v4:* DL đơn lẻ không sót TP nào ở cả 5 seed, giảm FP 97,5 ± 1,5%; TF-IDF chỉ giảm 75,6%. DL + TF-IDF kém DL (91,7 ± 6,6%, sót 1 TP ở seed 1).
  - *Nhãn v2:* ngược lại, DL + TF-IDF tốt nhất (96,7 ± 4,7%, 0 sót), DL đơn lẻ 70,5 ± 12,4%.
  - Script mới: `code/bang_nhieu_seed.py`. Chạy song song 4 thí nghiệm trên GPU (khoảng 12–15 phút mỗi run).
- **N3 (ablation RQ3, nhãn v4, 3 seed mỗi cấu hình):** 15 run. Chỉ cấu hình chính thức và bản bỏ đặc trưng host giữ 0 TP sót ở cả 3 seed (giảm FP 98,2 ± 0,6% và 98,3 ± 0,4%). Tổng TP sót trên 3 seed: bỏ vector luật 3, chỉ attention 3, BCE 1, bỏ giai đoạn 1 là 5. Mọi TP bị sót đều là file test batfish vẫn là TP theo v4. Đặc trưng host không đóng góp đo được.
- **N4 (đường recall – giảm FP, seed 2026):** thêm `code/duong_recall.py` và hình `docs/hinh/duong_recall_giam_fp.png`. Ở recall 100%, DL giảm 98,6% FP, TF-IDF 75,6%. Nới xuống recall mục tiêu 99% (sót 1/211 TP) thì TF-IDF lên 97,9%, DL 98,9%. Khoảng cách giữa DL và TF-IDF chủ yếu nằm ở vài TP khó cuối cùng.
- **N5 (tổng quát hoá sang hãng chưa thấy, Juniper chỉ có ở test, 3 seed):** cửa sổ v2 giảm số TP Juniper DL bỏ sót (C7 cũ: 7/334; nhãn v2 + cửa sổ v2: 0/0/5; nhãn v4 + cửa sổ v2: 0/0/0 trên 308). Nhưng trên nhãn v4, giảm FP của DL rất bất ổn (96,7 / 22,1 / 82,6%). TF-IDF ổn định nhất (0 sót, 97,6%). DL + TF-IDF sót đúng 1 TP Juniper ở cả 3 seed (98,5–98,9%). Thêm cờ `--them-tfidf` cho `code/tong_quat_hoa.py`.
- **N6 (mmBERT-base, nhãn v4, cửa sổ v2, seed 2026):** 0 TP sót, giảm FP 94,6% (PR-AUC 0,9967), thấp hơn ettin-32m cùng seed (98,6%, PR-AUC 0,9984). Huấn luyện giai đoạn 2 mất 102 phút; model 1,23 GB. Backbone lớn không tốt hơn khi cửa sổ và nhãn đã đúng.
- **N7 (demo chế độ shadow):** `docs/demo_shadow.md`. `predict.py --kem-doan` trên test nhãn v4 với model N2 seed 2026: giữ 236 alert (12,1%), giữ 211/211 TP, lọc 1.711/1.736 FP (98,6%), khớp `evaluate.py`. Có 10 dòng mẫu kèm đoạn đã che và cửa sổ quyết định. Độ trễ CPU lấy từ C8.
- **N8 (nháp báo cáo cuối kỳ):** `BAO_CAO_CUOI_KY.md`, 9 mục theo `NUOC_RUT_17_12.md`. Mọi số lấy từ `ket_qua.json` hoặc mục 10. Còn để trống: họ tên, mã sinh viên, lớp, giảng viên hướng dẫn.

**Tuần 5 (07–13/12/2026): Hoàn thiện kết quả trước khi nộp (`HOAN_THIEN_12_12.md`).** Kết quả chi tiết ở mục 10.1, phần H.
- **H1 (kiểm tra trên cách chia mới, quan trọng nhất):** dựng 3 cách chia mới (`--muoi-chia chia1/2/3`) × 2 quy tắc nhãn, mỗi benchmark 3 seed (18 run, hàng đợi GPU mới `code/hang_doi_gpu.py`, tổng hợp bằng `code/bang_chia_lai.py`). **Kết quả chính không giữ được.** Nhãn v4: DL sót TP ở 8/9 run (1–7 TP mỗi run, 12 TP khác nhau), giảm FP 97,5 ± 2,7%; TF-IDF sót ở 2/3 cách chia và giảm 97,8%, nên DL không còn hơn TF-IDF ở recall 100%. 11/12 TP bị sót là file test batfish mà v4 vẫn giữ là TP vì có IP RFC 1918. Nhãn v2: DL và DL + TF-IDF sót đúng 1 TP ở chia1 (bảng kê thiết bị mà không luật nào khớp, nên không nằm trong cửa sổ nào); giảm FP của mọi phương pháp dao động rất mạnh theo cách chia (TF-IDF 49–97%). Kết luận RQ4 phải sửa.
- **H2 (khoảng tin cậy bootstrap):** thêm `code/khoang_tin_cay.py`: bootstrap 2.000 lần trên incident test, ngưỡng giữ cố định theo val. Điểm tính lại khớp `ket_qua.json` ở cả 10 run N2. Nhãn v4: DL hơn TF-IDF **+21,9 điểm giảm FP (KTC 95%: +20,0 đến +23,8)**. Nhãn v2: DL kém TF-IDF −20,9 điểm (−22,9 đến −19,0), DL + TF-IDF hơn TF-IDF +5,4 điểm (+4,2 đến +6,6).
- **H9 (baseline CredSweeper, B3):** thêm `code/baseline_credsweeper.py`. CredSweeper (MIT, model ML ONNX) chỉ phát hiện được gì đó ở 45,5% TP nhãn v4, nên ở recall 100% không lọc được FP nào (giảm FP 0%, PR-AUC 0,186). Công cụ viết cho mã nguồn, không bao phủ cú pháp cấu hình thiết bị mạng.
- **H10 (baseline LLM zero-shot, B4; RQ2 một phần):** thêm `code/baseline_llm.py`, Qwen2.5-7B-Instruct (Apache-2.0) 4-bit. Ở recall 100% trên val: sót 1 TP test, giảm FP 9,8%, PR-AUC 0,488; chậm hơn HybridMIL nhiều lần. κ giữa LLM và nhãn quy tắc v4 là 0,156. Xem 20 ca bất đồng: quy tắc đúng 14; 6 ca đáng ngờ đều là file test batfish có IP nội bộ mà v4 vẫn coi là TP. Ghi lại sự cố: lần chạy thử đầu tiên `transformers` tự tải một hub kernel; đã xoá và tắt. Đo lại thời gian khi GPU rảnh: 351 ms trung bình (p95 742 ms) mỗi incident trên GPU, so với 97 ms của HybridMIL trên CPU.
- **H3 (hãng chưa thấy thứ hai, thêm seed Juniper):** Juniper đủ 5 seed: DL giảm FP 78,9 ± 32,3% (22,1–98,4%), sót 1 TP Juniper ở seed 3; TF-IDF 0 sót, 97,6%. Hãng thứ hai là Huawei (329 TP trong test, 323 do bộ sinh): DL không sót TP Huawei nào, giảm FP 97,5 ± 2,1%, nhưng sót 3 và 1 TP batfish của hãng khác ở seed 1 và 2; TF-IDF 0 sót, 96,4%; DL + TF-IDF 0 sót, 97,5 ± 1,1%. Trên Huawei, DL không bất ổn như trên Juniper, nhưng thiết lập Huawei dễ hơn nhiều.
- **H4 (payload dài và độ trễ):** benchmark `--vo-dai` (payload trung vị 4.298 ký tự, tối đa 404 KB), 3 seed: DL giảm FP 93,3 ± 2,9% nhưng sót 1 TP batfish ở cả 3 seed; TF-IDF 0 sót, 77,8%; DL + TF-IDF 0 sót, 86,4 ± 7,9%. Phát hiện benchmark chỉ lưu 12.000 ký tự đầu của payload; thêm cờ `--giu-toan-van` (0 incident khác ngoài trường `text`) để đo độ trễ trên toàn văn. Checkpoint chính thức N2, CPU 4 luồng: đầu-cuối 96,6 ms (benchmark chính) và 230,9 ms trung bình (payload dài), riêng payload > 100 KB là 618 ms (p95 955 ms).
- **H11 (giai đoạn 1 với Samsung CredData):** đọc kỹ script tải (chỉ `git fetch` repo công khai), chạy trong `data/raw/creddata`; script gốc hỏng trên Windows (đường dẫn dài, tên file có `<>`), nên viết `code/creddata_doc.py` đọc file qua `git cat-file`. Thu được 54.795 dòng nhãn người (325/337 repo). Thêm cờ `build_aux.py --creddata` (chia theo repo). Giai đoạn 2, 3 seed: sót 1 TP ở seed 2, giảm FP 97,6 ± 1,4% so với N2 98,2 ± 0,6% → **đã thử, không giữ**.
- **H5 (mmBERT-base thêm 2 seed):** chạy seed 1 và 2 với cấu hình N6. Cả 3 seed đều 0 TP sót, giảm FP 95,9 ± 1,7%, thấp hơn ettin-32m ở từng seed (98,2 ± 0,6%; trung bình −2,3 điểm). DL + TF-IDF với mmBERT: 0 sót cả 3 seed, 95,0 ± 1,6%. Giữ ettin-encoder-32m làm backbone chính. Hai run mmBERT chạy song song tràn bộ nhớ GPU nên phải chạy lần lượt.
- **H6 (hình):** thêm `code/ve_hinh.py` (chỉ đọc `ket_qua.json`/`bang.json`, không chạy lại model), vẽ 6 hình vào `docs/hinh/`: `ket_qua_chinh.png` (kèm B3, B4), `ablation.png`, `cua_so_v2.png`, `tong_quat_hoa.png` (Juniper 5 seed + Huawei 3 seed), `chia_lai.png` (H1), `kien_truc.png`. Mỗi hình 36–85 KB, dpi 150, chữ tiếng Việt; đã mở từng hình xem lại và sửa chỗ chữ chồng nhau.
- **H12 (gói tái lập):** thêm `code/tai_lap_bang_chinh.py` (in toàn bộ lệnh dựng benchmark, huấn luyện, đánh giá cho mọi bảng, kèm bảng seed → thư mục run; không chạy gì), `docs/moi_truong.md` (phần cứng, phiên bản Python/torch/transformers…), và 3 phụ lục cho báo cáo cuối kỳ (siêu tham số, lệnh tái lập, prompt LLM; nằm trong commit H7).
- **H7 (cập nhật báo cáo cuối kỳ):** sửa `BAO_CAO_CUOI_KY.md` cho khớp mọi số mới: thêm tóm tắt; Bảng 1–2 thêm B3 CredSweeper, B4 LLM và khoảng tin cậy bootstrap; mục 4.1 mới (Bảng 1b, kết quả chính không giữ được trên cách chia mới); 5.3 mmBERT-base 3 seed; 5.4 thêm Juniper seed 3, 4 và Huawei; 5.5 CredData; 5.6 độ trễ và payload dài; viết lại RQ1–RQ4, hạn chế và hướng phát triển; chèn 6 hình; thêm 3 phụ lục (siêu tham số, lệnh tái lập, prompt LLM). Đo lại thời gian LLM khi GPU rảnh (200 incident test): 351 ms trung bình mỗi incident trên GPU.

**Tuần 5, phần 2 (07–13/12/2026): Chốt kết quả trên tập test giữ kín (`CHOT_KET_QUA_13_12.md`).** Kết quả chi tiết ở mục 10.1, phần K.
- **K0 (quy trình viết trước):** `docs/quy_trinh_chot.md`, commit và push lúc 10:44 ngày 07/12 trước mọi thí nghiệm: tập dev/giữ kín, 12 phương pháp ứng viên, luật chọn, định nghĩa nhãn v5, các số sẽ báo, cam kết chạy K4 một lần.
- **K1 (3 tập giữ kín):** dựng `k1_v4_chia{4,5,6}` (test 2.033 / 1.559 / 2.062 incident). Chỉ ghi kích thước và số nhóm nguồn chung; không xem nhãn test. Không có rò rỉ nhóm nguồn train/val ↔ test.
- **K2 (ensemble, lưới an toàn, lề ngưỡng; 4 tập dev nhãn v4):** thêm `code/ket_hop_nang_cao.py` (chấm lại val/test, khớp `ket_qua.json` ở 14/14 run). Ensemble 3 seed giảm dao động (cách chia cũ: 98,2 ± 0,3% so với 97,5 ± 1,5%) nhưng vẫn sót 8 TP trên 4 tập; HOAC(DL_ens, TF-IDF) sót 2, giảm FP 92,0%. Chỉ lề α = 0,1 cho 0 sót trên cả 4 tập, nhưng giảm FP chỉ 68,8% (chia1: 17,7%). Theo luật K0, phương pháp được chọn là **`DL_ens@le0.1`**; hình `docs/hinh/an_toan_nguong.png`.
- **K3 (nhãn v5 theo nguồn):** thêm cờ `--nhan-v5` (v4 + file kiểm thử batfish không có bí mật là FP). Bản v4 dựng lại giống hệt từng byte; v5 chỉ đổi 44–50 TP → FP mỗi benchmark, 20/20 mẫu xem bằng mắt đúng định nghĩa. 12 run trên 4 tập dev: mọi phương pháp giảm FP 97–99,6%, nhưng vẫn không phương pháp nào 0 sót trên cả 4 tập (nhỏ nhất 2 TP, `DL_ens@le0.1`, 97,3%). Luật K0 chọn **`DL_ens@le0.1`** cho v5. Dựng thêm `k1_v5_chia{4,5,6}` (cùng incident với bản v4, chỉ kiểm tra nội dung, không xem nhãn test).
- **K4 (tập giữ kín, chạy một lần):** 18 run (9 v4, 9 v5) xong không lỗi, không chạy lại; điểm khớp 54/54. Phương pháp đăng ký trước `DL_ens@le0.1` **0 TP sót ở cả 3 cách chia nhưng giảm FP chỉ 32,9%** (0,0 / 97,8 / 0,9%) so với TF-IDF 94,5% (hiệu gộp −61,6 điểm, KTC 95% [−62,3; −61,0]); v5: 72,1% so với 95,8%. Kết quả xấu, báo đúng như đo. Nguyên nhân: lề nhân trên thang xác suất phụ thuộc một TP val điểm thấp. Thêm cờ `--da-dang-ky` vào `ket_hop_nang_cao.py tinh` để bảng đánh dấu phương pháp đăng ký trước và ghi bảng K4 (`BANG_K4.md`); số liệu không đổi.
- **K5 (báo cáo cuối kỳ theo kết quả chốt):** `BAO_CAO_CUOI_KY.md` sắp lại: mục 4 = tập test giữ kín (Bảng K4a nhãn v4, K4b nhãn v5, bootstrap, link commit K0); Bảng 1–2 thành "cách chia gốc (giai đoạn phát triển)" (4.1), Bảng 1b thành "tập dev" (4.2), thêm 4.3 chọn phương pháp trên dev (Bảng K2). Viết lại Tóm tắt, Đóng góp, RQ3, RQ4, Hạn chế, Hướng phát triển; thêm mục 7 "Bài học phương pháp"; thêm nhãn v5 vào bảng quy tắc nhãn và lệnh tái lập K4 vào phụ lục. `code/ve_hinh.py`: `ket_qua_chinh.png` vẽ từ K4, hình cũ đổi tên `ket_qua_chia_goc.png`, `an_toan_nguong.png` / `an_toan_nguong_v5.png` thành hai panel tập dev | tập giữ kín.
- **K6 (tóm tắt cho slide):** `docs/tom_tat_slide.md`: 14 ý chính kèm số (kết quả chính là K4), danh sách 9 hình nên dùng, 5 câu hỏi phản biện khó nhất kèm câu trả lời dựa trên số liệu.

**Tuần 5, phần 3 (09–12/12/2026): Vòng 2 (`VONG2_11_12.md`): vì sao "0 TP sót" không đảm bảo được, và tập giữ kín mới chia7–9.** Kết quả chi tiết ở mục 10.1, phần V.
- **V0 (quy trình vòng 2 viết trước):** `docs/quy_trinh_vong2.md`, commit và push ngày 09/12 trước mọi thí nghiệm vòng 2: tập chọn (cũ, chia1–6) và tập giữ kín mới (chia7–9, tên `vong2_…`), 12 phương pháp như vòng 1, luật chọn mới có mức sàn F_min ≥ 80%, đoạn minh bạch về người viết luật (đã xem kết quả 7 tập chọn), cam kết V4 chạy một lần. Ngoại lệ duy nhất với chia7–9 trước V4: được đếm số TP val/test.
- **V1 (kiểm chứng conformal trên 7 tập chọn, không huấn luyện):** thêm `code/conformal.py` (đọc điểm đã lưu ở `runs/k2_diem/`). Công thức E[K] = m/(n+1), P(K=0) = n/(n+m) đúng khi kiểm bằng mô phỏng thứ hạng và hoán vị theo từng TP (Σ 7,19 so với 7,20). Nhãn v4: TF-IDF sót 6 TP so với kỳ vọng 7,2 (khớp); các phương pháp DL sót 12–15 (1,7–2,1 lần); `DL_ens` 0/7 tập 0 sót (p = 0,008). Nhãn v5: TF-IDF **cũng vượt** (14 so với 7,2; p = 0,07), DL 11–12,3. Hoán vị theo nhóm nguồn nâng kỳ vọng lên 8,6–9,9. 81–95% lượt TP sót là file kiểm thử batfish (chỉ 9–11% TP test; sửa ở V6, trước đó ghi nhầm 87–100%). Dự đoán "TF-IDF khớp, DL vượt do chọn checkpoint" chỉ đúng với v4. Recall 99% với độ tin cậy 0,9 không bảo đảm được ở 3/7 (v4) và 5/7 (v5) tập; recall 98% cho phép 1 TP val dưới ngưỡng. Hình `docs/hinh/conformal.png`.
- **V2 (dựng chia7–9 và chọn phương pháp vòng 2):** thêm chốt chặn `--giu-kin-vong2` (thử trước khi dựng: chặn đúng, trước khi nạp model hay đọc file) và lệnh `ket_hop_nang_cao.py chon2`. Dựng `vong2_{v4,v5}_chia{7,8,9}` (test 1.886 / 1.859 / 1.684 incident; 0 file cấu hình rò rỉ train/val ↔ test). Luật vòng 2 chọn **`DL_ens+TFIDF`** cho v4 (S 12, F 98,2%, F_min 96,9%; TF-IDF và mọi HOẶC bị loại vì 75,6% ở cách chia cũ) và **`DL_ens@le0.5`** cho v5 (S 5, F 98,2%), khớp dự kiến. Hình `docs/hinh/chon_vong2.png`, `chon_vong2_v5.png`.
- **V3 (dự đoán đăng ký trước):** `code/du_doan_vong2.py`, ghi vào mục 6 của `docs/quy_trinh_vong2.md` và commit trước khi huấn luyện run nào trên chia7–9. Với n ≈ 260–320, m ≈ 250–320: tổng TP sót kỳ vọng trên 3 tập ≈ 3 (khoảng 90%: 0–8), P(0 sót cả 3 tập) ≈ 0,13. TF-IDF dự đoán khớp công thức; DL dự đoán vượt (×1,5–2,1 theo V1). Giảm FP dự đoán: v4 `DL_ens+TFIDF` 98,2% (96,9–99,3%), v5 `DL_ens@le0.5` 98,1% (93,1–99,7%).
- **V4 (đánh giá một lần trên chia7–9):** 18 run (cấu hình chính thức, 09/12 08:25–09:35, 18/18 rc = 0), chấm một lần bằng `cham --giu-kin-vong2` (mọi dòng [ok]), `tinh --da-dang-ky`, bootstrap 2.000 lần. **Nhãn v4, `DL_ens+TFIDF`:** sót 1 TP (chia7), giảm FP 92,9% (98,1 / 84,1 / 96,6), thấp hơn dự đoán 98,2% (96,9–99,3%) vì chia8 chỉ 84,1%; hơn TF-IDF +2,0 điểm (KTC 95% +1,6 – +2,5), TF-IDF cũng sót 1 TP. **Nhãn v5, `DL_ens@le0.5`:** sót 4 TP (3 / 1 / 0; dự đoán 1,4–2,1), giảm FP 87,4% (99,6 / 99,4 / 63,1), thấp hơn dự đoán 98,1% và **kém TF-IDF** −10,1 điểm (KTC −10,9 – −9,2); TF-IDF sót 1 TP, giảm 97,5%. Mọi phương pháp ngưỡng "TP val thấp nhất" có tổng TP sót trong khoảng lý thuyết 0–8 (v4: 0–1,33; v5: 1–5,67). DL vượt E[K] ở v5 (cả 4) nhưng **không** ở v4 (0/4). 12/13 TP sót (mọi phương pháp, mọi seed) là file kiểm thử batfish, 1 là LabD. Dự đoán giảm FP sai ở cả hai nhãn: khoảng của 7 tập chọn hẹp hơn biến động thật, vì một TP val điểm thấp kéo ngưỡng xuống.
- **V5 (tổng hợp hai vòng, chỉ mô tả):** gộp 6 tập giữ kín chia4–9 (18 run mỗi nhãn) bằng `tinh` và `code/hai_vong.py` → hình `docs/hinh/hai_vong.png`. Đường biên an toàn – giảm FP: v4 `HOAC(DL_ens,TFIDF)` (0 sót, 88,4%) → `TFIDF` (3, 92,7%) → `DL_ens+TFIDF` (4, 95,5%); v5 `HOAC(DL_ens@le0.1,TFIDF)` (1, 68,0%) → `HOAC(DL_ens@le0.5,TFIDF)` (2, 90,1%) → `HOAC(DL_ens,TFIDF)` (3, 94,0%) → `DL_ens+TFIDF` (8, 98,3%). Phương pháp chọn ở vòng 2 nằm trên đường biên ở v4 nhưng không ở v5; phương pháp chọn ở vòng 1 (`DL_ens@le0.1`) chỉ giảm 18,3% (v4) / 69,1% (v5). Cập nhật bảng conformal của V1 lên 10 tập (`conformal.py --vong2`, hình `docs/hinh/conformal_10_tap.png`): TF-IDF sót 7 (v4) / 15 (v5) so với E 10,2; các phương pháp DL 13–18 (×1,3–1,8). Ngưỡng recall 98% có bảo đảm đỡ được đúng các tập làm hỏng dự đoán giảm FP ở V4 (v4 chia8 `DL_ens+TFIDF` 84,1% → 97,8%; v5 chia9 `DL_ens` 82,6% → 92,8%).
- **V6 (báo cáo và slide theo vòng 2):** `BAO_CAO_CUOI_KY.md`: mục 4 tách thành 4a (vòng 1, giữ nguyên số) và 4b (vòng 2: lý do sửa luật, đoạn minh bạch, Bảng V4 12 phương pháp, bootstrap, bảng dự đoán so với đo được, tổng hợp 6 tập và hình `hai_vong.png`); mục mới **5.0 "Vì sao 0 TP sót không đảm bảo được"** (lý thuyết, ví dụ bằng số n = 269, m = 324, giả định và ngoại lệ, kiểm chứng, bảng 10 tập, hình `conformal_10_tap.png`, ngưỡng recall 98% có bảo đảm); viết lại Tóm tắt, Đóng góp (đóng góp chính mới: giới hạn của ràng buộc 0 TP sót), RQ3, RQ4, Bài học (thêm: luật một tiêu chí chọn phương pháp suy biến nên cần mức sàn; tính trước n/(n+m); giá trị của dự đoán viết trước), Hạn chế, Hướng phát triển; thêm tài liệu [21] Angelopoulos & Bates, [22] Vovk, Gammerman & Shafer; phụ lục A, B có vòng 2. `docs/tom_tat_slide.md`: 18 ý, bảng hình, 5 câu hỏi phản biện mới. Sửa một ghi nhầm ở V1: tỉ lệ lượt TP sót là file kiểm thử batfish là 81–95% (7 tập chọn), không phải 87–100%.

---

## 10. Kết quả hiện có và bài học

### 10.1 Kết quả

#### A1. Mốc so sánh (`--day-du`)

- **Ngày chạy:** 03/12/2026, trên máy mới. **Lệnh:** `python chay_tat_ca.py --day-du --bo-qua-tai`.
- **Phần cứng:** GPU NVIDIA RTX 5060 Ti 16 GB (torch 2.14.1+cu130), CPU Xeon E5-2686 v4 (18 nhân/36 luồng), RAM 128 GB.
- **Thời gian:** 23,5 phút cho cả 5 bước sau khi đã tải (dữ liệu giai đoạn 1: 0,4 phút; benchmark: 2,0 phút; giai đoạn 1: 4,6 phút, 0,11 giây/bước; giai đoạn 2: 15,1 phút, khoảng 0,5 giây/bước kể cả đánh giá val; đánh giá: 1,2 phút).
- **Cấu hình:** benchmark `pub_v2_n12000` (nhãn v2, seed 2026): train 8.489 (TP 1.557) / val 1.564 (TP 252) / test 1.947 (TP 244). Giai đoạn 1: `aux_gd1_daydu`, 2.000 bước. Giai đoạn 2: 3 epoch (1.593 bước), backbone ettin-encoder-32m. Checkpoint tốt nhất theo PR-AUC val là cuối epoch 1 (bước 531).
- **Kết quả trên test** (`runs/gd2_ettin-encoder-32m_v2_n12000/danh_gia/BANG_KET_QUA.md`):

| Phương pháp | PR-AUC | ROC-AUC | Recall test | TP sót | Giảm FP (%) | CI95 giảm FP | Giảm alert (%) | Precision @prev |
|---|---|---|---|---|---|---|---|---|
| B0 DLP mặc định (mọi incident đều báo) | 0.125 | 0.500 | 1.000 | 0 | 0.0 | - | 0.0 | 0.100 |
| B1 Hồi quy logistic trên vector luật | 0.957 | 0.988 | 1.000 | 0 | 1.5 | 1.0–2.1 | 1.3 | 0.101 |
| B2 TF-IDF ký tự + hồi quy logistic (ML cổ điển) | 0.998 | 1.000 | 0.996 | 1 | 92.7 | 91.5–93.9 | 81.2 | 0.603 |
| DL HybridMIL (ettin-encoder-32m) | 0.987 | 0.998 | 0.996 | 1 | 92.5 | 91.2–93.7 | 80.9 | 0.596 |

Ngưỡng của mỗi phương pháp = ngưỡng cao nhất giữ 100% TP trên VAL; số trên là kết quả TEST. Precision quy đổi về tỉ lệ TP giả định 10%.

**Nhận xét:**
- DL và B2 gần như ngang nhau, và **cả hai đều sót 1 TP** trên test, nên chưa đạt tiêu chí "giữ 100% TP".
- TP bị DL sót (`pub-001089`, điểm 0,018) là một file test parser của batfish: cấu hình Juniper dạng `set groups … interfaces <*>`, không có mật khẩu, IP là `1.1.1.1`. Nó được gán TP chỉ vì dài ≥10 dòng (quy tắc nhãn v2). Đoạn này được dán kèm mã nguồn nhiễu, nên cửa sổ duy nhất model thấy là đoạn mã nhiễu. Đây đúng là trường hợp ở bài học 3: cần xem lại nhãn ở mục C5 trước khi chốt ngưỡng.
- B1 (chỉ nhìn vector luật) gần như không giảm được FP khi bắt buộc giữ 100% TP, đúng như thiết kế benchmark: cùng một luật khớp ở cả TP lẫn FP.
- Trên val, PR-AUC dao động 0,986–0,997 giữa các lần đánh giá, nhưng mức giảm FP @recall 100% dao động mạnh (5–91%), vì ngưỡng do 1–2 TP điểm thấp nhất quyết định.

#### B1. FP khó từ tài liệu thật (`--fp-y-dinh 0.2 --fp-cfg-ngan 0.2`)

Hai loại FP mới, mỗi loại chiếm 20% số FP:
- `y_dinh_cau_hinh`: ticket/hội thoại "ý định mạng → cấu hình" lấy từ `telecom_intent_config` (ý định + JSON cấu hình 5G), kèm bản nháp cấu hình thiết bị ngắn (≤ 8 dòng). Bản nháp chỉ có dòng định danh (hostname/sysname/set version…) và tham số slice/QoS; không có mật khẩu, khoá, community hay IP nội bộ (IP lấy dải tài liệu RFC 5737).
- `cfg_ngan_khong_bi_mat`: đoạn 3–9 dòng cắt từ **cấu hình công khai thật** quanh một dòng định danh, không khớp luật nào khác. Theo quy tắc nhãn v2, đây là FP.
- Để từ vựng 5G/ticket không thành "lối tắt" gán nhãn, 20% TP cũng được bọc trong cùng khung ticket ("cấu hình đang chạy trước khi áp dụng").
- Mỗi mẫu telecom và mỗi file cấu hình chỉ thuộc một split.

Thử nhanh trên benchmark 3.000 incident: nếu chỉ thêm loại telecom, B2 (TF-IDF) vẫn đạt PR-AUC 1,000, vì từ vựng 5G chỉ xuất hiện ở FP. Phải thêm khung ticket cho TP và loại `cfg_ngan_khong_bi_mat` thì B2 mới giảm rõ.

Kết quả đầy đủ (12.000 incident, cùng seed và cùng checkpoint giai đoạn 1 với A1; `runs/gd2_ettin-encoder-32m_v2_n12000_b1`). Benchmark B1: train 8.549 (TP 1.470) / val 1.773 (TP 225) / test 1.678 (TP 266).

| Phương pháp | A1: PR-AUC | A1: TP sót | A1: giảm FP | B1: PR-AUC | B1: TP sót | B1: giảm FP |
|---|---|---|---|---|---|---|
| B1 vector luật | 0,957 | 0 | 1,5% | 0,833 | 1 | 24,3% |
| B2 TF-IDF | 0,998 | 1 | 92,7% | **0,980** | 3 | 82,5% |
| DL HybridMIL | 0,987 | 1 | 92,5% | 0,984 | 3 | 79,9% |

- **Tiêu chí "xong" đạt:** B2 không còn ~1,0 (0,998 → 0,980), giảm FP @recall 100% của B2 tụt 10 điểm.
- Trên benchmark B1, DL nhỉnh hơn B2 về PR-AUC (0,984 so với 0,980), nhưng cả hai vẫn sót 3 TP trên test.
- Cả 3 TP bị DL sót đều là file test parser của batfish có nhãn đáng ngờ, ví dụ `set snmp community COMMUNITY` (giá trị chỉ là chữ mẫu) hay `snmp-server community public`. Xem C5.
- Đánh giá chéo: model học trên B1, chấm trên val/test của **mốc A1**, cho PR-AUC 0,992 (A1: 0,987) và **0 TP sót**, nhưng chỉ giảm 17,4% FP, vì ngưỡng chọn trên val A1 bị TP điểm thấp nhất kéo xuống (`danh_gia_tren_moc/`).

#### B2. Cấu hình đa hãng thật (`--cfg-da-hang`)

Thêm 6 nguồn cấu hình từ test fixture và lab công khai, đều có license cho phép (bảng nguồn 15–20, mục 2.1). Script tải **chỉ giải nén file cấu hình**, không lấy `*.py`. Hãng được đoán theo đường dẫn rồi theo nội dung (hàm `hang_cua`, chỉ dùng để thống kê, ghi vào `thong_ke_hang.json`).

| | Mốc (A1) | B2 |
|---|---|---|
| File cấu hình (≥ 60 byte) | 1.922 | 2.360 |
| **File có khớp luật** | **1.597** | **1.849 (+16%)** |
| Huawei có khớp luật | 0 | 22 |
| Số hãng có file khớp luật | 11 (kể cả "khác") | 18 |
| Incident TP từ cấu hình công khai (12.000) | 580 | 646 |

File có khớp luật theo hãng (B2): juniper 558, cisco_ios 472, cisco_nxos 168, arista 149, cisco_xr 112, f5 78, cisco_asa 72, nokia 69 (mốc: 30), paloalto 47, cumulus 30, khác 30, huawei 22, vyos 14, hp 10, aruba 7, frr 5, adva 3, ruckus 3. File fortinet (67) và mikrotik (27) **không khớp luật nào**: bộ 25 luật chưa có cú pháp của hai hãng này.

Kết quả (12.000 incident, `runs/gd2_ettin-encoder-32m_v2_n12000_b2`). Benchmark B2: train 8.476 (TP 1.597) / val 1.604 (TP 245) / test 1.920 (TP 267).

| Phương pháp | PR-AUC | TP sót | Giảm FP (%) |
|---|---|---|---|
| B1 vector luật | 0,938 | 0 | 10,1 |
| B2 TF-IDF | 0,998 | 1 | 96,5 |
| DL HybridMIL | 0,993 | 2 | 84,8 |

- **Tiêu chí "xong":** số file có khớp luật tăng 16% (1.597 → 1.849), đã có thống kê theo hãng. Nguồn Huawei công khai có license rõ ràng vẫn rất ít: chỉ 22 file. Tìm trên GitHub, phần lớn repo lab Huawei (eNSP) không ghi license.
- Đánh giá chéo trên val/test của mốc A1: PR-AUC 0,989, sót 1 TP, giảm 54,6% FP.

#### B3. "Vỏ" payload dài và đa dạng (`--vo-dai`)

- Nguồn: `nebius/SWE-agent-trajectories` (CC BY 4.0). Lấy 2/12 file parquet (184 MB, 13.394 trajectory), nạp 3.000 trajectory. Script `tai_ve.py` để nguồn này ở nhóm `--chi mo_rong`, không tải mặc định.
- Bộ chuyển `load_swe_sessions()` đưa trajectory về định dạng Messages API, giữ nguyên system prompt dài của SWE-agent.
- Với cờ `--vo-dai`, payload `llm_api` mang lịch sử hội thoại dài 20–400 KB (log-đều): nếu một session chưa đủ dài thì **ghép thêm lượt** từ session khác cùng split, giống trợ lý AI gửi lại toàn bộ lịch sử ở mỗi lượt.

| Độ dài payload (ký tự, trước khi cắt để lưu) | Mốc (A1) | B3 |
|---|---|---|
| Trung vị, toàn benchmark | 1.371 | **4.299** (×3,1) |
| p90, toàn benchmark | 10.618 | 189.118 |
| Lớn nhất | 40.664 | 404.195 |
| Trung vị, carrier `llm_api` | 5.329 | **93.073** (×17) |

Kết quả (12.000 incident, `runs/gd2_ettin-encoder-32m_v2_n12000_b3`). Benchmark B3: train 8.451 (TP 1.520) / val 1.607 (TP 280) / test 1.942 (TP 307).

| Phương pháp | PR-AUC | TP sót | Giảm FP (%) |
|---|---|---|---|
| B1 vector luật | 0,930 | 0 | 17,4 |
| B2 TF-IDF | 0,999 | 0 | 97,1 |
| DL HybridMIL | 0,997 | **0** | 68,4 |

- **Tiêu chí "xong" đạt:** độ dài payload trung vị tăng 3,1 lần (riêng `llm_api` 17 lần).
- Cả B2 và DL đều không sót TP trên test B3, nhưng DL giảm FP kém B2 nhiều (68,4% so với 97,1%).
- Đánh giá chéo trên val/test của mốc A1: PR-AUC 0,994 (A1: 0,987), **0 TP sót**, giảm 75,3% FP. Học trên vỏ dài giúp DL không sót TP trên test mốc, nhưng mức giảm FP thấp hơn A1 (92,5%, khi A1 sót 1 TP).
- Hạn chế: chỉ carrier `llm_api` dài ra; web/chat/gateway vẫn ngắn. Benchmark lưu 12.000 ký tự đầu của payload, nhưng vector luật và cửa sổ đã tính trên toàn văn.

#### B4, B5. Chưa làm (cần người dùng quyết định)

- **B4:** Samsung CredData phải chạy script `download_data.py` của họ. Script này `git fetch` khoảng 300 repo ở commit cố định rồi tự che credential bằng `obfuscate_creds.py` (đã đọc, chưa chạy). Theo quy tắc, cần người dùng đồng ý trước khi chạy. SecretBench cần tài khoản Google BigQuery.
- **B5:** `nlile/misc-merged-claude-code-traces-v1` vẫn không ghi license (kiểm tra ngày 03/12/2026), nên bỏ qua.

#### Phần 4. Giai đoạn 1 lớn hơn (`--prowl 503027 --buoc-gd1 20000`)

- Dữ liệu giai đoạn 1 `aux_gd1_p503027_i100000`: train 484.906 mẫu (TP khoảng 166.502), gấp khoảng 4 lần bản `--day-du`. Giai đoạn 1 chạy 20.000 bước (320 nghìn mẫu được nhìn thấy), mất 59,1 phút trên GPU khi máy chạy song song việc khác.
- PR-AUC trên val của giai đoạn 1: 0,987 (bản mốc: 0,960). **Hai tập val này khác nhau** (val phụ thuộc số mẫu Prowl), nên không so trực tiếp.
- `chay_tat_ca.py` có thêm cờ tuỳ chọn `--prowl`, `--issue`, `--buoc-gd1`; mặc định giữ nguyên. Khi đổi giai đoạn 1, thư mục dữ liệu và thư mục run tự có hậu tố riêng (ví dụ `_p503027_i100000_s20000`), không dùng nhầm kết quả cũ.

| Cấu hình (DL, test) | PR-AUC | TP sót | Giảm FP (%) |
|---|---|---|---|
| A1: giai đoạn 1 mốc, benchmark 12.000 | 0,987 | 1 | 92,5 |
| Giai đoạn 1 lớn, benchmark 12.000 (cùng test với A1) | 0,994 | 3 | 96,8 |
| Giai đoạn 1 lớn, benchmark 30.000 (`--n 30000`, test 4.855 incident) | 0,994 | **0** | 44,7 |

- **Không giữ làm cấu hình mặc định:** trên cùng test với A1, PR-AUC và mức giảm FP tăng nhưng sót 3 TP. Cả 3 TP này đều thuộc nhóm có nhãn đáng ngờ hoặc bị mất bằng chứng do cách cắt cửa sổ (xem C5).
- Với benchmark 30.000, DL không sót TP nào nhưng ngưỡng val thấp nên chỉ giảm 44,7% FP. B2 trên cùng benchmark: PR-AUC 0,999, 0 sót, giảm 92,0% FP.

#### C. Hoàn thiện model

Các thí nghiệm dưới đây cùng benchmark `pub_v2_n12000` (cùng val/test với A1, trừ khi ghi khác), cùng checkpoint giai đoạn 1 và cùng seed 2026. Tiêu chí giữ: TP sót trên test bằng 0 và giảm FP tốt hơn mốc.

**C1. DAPT** (`code/dapt_du_lieu.py` → `code/dapt_mlm.py`):
- Văn bản không nhãn, **chỉ lấy phần thuộc split train**: 20.053 đoạn, gồm cửa sổ benchmark 12.814, cấu hình 3.044, session 3.950 và lệnh CLI 245.
- MLM 2.000 bước, batch 32, che 30%, trên GPU: loss 2,75 → khoảng 1,2–1,4. Sau đó huấn luyện lại giai đoạn 1–2 từ encoder đã DAPT (`models/ettin-encoder-32m-dapt`).

| DL trên test | PR-AUC | TP sót | Giảm FP (%) |
|---|---|---|---|
| A1 (không DAPT) | 0,987 | 1 | 92,5 |
| C1 (DAPT) | 0,991 | 1 | 57,8 |

- PR-AUC val của giai đoạn 1 gần như không đổi (0,960 → 0,962). **Không giữ:** vẫn sót 1 TP và giảm FP thấp hơn mốc, thấp hơn cả khoảng dao động giữa các seed ở C6 (77,6–92,5%).
- `dapt_mlm.py` nay chạy được trên GPU và có `--seed`. `chay_tat_ca.py` chấp nhận encoder tự huấn luyện trong `models/`: không cần có trong MANIFEST, chỉ cần có `.safetensors`.
- Hạn chế: lệnh CLI (multivendor_cli) không chia split, vì chúng cũng xuất hiện trong FP của cả train lẫn test.

**C2. So sánh backbone (RQ4)** (`python chay_tat_ca.py --day-du --so-sanh-backbone --bo-qua-tai`, GPU, 03/12/2026, tổng khoảng 2 giờ):

| Backbone | PR-AUC val giai đoạn 1 | DL PR-AUC (test) | DL TP sót | DL giảm FP (%) | Thời gian giai đoạn 1 + 2 (phút)* |
|---|---|---|---|---|---|
| ettin-encoder-32m (A1) | 0,960 | 0,987 | 1 | 92,5 | 4,6 + 15,1 |
| mmBERT-small | 0,969 | 0,994 | 3 | 98,9 | 10,1 + 21,8 |
| ettin-encoder-150m | 0,968 | 0,991 | 3 | 90,8 | 12,0 + 16,6 |
| SecureBERT2.0-base | 0,965 | 0,991 | 3 | 95,1 | 8,8 + 13,3 |
| mmBERT-base | 0,972 | **0,997** | 1 | **98,2** | 10,4 + 15,1 |

\* Đo khi GPU đang chạy song song các thí nghiệm khác, nên chỉ để tham khảo, không phải số đo tốc độ chuẩn.

- Backbone lớn hơn cho PR-AUC cao hơn (mmBERT-base tốt nhất: 0,997, giảm 98,2% FP) nhưng **không backbone nào đạt 0 TP sót**.
- Cả 5 backbone đều sót cùng TP `pub-001089` (nhãn đáng ngờ, mục A1), và 3/5 sót `pub-008988` (bằng chứng bị mất do cách cắt cửa sổ, xem C5). Nút thắt nằm ở dữ liệu và cách cắt cửa sổ, không ở backbone.
- Chưa thử backbone lớn với cửa sổ v2 (C5).

**C3. Kết hợp DL với TF-IDF** (`evaluate.py --ket-hop`). Không học thêm tham số nào trên val; val chỉ dùng để chọn ngưỡng.
- *Trung bình xác suất*: (P_DL + P_B2) / 2.
- *Trung bình hạng*: mỗi điểm đổi thành hạng theo phân phối điểm trên val của chính phương pháp đó (ECDF), rồi lấy trung bình.

| Trên test `pub_v2_n12000` | PR-AUC | TP sót | Giảm FP (%) |
|---|---|---|---|
| DL (A1) | 0,987 | 1 | 92,5 |
| B2 TF-IDF | 0,998 | 1 | 92,7 |
| **C3 trung bình xác suất** | **1,000** | **0** | **93,2** |
| C3 trung bình hạng | 0,998 | 1 | 97,7 |

- **Giữ** C3 trung bình xác suất (cờ `--ket-hop`): đây là cấu hình đầu tiên đạt 0 TP sót và giảm FP tốt hơn mốc.
- Lặp lại với 2 seed khác của DL (C6): C3 trung bình xác suất cho 92,2% (1 TP sót) và 95,6% (1 TP sót). Vậy C3 ổn định hơn DL đơn lẻ, nhưng chưa đủ để luôn 0 TP sót. Muốn ổn định thì cần thêm cửa sổ v2 (C5).

**C4. Hard-negative mining** (`code/hard_negative.py`):
1. Dựng kho 40.000 incident chỉ có FP (`build_public_bench.py --pos 0 --seed 777`) và chỉ lấy phần train: 28.025 FP, nguồn thuộc split train.
2. Dùng model A1 chấm điểm kho: 2.012 FP vượt ngưỡng val. Lấy 2.000 FP điểm cao nhất, trong đó `tai_lieu_lenh` chiếm 64% (cả kho chỉ có 39%).
3. Huấn luyện lại giai đoạn 2 trên train mốc cộng 2.000 FP khó này (`runs/c4_hard_negative`).

| Trên test mốc | PR-AUC | TP sót | Giảm FP (%) |
|---|---|---|---|
| DL (A1) | 0,987 | 1 | 92,5 |
| DL (C4) | 0,993 | 1 | 44,9 |
| C3 với DL (C4) | 0,998 | 1 | 94,2 |

- **Không giữ.** PR-AUC tăng, nhưng ngưỡng val bị một TP yếu kéo xuống 0,004, nên giảm FP chỉ còn 44,9% và vẫn sót 1 TP. Thêm FP khó không chữa được vấn đề, vì vấn đề nằm ở các TP điểm thấp.

**C5. Kiểm tra nhãn (confident learning) → sửa cách cắt cửa sổ và quy tắc nhãn** (`code/kiem_tra_nhan.py`):
- Điểm ngoài mẫu lấy theo hai cách: train dùng B2 kiểm định chéo 5 phần (chia theo nhóm nguồn); val dùng DL. Ngưỡng tự tin cho mỗi lớp lấy theo Northcutt và cộng sự (2021). Chỉ 3 mẫu bị đánh dấu (2 TP batfish, 1 FP tài liệu có IP nội bộ), nên mình xem thêm bằng mắt 15 TP điểm thấp nhất trên val.
- **Phát hiện 1: lỗi cắt cửa sổ (không phải lỗi nhãn).** Cả 5 TP điểm thấp nhất trên val (0,026–0,046) đều chỉ còn 1 cửa sổ, nằm quanh đoạn nhiễu dán kèm (placeholder, mã, tài liệu). Bí mật thật của cấu hình (ví dụ `password 7 0622…`) cũng nằm trong khoảng ±256 ký tự của cửa sổ đó, nên `extract_windows` coi là "đã có" và bỏ qua. Nhưng nó ở mép cửa sổ, và phần mép bị cắt khi tokenize (192 token), nên model không bao giờ thấy.
  → **Cửa sổ v2** (`--cua-so-v2`): chuỗi khớp chỉ được coi là "đã có" khi nằm ở vùng giữa cửa sổ khác (cách mép ≥ 128 ký tự). Benchmark dựng lại giữ nguyên incident, nhãn, payload và vector luật; chỉ khác cửa sổ (trung bình 1,50 → 2,55 cửa sổ/incident).
- **Phát hiện 2: nhãn sai thật.** (a) File test parser của batfish có giá trị chỉ là chữ mẫu (`set snmp community COMMUNITY`, `community public`) mà vẫn được tính là "có giá trị bí mật". (b) Đoạn cấu hình dán qua công cụ Read có tiền tố số dòng, nên các luật neo đầu dòng (`^set system host-name`) không khớp. Incident chỉ được tạo nhờ đoạn nhiễu, còn bằng chứng TP thì hệ thống DLP không thấy (ví dụ `pub-010061`: file test 18 dòng, IPv6 dải tài liệu, không bí mật).
  → **Nhãn v3** (`--nhan-v3`): v2, cộng thêm placeholder rộng hơn (tên trường viết hoa, community public/private), và yêu cầu TP phải có chuỗi khớp luật nằm trong chính nội dung TP, đúng dạng trong payload. Khi dựng 12.000 incident, quy tắc này bỏ 38 TP.

Kết quả trên test (cửa sổ v2 dùng **cùng incident** với A1; nhãn v3 thì incident khác):

| Cấu hình | DL PR-AUC | DL TP sót | DL giảm FP (%) | B2 TP sót / giảm FP | C3 TP sót | C3 giảm FP (%) |
|---|---|---|---|---|---|---|
| A1 (cửa sổ cũ), seed 2026 / 1 / 2 | 0,987 / 0,994 / 0,993 | 1 / 1 / 2 | 92,5 / 80,5 / 77,6 | 1 / 92,7% | 0 / 1 / 1 | 93,2 / 92,2 / 95,6 |
| **Cửa sổ v2**, seed 2026 / 1 / 2 | 1,000 / 0,999 / 0,999 | **0 / 0 / 0** | 51,4 / 83,0 / 75,0 | 0 / 91,4% | **0 / 0 / 0** | **98,6 / 99,1 / 99,0** |
| Nhãn v3 + cửa sổ v2, seed 2026 | 1,000 | 2 | 100,0 | 0 / 92,3% | 1 | 99,9 |

- **Giữ cửa sổ v2** (cờ `--cua-so-v2`, mặc định chưa bật để tái lập kết quả cũ). Với cửa sổ v2, DL không sót TP nào ở cả 3 seed; khi kết hợp TF-IDF (C3), cả 3 seed đều 0 TP sót và giảm khoảng 99% FP. Đây là cấu hình tốt nhất hiện có. DL đơn lẻ giảm FP dao động mạnh (51–83%), vì ngưỡng val do TP yếu nhất quyết định.
- **Nhãn v3: giữ cờ nhưng không khuyên dùng.** Val trở nên quá "sạch" (PR-AUC 1,0 ngay ở bước 400), nên ngưỡng chọn cao (0,068) và test sót 2 TP: một file test parser chỉ có dòng định danh, và một TP **đúng nhãn và khó** (neighbor BGP IP nội bộ trong topology LabD, dán sau tài liệu cũng có IP nội bộ).
- **Còn lại để người dùng quyết định:** TP chỉ dựa vào quy tắc "≥10 dòng cấu hình, không có bí mật". Phần lớn là file test parser batfish, như `pub-001089` và `pub-005176`, là các TP mà mọi backbone đều sót. Có nên coi những đoạn này là FP (đề xuất "nhãn v4") hay không là câu hỏi về định nghĩa bài toán, không phải chuyện kỹ thuật.

**C6. Hiệu chỉnh xác suất và độ ổn định ngưỡng** (`code/hieu_chinh.py`):
- *Temperature scaling*: nhiệt độ T tìm trên val (cực tiểu NLL), đo trên test. T không đổi thứ hạng điểm, nên PR-AUC, ngưỡng recall 100% và % giảm FP giữ nguyên; chỉ xác suất sát thực tế hơn.

| Model | T | Test ECE trước → sau | Test NLL trước → sau | Test Brier trước → sau |
|---|---|---|---|---|
| A1 | 0,792 | 0,0178 → 0,0091 | 0,0534 → 0,0478 | 0,00550 → 0,00541 |
| Cửa sổ v2 (C5) | 0,722 | 0,0078 → 0,0014 | 0,0088 → 0,0035 | 0,0007 → 0,0006 |

- *Nhiều seed* (giai đoạn 2 với seed 2026, 1, 2; cùng giai đoạn 1 và cùng dữ liệu):

| Cấu hình mốc, 3 seed | Trung bình | Độ lệch chuẩn | Nhỏ nhất | Lớn nhất |
|---|---|---|---|---|
| Ngưỡng recall 100% (val) | 0,0148 | 0,0098 | 0,0075 | 0,0259 |
| PR-AUC (test) | 0,9916 | 0,0037 | 0,9875 | 0,9944 |
| Giảm FP @recall 100% (test, %) | 83,5 | 7,9 | 77,6 | 92,5 |
| TP sót (test) | 1,33 | 0,58 | 1 | 2 |

- Ngưỡng dao động gần 3,5 lần giữa các seed; mức giảm FP dao động khoảng ±8 điểm. A1 (92,5%) là seed tốt nhất trong 3 seed.
- TP bị sót ở các seed không hoàn toàn giống nhau (`pub-001089` sót ở 2/3 seed; `pub-005176`, `pub-008988` mỗi TP sót ở 1 seed), nhưng đều là các TP có nhãn đáng ngờ hoặc mất bằng chứng (C5).
- **Giữ** `hieu_chinh.py` làm công cụ đo. Không đổi model, vì temperature scaling không ảnh hưởng tiêu chí TP sót / giảm FP.

**C7. Kiểm tra tổng quát hoá** (`code/tong_quat_hoa.py`: đo theo nhóm trên test, với ngưỡng chọn trên val):
- *Topology chưa thấy (NetConfigQA LabD, chỉ có ở test):* model A1 có 18 TP LabD trên test, **không sót TP nào** (điểm thấp nhất 0,96).
- *Hãng chưa thấy:* dựng benchmark với `--giu-rieng-hang juniper`. Toàn bộ 562 file cấu hình Juniper và bộ sinh `junos_set` chỉ nằm trong test; train/val không có TP Juniper nào. Benchmark `pub_v2_n12000_c7`: test 2.137 incident (527 TP, trong đó 334 TP Juniper).

| Trên test C7 | PR-AUC | TP sót | Giảm FP (%) |
|---|---|---|---|
| B2 TF-IDF | 0,999 | 0 | 86,8 |
| DL | 0,977 | **7** (đều là Juniper) | 65,6 |

- DL sót 7/334 TP Juniper (2,1%): 3 từ bộ sinh, 4 từ cấu hình thật. Mọi hãng khác (Cisco IOS/XR/NX-OS, Arista, Huawei, Nokia, Palo Alto…) đều 0 sót.
- **TF-IDF ký tự tổng quát hoá sang cú pháp hãng mới tốt hơn DL.** Đây thêm một lý do nên dùng DL kết hợp với TF-IDF (C3), và nên có dữ liệu của mọi hãng định triển khai khi huấn luyện.
- Chưa chạy C7 với cửa sổ v2.

**C8. Xuất ONNX và đo độ trễ trên CPU** (`code/xuat_onnx.py`; cần thêm `pip install onnx onnxruntime onnxscript`):
- Model cửa sổ v2 (`runs/c5_cua_so_v2`), 500 incident test (trung bình 2,51 cửa sổ/incident), batch 1, bỏ 5 lần đầu.
- Máy rảnh: Xeon E5-2686 v4 (2,3 GHz), không dùng GPU. File ONNX 129 MB. Điểm ONNX lệch PyTorch tối đa 2,7e-6.

| ms / incident: trung bình / trung vị / p95 | 4 luồng | 1 luồng |
|---|---|---|
| Chỉ model, ONNX Runtime | 100,4 / 85,9 / 223,5 | 234,1 / 188,5 / 570,8 |
| Chỉ model, PyTorch CPU | 82,1 / 70,8 / 186,8 | 233,4 / 193,1 / 552,5 |
| **Đầu-cuối** (regex + cắt cửa sổ + tokenize + ONNX) | **104,7 / 90,8 / 229,1** | 241,7 / 198,8 / 582,1 |
| Chỉ model, ONNX INT8 động | 99,1 / 87,4 / 223,7 | 240,9 / 196,4 / 568,6 |

- Độ trễ đầu-cuối khoảng 0,1 giây/incident với 4 luồng (p95 0,23 giây), đủ cho chế độ shadow chấm từng cảnh báo.
- Trên CPU này, ONNX Runtime **không nhanh hơn** PyTorch. Lượng tử hoá INT8 không nhanh hơn mà còn làm điểm lệch tới 0,33 (trung bình 0,009). Ngưỡng recall 100% rất nhạy, nên **không khuyên dùng INT8**.
- Độ trễ gần như tỉ lệ với số cửa sổ (mỗi cửa sổ khoảng 192 token). Phần regex và tokenize chỉ tốn vài ms.
- Hạn chế: phần đầu-cuối chạy trên 12.000 ký tự đầu của payload (bản lưu trong benchmark), chưa đo trên payload hàng trăm KB của B3.

#### N. Nước rút đến hạn 17/12/2026

**N1. Nhãn v4** (`build_public_bench.py --nhan-v4`, `code/so_sanh_nhan.py`)

*Quy tắc:* như nhãn v2 (cờ `--nhan-v4` đã gồm `--nhan-v2`), riêng đoạn cấu hình công khai **không có giá trị bí mật** thì chỉ là TP khi đủ cả hai điều kiện:
1. dài ≥ 10 dòng cấu hình;
2. có định danh hạ tầng thật: IP RFC 1918 ở bất kỳ dòng nào, hoặc hostname/sysname/neighbor **không phải tên mẫu**.

Nếu không đủ, đoạn đó là FP. "Giá trị bí mật" dùng danh sách placeholder rộng của nhãn v3, nên `COMMUNITY`, `public` hay `private` cũng tính là mẫu.

*Tên mẫu* (hàm `la_ten_mau`) là tên rơi vào một trong các trường hợp sau:
- chỉ gồm vai trò cộng số (R1, PE6, Leaf10, ASBR2…);
- có một từ là tên hãng hoặc nền tảng, giao thức hoặc tính năng, hay từ chỉ mẫu (test, lab, example…);
- có từ 4 từ trở lên;
- không có chữ số nào.

Quy tắc được chỉnh theo dữ liệu, vì lần đầu nó bỏ sót chính `pub-001089`: hostname của file test batfish là tên bài test (`preprocess-apply-groups-except-and-priority`), không phải tên mẫu ngắn. Sau khi chỉnh:

| Nguồn | File có hostname | Bị coi là tên thật |
|---|---|---|
| batfish_configs | 1.389 | 2 (`lhr-border-02`, `bms01-bprod.nae07`) |
| netconfigqa21 | 100 | 0 |
| netpilot_labs | 47 | 3 (`BRA-R1`, `BRB-R1`, `HQ-R1`) |

*Không dùng điều kiện v3(b)* ("chuỗi khớp luật phải nằm trong chính nội dung TP"). Khi thử, v3(b) đổi thêm 2 TP có IP RFC 1918 (ví dụ `router-id 10.10.10.1`) thành FP, chỉ vì luật neo đầu dòng không khớp. Như vậy là trái với chính quy tắc v4.

*Cách cài:* chỉ đổi nhãn khi ghi ra; mọi lần gọi bộ sinh ngẫu nhiên giữ nguyên như nhãn v2. Nhờ vậy `pub_v4_cs2_n12000` có **cùng 12.000 incident** với `pub_v2_n12000_c5` (nhãn v2 + cửa sổ v2), giống nhau về payload, vector luật và cửa sổ (`so_sanh_nhan.py`: 0 incident khác nội dung). Hai benchmark chỉ khác nhãn. Danh sách TP bị đổi kèm đoạn cấu hình gốc nằm ở `v4_doi_nhan.jsonl`.

Lệnh: `python -I -X utf8 code\build_public_bench.py --n 12000 --nhan-v4 --cua-so-v2 --out data\processed\pub_v4_cs2_n12000` (2,0 phút).

| | Nhãn v2 (`pub_v2_n12000_c5`) | Nhãn v4 (`pub_v4_cs2_n12000`) | TP → FP |
|---|---|---|---|
| Train (8.489 incident) | 1.557 TP | 1.372 TP | 185 |
| Val (1.564) | 252 TP | 221 TP | 31 |
| Test (1.947) | 244 TP | 211 TP | 33 |
| **Tổng** | 2.053 TP | 1.804 TP | **249 (12,1%)** |

- Theo nguồn: 246 file test parser batfish, 3 cấu hình lab netpilot (IP dải tài liệu RFC 5737 hoặc CGNAT 100.64/10, không có IP RFC 1918). Không có FP nào thành TP. TP do bộ sinh giữ nguyên.
- Các TP mà mọi backbone đều sót ở A1–C6 đều chuyển thành FP: `pub-001089`, `pub-005176`, `pub-008988` (test), `pub-010061` (val).
- **Xem bằng mắt 20 mẫu bị đổi** (chọn ngẫu nhiên, seed 17, `runs/n1_nhan_v4/mau_xem_bang_mat.txt`): **20/20 đúng định nghĩa v4**, 0 sai. Cả 20 mẫu đều không có giá trị bí mật và không có IP RFC 1918.
  - 19 mẫu là file test parser, hostname là tên bài test (`firewall-policer`, `nxos_monitor`, `acl`…).
  - 1 mẫu ranh giới: `pub-005103` (`as3core1`) là cấu hình mạng demo của batfish, dùng IP công khai `3.10.1.1`. Theo định nghĩa v4 thì đây là FP, nhưng có thể tranh luận vì nó trông giống cấu hình thiết bị thật.
- Một bộ 20 mẫu ngẫu nhiên khác, lấy ở bản dựng trước khi bỏ v3(b), cũng cho 20/20 đúng.
- Hạn chế: "định danh thật" được nhận diện bằng heuristic trên tên. Một thiết bị thật đặt tên không có số, ví dụ `CORE`, sẽ bị coi là tên mẫu.

**N2. Kết quả chính thức: 5 seed × 2 benchmark** (`code/bang_nhieu_seed.py` → `runs/n2_bang/BANG.md`)

*Cấu hình chung:* cửa sổ v2, backbone ettin-encoder-32m, giai đoạn 1 `runs/gd1_ettin-encoder-32m_daydu/best`, giai đoạn 2 chạy 3 epoch (bs 8 × accum 2, đánh giá val mỗi 200 bước). Seed giai đoạn 2 là 2026, 1, 2, 3, 4. Mỗi run được đánh giá bằng `evaluate.py --ket-hop`. Ngưỡng của mỗi phương pháp là ngưỡng cao nhất giữ 100% TP trên **val**; mọi số đo là trên **test**. B0/B1/B2 không phụ thuộc seed nên giống nhau ở cả 5 lần.

*Benchmark nhãn v4* (`pub_v4_cs2_n12000`; test 1.947 incident, 211 TP); run `runs/n2_v4_cs2_s{2026,1,2,3,4}`:

| Phương pháp | PR-AUC (TB ± ĐLC) | TP sót (seed 2026/1/2/3/4) | Giảm FP % (TB ± ĐLC) | Nhỏ nhất | Lớn nhất |
|---|---|---|---|---|---|
| B0 DLP mặc định | 0,108 | 0/0/0/0/0 | 0,0 | 0,0 | 0,0 |
| B1 vector luật + LR | 0,931 | 0/0/0/0/0 | 4,5 | 4,5 | 4,5 |
| B2 TF-IDF ký tự + LR | 0,996 | 0/0/0/0/0 | 75,6 | 75,6 | 75,6 |
| **DL HybridMIL** | 0,997 ± 0,002 | **0/0/0/0/0** | **97,5 ± 1,5** | 95,0 | 98,6 |
| DL + TF-IDF (trung bình xác suất) | 0,998 ± 0,0002 | 0/**1**/0/0/0 | 91,7 ± 6,6 | 82,0 | 98,1 |

*Benchmark nhãn v2* (`pub_v2_n12000_c5`, cùng incident nhưng nhãn v2; test 244 TP). Seed 2026/1/2 dùng lại `runs/c5_cua_so_v2{,_seed1,_seed2}` (cùng dữ liệu, cùng lệnh); seed 3/4 là `runs/n2_v2_cs2_s{3,4}`:

| Phương pháp | PR-AUC (TB ± ĐLC) | TP sót (seed 2026/1/2/3/4) | Giảm FP % (TB ± ĐLC) | Nhỏ nhất | Lớn nhất |
|---|---|---|---|---|---|
| B0 DLP mặc định | 0,125 | 0/0/0/0/0 | 0,0 | 0,0 | 0,0 |
| B1 vector luật + LR | 0,957 | 0/0/0/0/0 | 1,5 | 1,5 | 1,5 |
| B2 TF-IDF ký tự + LR | 1,000 | 0/0/0/0/0 | 91,4 | 91,4 | 91,4 |
| DL HybridMIL | 0,999 ± 0,001 | 0/0/0/0/0 | 70,5 ± 12,4 | 51,4 | 83,0 |
| **DL + TF-IDF (trung bình xác suất)** | 1,000 ± 0,0002 | **0/0/0/0/0** | **96,7 ± 4,7** | 88,4 | 99,1 |

**Nhận xét:**
- **Định nghĩa nhãn đổi hẳn kết luận.**
  - Với nhãn v4, DL đơn lẻ là phương pháp tốt nhất: 0 TP sót ở cả 5 seed và giảm FP ổn định (95,0–98,6%).
  - TF-IDF tụt từ 91,4% (v2) xuống 75,6% (v4). Ngưỡng recall 100% của TF-IDF giờ do một TP batfish quyết định: TP val `pub-010181`, vẫn là TP theo v4, nhưng TF-IDF chỉ chấm 0,019.
  - Với nhãn v2, DL đơn lẻ dao động mạnh (51–83%), vì ngưỡng bị các file test parser "TP theo quy tắc ≥10 dòng" kéo xuống. Khi đó kết hợp TF-IDF mới giúp ổn định.
- **DL + TF-IDF sót 1 TP ở seed 1 trên v4** (`pub-011532`). Đây là file test batfish có `neighbor 10.1.1.1`, dán sau một tài liệu markdown có lệnh mẫu.
  - DL chấm 0,070, cao hơn nhiều so với ngưỡng DL 0,008, nên DL giữ được TP này. TF-IDF chỉ chấm 0,061, nên điểm trung bình còn 0,065, thấp hơn ngưỡng kết hợp 0,068.
  - Ngưỡng kết hợp do TP val `pub-010181` quyết định: DL chấm TP này 0,116 nhưng TF-IDF chỉ 0,019.
  - Như vậy, trên v4 TF-IDF kéo điểm của DL xuống, đúng ở loại TP mà nhãn v4 giữ lại.
- Độ lệch chuẩn giảm FP vẫn lớn (±1,5 đến ±12,4 điểm), nên mọi so sánh cần nhiều seed (bài học 7).
- **Cấu hình khuyên dùng** khi nhận định nghĩa nhãn v4: cửa sổ v2 + DL đơn lẻ. Với nhãn v2: cửa sổ v2 + `--ket-hop`. Báo cáo cuối kỳ lấy nhãn v4 làm bảng chính và nhãn v2 làm bảng đối chiếu.

**N3. Ablation (RQ3)** (`runs/n3_<cấu hình>_s{2026,1,2}`, bảng gộp `runs/n3_bang/BANG.md`)

Benchmark `pub_v4_cs2_n12000`. Mỗi cấu hình chỉ đổi **một** thứ so với cấu hình chính thức ở N2, chạy 3 seed (2026, 1, 2), đánh giá `--ket-hop`. Dòng "chính thức" là 3 run N2 cùng seed (`runs/n2_v4_cs2_s{2026,1,2}`), nên giảm FP khác chút so với trung bình 5 seed ở N2. Test có 211 TP và 1.736 FP; TF-IDF (B2) không phụ thuộc seed, giảm FP 75,6%, 0 sót.

| Cấu hình (thay đổi) | DL: PR-AUC | DL: TP sót (2026/1/2) | DL: giảm FP % (TB ± ĐLC) | DL: nhỏ nhất – lớn nhất | DL + TF-IDF: TP sót | DL + TF-IDF: giảm FP % |
|---|---|---|---|---|---|---|
| **Chính thức** | 0,9983 ± 0,0001 | **0/0/0** | **98,2 ± 0,6** | 97,5 – 98,6 | 0/1/0 | 93,0 ± 4,8 |
| Bỏ vector luật (`--no-rules`) | 0,9978 ± 0,0009 | 1/0/2 | 96,6 ± 3,2 | 92,9 – 98,6 | 0/0/0 | 93,4 ± 4,5 |
| Bỏ đặc trưng host (`--no-host`) | 0,9985 ± 0,0004 | **0/0/0** | **98,3 ± 0,4** | 97,9 – 98,7 | 0/0/0 | 90,4 ± 6,5 |
| Chỉ attention pooling (`--pooling attn`) | 0,9977 ± 0,0002 | 3/0/0 | 96,8 ± 1,6 | 95,6 – 98,6 | 0/1/0 | 94,9 ± 4,6 |
| BCE thay focal (`--gamma 0`) | 0,9935 ± 0,0004 | 0/0/1 | 97,7 ± 0,9 | 96,7 – 98,4 | 0/0/0 | 83,4 ± 10,0 |
| Bỏ giai đoạn 1 (không `--init`) | 0,9980 ± 0,0003 | 2/0/3 | 98,6 ± 0,7 | 98,0 – 99,4 | 0/0/0 | 92,1 ± 4,9 |

TP bị DL sót (điểm < ngưỡng recall 100% chọn trên val). Tất cả là file test batfish vẫn là TP theo v4:
- `pub-011532` (đã gặp ở N2): bỏ vector luật seed 2026, chỉ attention seed 2026, BCE seed 2.
- `pub-000043` và `pub-004460`: bỏ vector luật seed 2, chỉ attention seed 2026, bỏ giai đoạn 1 seed 2026 và 2.
- `pub-005074`: bỏ giai đoạn 1 seed 2.

**Nhận xét:**
- Với tiêu chí chính (0 TP sót ở recall 100%), chỉ cấu hình chính thức và bản bỏ đặc trưng host giữ 0 sót ở cả 3 seed. Bỏ giai đoạn 1 sót nhiều nhất (5 TP trên 3 seed), dù giảm FP trung bình cao nhất (98,6%). Giai đoạn 1 giúp giữ TP khó chứ không giúp lọc thêm FP.
- Vector luật và pooling hai nhánh (attention + max, mặc định `attn+max`) mỗi thứ góp phần giữ TP: bỏ đi thì sót 3 TP trên 3 seed, và giảm FP dao động hơn (± 3,2 và ± 1,6, so với ± 0,6).
- Focal loss không đổi nhiều giảm FP (97,7% so với 98,2%), nhưng PR-AUC thấp hơn rõ (0,9935 so với 0,9983). Với BCE, kết hợp TF-IDF kém hẳn (83,4 ± 10,0%). Chưa phân tích nguyên nhân; có thể do thang điểm của BCE khác focal nên trung bình với TF-IDF bị lệch.
- **Đặc trưng host không đóng góp đo được** trên benchmark này: bỏ đi cho kết quả ngang cấu hình chính thức (98,3 ± 0,4%). Điều này hợp lý: bộ sinh chọn kênh gửi (và từ đó host đích) theo **cùng một phân bố** cho TP và FP (`CARRIER_P`), trừ một nửa "nhiễu web" FP gửi tới telemetry. Vì thế host gần như không mang thông tin về nhãn. Trên dữ liệu thật, host có thể có ích; chưa kiểm chứng được.
- Khác biệt chỉ là 1–5 TP trên 3 × 211 TP, với 3 seed. Đây là xu hướng, chưa phải kết luận chắc về mặt thống kê.
- Ghi chú cài đặt: với `--no-rules`, `--no-host` và `--pooling attn`, đầu phân loại có kích thước đầu vào khác giai đoạn 1, nên 1 tensor của đầu không nạp được từ `--init` và được khởi tạo mới (log: nạp 77/78, 78/79, 79/80 tham số). Encoder vẫn nạp đủ. BCE (cùng kiến trúc với cấu hình chính thức) nạp đủ 80/80.

**N4. Đường recall – giảm FP** (`code/duong_recall.py` → `runs/n4_duong_recall/`, hình `docs/hinh/duong_recall_giam_fp.png`)

Cấu hình chính thức seed 2026 (`runs/n2_v4_cs2_s2026/best`), benchmark `pub_v4_cs2_n12000`. Script tính lại điểm DL và TF-IDF (B2) giống hệt `evaluate.py`; DL + TF-IDF là trung bình xác suất. Ngưỡng chọn trên **val** (221 TP) theo recall mục tiêu, đo trên **test** (211 TP, 1.736 FP). Ở recall 100%, số khớp với `ket_qua.json` của N2.

| Phương pháp | Recall mục tiêu (val) | Recall test | TP sót (test) | Giảm FP test (%) |
|---|---|---|---|---|
| DL | 100% | 1,0000 | 0/211 | **98,6** |
| DL | 99% | 0,9953 | 1/211 | 98,9 |
| DL | 95% | 0,9763 | 5/211 | 99,8 |
| TF-IDF (B2) | 100% | 1,0000 | 0/211 | 75,6 |
| TF-IDF (B2) | 99% | 0,9953 | 1/211 | 97,9 |
| TF-IDF (B2) | 95% | 0,9716 | 6/211 | 99,2 |
| DL + TF-IDF | 100% | 1,0000 | 0/211 | 88,5 |
| DL + TF-IDF | 99% | 0,9953 | 1/211 | 98,8 |
| DL + TF-IDF | 95% | 0,9810 | 4/211 | 99,7 |

**Nhận xét:**
- Ở recall 100%, DL hơn TF-IDF 23 điểm phần trăm (98,6% so với 75,6%). Chỉ cần chấp nhận sót 1 TP (recall mục tiêu 99%), TF-IDF đã lên 97,9%, khoảng cách còn 1 điểm. Lợi thế của DL chủ yếu nằm ở việc giữ được vài TP khó cuối cùng mà không phải hạ ngưỡng.
- Với DL, nới từ 100% xuống 95% chỉ thêm 1,2 điểm giảm FP mà sót 5 TP. Ở bài toán này, sót TP đắt hơn nhiều so với vài FP, nên ngưỡng recall 100% là hợp lý.
- Kết quả chỉ của một seed. Ở N2, giảm FP của DL tại recall 100% dao động 95,0–98,6% theo seed.
- Thêm `matplotlib` vào `requirements.txt` (chỉ cần khi vẽ hình với `--hinh`).

**N5. Tổng quát hoá sang hãng chưa thấy** (`code/tong_quat_hoa.py --them-tfidf`, bảng gộp `runs/n5_bang.md`)

*Thiết lập:* như C7, `--giu-rieng-hang juniper`: mọi cấu hình Juniper công khai (562 file) và bộ sinh Junos chỉ nằm trong test. Train và val không có Juniper. Có ba thiết lập:
- **C7 cũ** (nhãn v2, cửa sổ cũ, `runs/c7_giu_juniper`): đánh giá lại với `--ket-hop` vào `danh_gia_ket_hop/`, không đổi thư mục `danh_gia/` cũ. Số của DL và TF-IDF khớp C7 (DL sót 7, 65,6%; TF-IDF 0 sót, 86,8%).
- **N5b** (nhãn v2, cửa sổ v2, benchmark mới `pub_v2_cs2_n12000_c7`): thêm vào để tách riêng tác dụng của cửa sổ v2. Đã kiểm tra: cùng 12.000 id, cùng payload, vector luật và nhãn với benchmark của C7; chỉ khác cửa sổ (8.022 incident có cửa sổ khác).
- **N5** (nhãn v4, cửa sổ v2, `pub_v4_cs2_n12000_c7`): cấu hình chính thức theo `NUOC_RUT_17_12.md`.

N5 và N5b chạy 3 seed (2026, 1, 2); C7 cũ chỉ có 1 seed. `--them-tfidf` tính lại điểm TF-IDF trên test và lấy ngưỡng từ `ket_qua.json`. Tổng TP sót và giảm FP tính lại khớp với `ket_qua.json` ở mọi run.

| Thiết lập | Seed | TP Juniper (test) | DL: sót Juniper / sót tổng / giảm FP % | TF-IDF: sót Juniper / sót tổng / giảm FP % | DL + TF-IDF: sót Juniper / sót tổng / giảm FP % |
|---|---|---|---|---|---|
| C7 cũ: nhãn v2, cửa sổ cũ | 2026 | 334 | 7 / 7 / 65,6 | 0 / 0 / 86,8 | 0 / 0 / 95,2 |
| N5b: nhãn v2, cửa sổ v2 | 2026 | 334 | 0 / 0 / 99,1 | 3 / 3 / 99,3 | 1 / 1 / 99,1 |
| | 1 | 334 | 0 / 0 / 98,9 | 3 / 3 / 99,3 | 0 / 0 / 99,4 |
| | 2 | 334 | **5** / 5 / 99,1 | 3 / 3 / 99,3 | 3 / 3 / 99,4 |
| N5: nhãn v4, cửa sổ v2 | 2026 | 308 | 0 / 1 / 96,7 | 0 / 0 / 97,6 | 1 / 1 / 98,9 |
| | 1 | 308 | 0 / 0 / **22,1** | 0 / 0 / 97,6 | 1 / 1 / 98,5 |
| | 2 | 308 | 0 / 0 / 82,6 | 0 / 0 / 97,6 | 1 / 1 / 98,8 |

TF-IDF không phụ thuộc seed nên giống nhau trong cùng thiết lập.

**Trả lời câu hỏi "cửa sổ v2 có làm DL bớt sót trên hãng chưa thấy không?":** có, nhưng không chắc chắn.
- Giữ nhãn v2, chỉ đổi cửa sổ: DL sót 0, 0 và 5 TP Juniper trên 3 seed, so với 7 ở C7 (1 seed). 2/3 seed hết sót, seed 2 vẫn sót 5. Giảm FP tăng mạnh: từ 65,6% lên khoảng 99%.
- Với nhãn v4, DL không sót TP Juniper nào ở cả 3 seed. Ở seed 2026, DL sót 1 TP Palo Alto (`pub-011336`, điểm 0,0109, ngưỡng 0,0110).
- **Nhưng giảm FP của DL trên nhãn v4 rất bất ổn** (96,7 / 22,1 / 82,6%). Ở seed 1, ngưỡng recall 100% bị một TP val điểm rất thấp kéo xuống 0,0015 (ngưỡng recall 99% là 0,019). Val không có Juniper, nên ngưỡng bị kéo xuống không phải do TP Juniper. Đây là độ bất ổn của ngưỡng recall 100% đã thấy ở N2 (bài học 7), ở đây còn mạnh hơn.
- **TF-IDF ổn định nhất trên nhãn v4:** 0 sót, 97,6%. Trên nhãn v2 + cửa sổ v2, TF-IDF lại sót 3 TP Juniper.
- **DL + TF-IDF** sót đúng 1 TP Juniper ở cả 3 seed trên nhãn v4 (seed 2026: `pub-002554`, file test Junos của batfish; DL 0,071, TF-IDF 0,141; trung bình dưới ngưỡng kết hợp 0,240). Giảm FP ổn định 98,5–98,9%.
- Kết luận: với hãng chưa thấy, chưa có phương pháp nào vừa 0 sót vừa ổn định ở mọi thiết lập. Cửa sổ v2 là cải thiện rõ nhất cho DL. Với nhãn v4 nên giữ TF-IDF làm lưới an toàn, hoặc thêm dữ liệu của hãng mới trước khi tin hoàn toàn vào DL.
- Sự cố khi chạy: hai hàng đợi seed 1 và 2 khởi động cùng lúc lúc 16:50 không chạy (không có log). Khởi động lại lần lượt lúc 22:49 thì chạy bình thường. Nguyên nhân chưa rõ; kết quả không bị ảnh hưởng.

**N6. mmBERT-base với cấu hình chính thức** (`runs/n6_mmbert_v4_s2026`)

`--encoder models\mmBERT-base`, giai đoạn 1 từ `runs/gd1_mmBERT-base_daydu/best` (nạp đủ 152/152 tham số), benchmark `pub_v4_cs2_n12000`, seed 2026, đánh giá `--ket-hop`. So với ettin-encoder-32m cùng seed (`runs/n2_v4_cs2_s2026`). Test có 211 TP và 1.736 FP.

| Backbone | DL PR-AUC | DL TP sót | DL giảm FP % (FP còn lại) | DL + TF-IDF: TP sót / giảm FP % | Giai đoạn 2 | `model.pt` |
|---|---|---|---|---|---|---|
| ettin-encoder-32m | **0,9984** | 0 | **98,6** (25) | 0 / 88,5 | khoảng 12–15 phút | 129 MB |
| mmBERT-base | 0,9967 | 0 | 94,6 (94) | 0 / 93,1 | 102 phút (3,7–6 giây/bước) | 1,23 GB |

**Nhận xét:**
- Sau khi sửa cửa sổ (v2) và nhãn (v4), cả hai backbone đều không sót TP nào. mmBERT-base **không** tốt hơn ettin-32m: giảm FP thấp hơn 4 điểm ở cùng seed, và hơi dưới khoảng 5 seed của ettin (95,0–98,6%).
- Ở C2 (nhãn v2, cửa sổ cũ), mmBERT-base có PR-AUC cao nhất trong 5 backbone (0,997) và giảm FP 98,2%, so với 92,5% của ettin-32m. Lợi thế đó không còn sau khi sửa dữ liệu. Có thể khi bằng chứng bị cắt mất, model lớn bù được phần nào bằng ngữ cảnh khác; điều này chưa kiểm chứng.
- Chi phí: huấn luyện chậm hơn khoảng 7 lần, model lớn hơn khoảng 10 lần. Giữ ettin-encoder-32m làm backbone chính.
- Hạn chế: mmBERT-base chỉ chạy 1 seed (H5 đã chạy thêm seed 1 và 2, xem phần H). Thời gian đo khi GPU chạy song song 1–3 việc khác.

**N7. Demo chế độ shadow** (`docs/demo_shadow.md`)

Chạy `code/predict.py --kem-doan` với `runs/n2_v4_cs2_s2026/best` trên test `pub_v4_cs2_n12000`. Ngưỡng mặc định là ngưỡng recall 100% trên val lưu trong checkpoint (0,0123). Kết quả: 1.947 incident, giữ 236 alert (12,1%), trong đó 211/211 TP và 25 FP; lọc 1.711 FP (98,6%). Số này khớp `ket_qua.json` của N2. Mất 3,6 phút trên GPU khi đang chạy song song 4 thí nghiệm.

- Tài liệu gồm lệnh chạy, ý nghĩa các cột CSV, và 10 dòng mẫu chọn ngẫu nhiên (seed 7): 4 FP bị lọc, 4 TP được giữ, 2 ca khó. Đoạn quanh chuỗi khớp đã được che (giữ 4 ký tự đầu).
- Ca khó 1: TP điểm thấp nhất `pub-011532` (0,0146, sát ngưỡng). Đây cũng là TP mà DL + TF-IDF sót ở seed 1 (N2).
- Ca khó 2: FP điểm cao nhất `pub-002718` (0,99999), file test batfish bị nhãn v4 đổi thành FP.
- Trong 25 FP còn bị giữ: 19 là file batfish bị nhãn v4 đổi thành FP, 3 template Jinja, 2 nhiễu web, 1 tài liệu lệnh.
- Độ trễ CPU **lấy từ C8**, đo trên checkpoint `runs/c5_cua_so_v2` cùng kiến trúc (khoảng 105 ms/incident với 4 luồng). Chưa đo lại riêng cho checkpoint N2.

**N8. Nháp báo cáo cuối kỳ** (`BAO_CAO_CUOI_KY.md`)

Bố cục 9 mục theo `NUOC_RUT_17_12.md`. Bảng chính là N2 nhãn v4 (5 seed), kèm bảng nhãn v2 để đối chiếu. Ở RQ4, báo cáo nói rõ DL dùng riêng chưa hơn TF-IDF một cách nhất quán. DL chỉ hơn rõ khi dùng nhãn v4, hãng đã thấy, ở recall 100%. Ở nhãn v2 thì DL kém TF-IDF, ở recall 99% thì gần ngang, và trên hãng chưa thấy thì DL bất ổn. Người dùng cần tự điền họ tên, mã sinh viên, lớp và giảng viên hướng dẫn.

#### H. Hoàn thiện kết quả (tuần 5, `HOAN_THIEN_12_12.md`)

**H1. Kiểm tra trên cách chia dữ liệu mới** (`build_public_bench.py --muoi-chia`, `code/bang_chia_lai.py` → `runs/h1_bang/BANG.md`, hình `docs/hinh/chia_lai.png`)

*Vì sao cần:* quy tắc nhãn v4 được chỉnh sau khi xem các TP bị sót, có cả TP của tập test cũ. Test cũ vì vậy không còn "chưa thấy".

*Kiểm tra cờ `--muoi-chia`:* dựng `--n 600` bằng code trước khi có cờ và bằng code mới không bật cờ: `train/val/test.jsonl` **giống hệt từng byte**. Dựng `--n 600 --muoi-chia thu`: 0 nhóm nguồn chung giữa test mới và test cũ. Ở cỡ 12.000, test của chia1/chia2/chia3 chỉ còn chung với test cũ lần lượt 12, 7, 5 file cấu hình công khai (trên 82, 88, 77 file), đúng mức trùng ngẫu nhiên khi mỗi file có xác suất 15% rơi vào test.

*Thiết lập:* `--n 12000 --cua-so-v2`, nhãn `--nhan-v4` hoặc `--nhan-v2`, muối `chia1`, `chia2`, `chia3` → `data/processed/h1_{v4,v2}_chia{1,2,3}`. Mỗi benchmark 3 seed (2026, 1, 2), cấu hình chính thức, `evaluate.py --ket-hop` → 18 run `runs/h1_<nhãn>_chia<k>_s<seed>`. Chạy 2–4 run song song trên GPU, mỗi run 22–44 phút. Dòng "cũ" là 3 run N2/C5 cùng seed.

| Cách chia | Test (TP / FP) | TP → FP do v4 (train / val / test) |
|---|---|---|
| cũ | 211 / 1.736 | 185 / 31 / 33 |
| chia1 | 303 / 1.431 | 163 / 39 / 38 |
| chia2 | 261 / 1.612 | 146 / 45 / 41 |
| chia3 | 298 / 1.551 | 173 / 32 / 36 |

*Nhãn v4.* TP sót theo seed 2026/1/2; giảm FP % là TB ± ĐLC qua 3 seed. TF-IDF không phụ thuộc seed.

| Cách chia | TF-IDF (B2): sót / giảm FP | DL: sót / giảm FP | DL + TF-IDF: sót / giảm FP |
|---|---|---|---|
| cũ | 0/0/0 / 75,6 | **0/0/0 / 98,2 ± 0,6** | 0/1/0 / 93,0 ± 4,8 |
| chia1 | 3/3/3 / 97,8 | 1/0/1 / 94,4 ± 2,7 | 2/3/2 / 97,7 ± 0,0 |
| chia2 | 1/1/1 / 98,1 | 7/3/2 / 99,2 ± 0,2 | 8/8/4 / 99,3 ± 0,0 |
| chia3 | 0/0/0 / 97,6 | 3/3/2 / 99,0 ± 0,8 | 2/3/0 / 98,6 ± 0,9 |
| **Gộp 9 run mới** | sót ở 6/9 run (12 lượt) / 97,8 ± 0,2 | **sót ở 8/9 run (22 lượt)** / 97,5 ± 2,7 | sót ở 8/9 run (32 lượt) / 98,5 ± 0,8 |

B1 (vector luật) trên cách chia mới: giảm 35–61% FP, sót 1 TP ở chia1 (so với 4,5% ở chia cũ).

*Nhãn v2:*

| Cách chia | TF-IDF (B2): sót / giảm FP | DL: sót / giảm FP | DL + TF-IDF: sót / giảm FP |
|---|---|---|---|
| cũ | 0/0/0 / 91,4 | 0/0/0 / 69,8 ± 16,4 | **0/0/0 / 98,9 ± 0,2** |
| chia1 | 0/0/0 / 96,8 | 1/1/1 / 100,0 ± 0,0 | 1/1/1 / 99,9 ± 0,0 |
| chia2 | 0/0/0 / 63,3 | 0/0/0 / 82,1 ± 14,8 | **0/0/0 / 95,2 ± 3,2** |
| chia3 | 0/0/0 / 49,4 | 0/0/0 / **57,9 ± 10,5** | 0/0/0 / 49,8 ± 2,4 |
| **Gộp 9 run mới** | 0 sót / 69,8 ± 21,1 | sót ở 3/9 run (3 lượt) / 80,0 ± 20,4 | sót ở 3/9 run (3 lượt) / 81,6 ± 24,0 |

*Bootstrap theo mẫu test* (H2, `runs/h2_ktc_h1/KTC.md`, trung bình 3 seed; điểm tính lại khớp `ket_qua.json` ở cả 18 run). Hiệu giảm FP DL − TF-IDF:
- nhãn v4: chia1 −3,4 điểm (KTC 95%: −4,2 đến −2,7); chia2 +1,1 (+0,6 đến +1,6); chia3 +1,4 (+0,8 đến +2,0). So với +21,9 (+20,0 đến +23,8) ở chia cũ.
- nhãn v2: chia1 +3,2 (+2,3 đến +4,2); chia2 +18,8 (+16,1 đến +21,5); chia3 +8,5 (+5,8 đến +10,9). Ở chia cũ là −20,9.

*TP bị DL sót (nhãn v4, 9 run):* 22 lượt, 12 TP khác nhau. 11 TP là **file test parser batfish** có IP RFC 1918 nên v4 vẫn giữ là TP (ví dụ `ios-nat-static`, `asa-failover`, `static-routes`, `ios-prefix-list`, `asa-ntp-no-authenticate`); 1 TP là bảng kê thiết bị `pub-006767` (chia1).

*Xem bằng mắt 10 TP điểm DL thấp nhất mỗi cách chia* (nhãn v4, seed 2026; bảng đầy đủ kèm đoạn cửa sổ ở `runs/h1_bang/BANG.md`):
- chia1: 9/10 là file test batfish (tên host là tên bài test: `ios-route-map-match-interface`, `ios-vrf-leaking`, `management_v24`…), không có bí mật, chỉ có IP nội bộ kiểu `10.0.0.1`, `172.1.2.3`. Theo quy tắc v4 thì nhãn TP là **đúng quy tắc**, nhưng theo nghĩa "dữ liệu của hạ tầng thật" thì **đáng ngờ**: các file cùng loại nhưng không có IP RFC 1918 bị v4 đổi thành FP, nên model phải tách hai nhóm gần như giống hệt nhau. TP còn lại là `pub-006767` (xem dưới).
- chia2: 10/10 là file test batfish cùng kiểu (`static-routes`, `server`, `ios-nat-static`, `junos-static-nat-routing-instance`…), 7 trong số đó bị DL sót ở seed 2026.
- chia3: 3 TP điểm thấp nhất (bị sót) là file test batfish (`ios-route-map-match-acl`, `asa-failover`, `ios-prefix-list`); 7 TP còn lại có điểm > 0,8.
- `pub-006767` (bảng kê thiết bị, TP do bộ sinh, sót ở cả nhãn v4 và v2 của chia1): bảng kê có 3 dòng `password=…` và IP 172.x/10.x nhưng **không luật nào trong 25 luật khớp vào nó**. Incident chỉ tồn tại vì G24 khớp nhầm chuỗi `PASS:` trong log test của phần session dán kèm, nên cả 3 cửa sổ đều nằm trong log test. Không phương pháp nào đọc cửa sổ có thể thấy bằng chứng. Nhãn đúng, nhưng đây là giới hạn của thiết kế "chỉ đọc cửa sổ quanh chuỗi khớp".
- Không sửa quy tắc nhãn v4 trong đợt này (theo `HOAN_THIEN_12_12.md`).

**Trả lời ba câu hỏi:**
1. *Trên test mới, DL (nhãn v4) còn 0 TP sót và giảm khoảng 95–98% FP không? Còn hơn TF-IDF ở recall 100% không?* **Không.** DL sót TP ở 8/9 run (1–7 TP mỗi run). Giảm FP vẫn 91,6–99,4%, nhưng TF-IDF cũng đạt 97,6–98,1% (và cũng sót ở 2/3 cách chia). Hiệu DL − TF-IDF chỉ còn −3,4 đến +1,4 điểm, so với +21,9 ở chia cũ. Lợi thế 21,9 điểm ở chia cũ là do một TP val (`pub-010181`) kéo ngưỡng TF-IDF xuống; với cách chia khác thì không còn.
2. *Với nhãn v2, DL + TF-IDF còn tốt nhất không?* **Không nhất quán.** Tốt nhất ở chia2 (95,2%), ngang DL ở chia1 (99,9%, cả hai sót 1 TP không thể thấy), nhưng ở chia3 chỉ 49,8%, kém DL (57,9%). Mọi phương pháp dao động rất mạnh theo cách chia (TF-IDF 49–97%), vì ngưỡng recall 100% do vài TP val điểm thấp nhất quyết định.
3. *Kết luận chính (RQ4) có phải sửa không?* **Có.** Không thể nói "với nhãn v4, DL dùng riêng tốt hơn rõ và không sót TP". Kết luận đúng hơn: trên benchmark này, DL và TF-IDF ngang nhau về giảm FP (khoảng 97–99% với nhãn v4); **không phương pháp nào đảm bảo 0 TP sót khi đổi cách chia**; và kết quả do vài TP ranh giới quyết định, chủ yếu là file test batfish mà nhãn v4 tách TP/FP chỉ dựa vào IP RFC 1918. Mức giảm FP của một cách chia không đủ để so hai phương pháp; cần nhiều cách chia và nhiều seed.

**H2. Khoảng tin cậy bootstrap theo mẫu test** (`code/khoang_tin_cay.py` → `runs/h2_ktc/KTC.md`, `ktc.json`)

*Cách tính:* ngưỡng mỗi phương pháp **giữ cố định** (recall 100% trên val, lấy từ `ket_qua.json`), chỉ lấy mẫu lại tập test: 2.000 lần, có hoàn lại, seed 12345. Cùng một mẫu bootstrap dùng cho mọi phương pháp và mọi seed, nên hiệu giữa hai phương pháp là so sánh cặp. Điểm TF-IDF (B2) trên test được tính lại giống hệt `evaluate.py`; số FP còn lại và TP sót tính lại **khớp `ket_qua.json` ở cả 10 run N2**. "Giảm FP TB theo seed" là trung bình 5 seed; KTC 95% là phân vị 2,5–97,5 của trung bình đó qua các lần bootstrap. KTC này chỉ phản ánh độ bất định do **mẫu test**, không gồm độ dao động theo seed (đã có ở ĐLC trong Bảng N2).

*Nhãn v4* (`pub_v4_cs2_n12000`, 5 seed N2; test 1.947 incident, 211 TP):

| Phương pháp | Giảm FP % (TB 5 seed) | KTC 95% | P(mọi seed 0 TP sót) |
|---|---|---|---|
| DL | 97,5 | 96,9 – 98,1 | 1,000 |
| TF-IDF (B2) | 75,6 | 73,6 – 77,6 | 1,000 |
| DL + TF-IDF | 91,7 | 90,7 – 92,6 | 0,387 |

| So sánh cặp | Hiệu (điểm %) | KTC 95% | P(hiệu > 0) |
|---|---|---|---|
| DL − TF-IDF | **+21,9** | +20,0 – +23,8 | 1,000 |
| (DL + TF-IDF) − TF-IDF | +16,0 | +14,5 – +17,6 | 1,000 |
| DL − (DL + TF-IDF) | +5,8 | +5,0 – +6,6 | 1,000 |

*Nhãn v2* (`pub_v2_n12000_c5`, 5 seed; test 244 TP):

| Phương pháp | Giảm FP % (TB 5 seed) | KTC 95% | P(mọi seed 0 TP sót) |
|---|---|---|---|
| DL | 70,5 | 68,7 – 72,2 | 1,000 |
| TF-IDF (B2) | 91,4 | 90,0 – 92,7 | 1,000 |
| DL + TF-IDF | 96,7 | 96,1 – 97,3 | 1,000 |

| So sánh cặp | Hiệu (điểm %) | KTC 95% | P(hiệu > 0) |
|---|---|---|---|
| DL − TF-IDF | −20,9 | −22,9 – −19,0 | 0,000 |
| (DL + TF-IDF) − TF-IDF | **+5,4** | +4,2 – +6,6 | 1,000 |
| DL − (DL + TF-IDF) | −26,2 | −28,0 – −24,6 | 0,000 |

Theo từng run (nhãn v4), KTC 95% của giảm FP của DL rộng khoảng ±0,5–1 điểm, ví dụ seed 2026: 98,6% (98,0–99,1); seed 3: 95,0% (93,9–95,9). Hiệu DL − TF-IDF dương ở cả 5 seed, KTC thấp nhất là seed 3 (+17,3 đến +21,4). Bảng đầy đủ theo run ở `runs/h2_ktc/KTC.md`.

**Nhận xét:**
- Có thể viết: *trên test nhãn v4, DL lọc nhiều hơn TF-IDF 21,9 điểm phần trăm FP (KTC 95%: 20,0–23,8)*; *trên nhãn v2, DL + TF-IDF hơn TF-IDF 5,4 điểm (4,2–6,6)*. Cả hai khác biệt đều có KTC không chứa 0.
- Với ngưỡng cố định, "0 TP sót" ở test gốc kéo theo 0 sót trong mọi mẫu bootstrap (P = 1). Riêng DL + TF-IDF nhãn v4 có seed 1 sót 1 TP, nên chỉ 38,7% mẫu bootstrap có cả 5 seed đều 0 sót. Bootstrap theo mẫu test **không** nói được xác suất sót TP trên dữ liệu mới, vì ngưỡng do vài TP điểm thấp nhất trên val quyết định (xem H1 cho kiểm tra trên cách chia khác).
- Độ bất định theo seed (ĐLC ±1,5 đến ±12,4 điểm) lớn hơn độ bất định theo mẫu test (KTC rộng khoảng ±1–2 điểm). Vì vậy kết luận vẫn cần dựa trên nhiều seed.

**H9. Baseline công cụ có sẵn: CredSweeper (B3)** (`code/baseline_credsweeper.py` → `runs/h9_credsweeper/ket_qua.json`)

*Công cụ:* Samsung CredSweeper 1.20.0 (PyPI, license MIT), bộ lọc ML là model ONNX đi kèm gói (`ml_model.onnx`, 11,6 MB); không có file pickle nào được nạp. Cài bằng `pip install --no-deps credsweeper` rồi cài các phụ thuộc, **trừ** `twofish` (cần trình biên dịch C++, chỉ dùng để đọc Java keystore mã hoá Twofish; `pyjks` cài không kèm nó).

*Cách chấm:* chạy CredSweeper trên toàn bộ payload của mỗi incident (val + test), qua bước ML của nó (`post_processing`, ngưỡng ML ≈ 0 để lấy xác suất của mọi phát hiện). Điểm incident = xác suất ML cao nhất; phát hiện theo luật không dùng ML tính 1,0; không phát hiện gì thì 0. Ngưỡng: cao nhất giữ 100% TP trên val, giống B0–B2. Hai benchmark có cùng incident nên chỉ quét một lần (3.511 incident, 41 giây với 6 tiến trình). Vá nhỏ: `CredentialManager` gọi `multiprocessing.Manager()` chỉ để tạo một list rỗng, việc này treo trong tiến trình con trên Windows; script thay bằng list thường.

| Benchmark (test) | PR-AUC | TP có ít nhất 1 phát hiện | FP có ít nhất 1 phát hiện | Ngưỡng recall 100% (val) | TP sót | Giảm FP % |
|---|---|---|---|---|---|---|
| Nhãn v4 (211 TP, 1.736 FP) | 0,186 | 45,5% | 37,0% | 0 | 0 | **0,0** |
| Nhãn v2 (244 TP, 1.703 FP) | 0,193 | 42,6% | 37,3% | 0 | 0 | **0,0** |

Độ trễ CPU (1 luồng, gồm cả ML): trung bình 51 ms, trung vị 13 ms, p95 162 ms mỗi incident. Loại phát hiện có điểm cao nhất: không phát hiện 2.164 incident, `Token` 1.185, `Password` 72, `UUID` 32, `Key` 27, `Auth` 25.

**Nhận xét:**
- CredSweeper không phát hiện gì ở hơn một nửa TP (54,5% với nhãn v4): đó là dòng cấu hình thiết bị mạng (`snmp-server community`, hash Cisco type 7, `pre-shared-key`…) mà bộ luật của nó, viết cho mã nguồn, không bao phủ. Ngược lại, nó phát hiện ở 37% FP, phần lớn là chuỗi dạng `Token` trong phần session lập trình dán kèm.
- Vì vậy ở ràng buộc recall 100%, ngưỡng phải về 0 và **không lọc được FP nào** (giống B0). PR-AUC 0,19 chỉ hơn tỉ lệ TP (0,11) một chút.
- Đây là so sánh với một công cụ có sẵn trên **đúng bài toán của đề tài**, không phải đánh giá CredSweeper: công cụ được thiết kế để tìm bí mật trong mã nguồn, không cho cấu hình thiết bị mạng. Kết quả cho thấy bài toán cần mô hình học trên dữ liệu đúng miền (B2, DL).

**H10. Baseline LLM zero-shot (B4) và RQ2 một phần** (`code/baseline_llm.py` → `runs/h10_llm/`)

*Model:* Qwen2.5-7B-Instruct (Apache-2.0, kiểm tra trên thẻ model; revision `a09a3545`), chỉ tải `.safetensors` + file cấu hình/tokenizer (15 GB). Nạp **4-bit NF4** (bitsandbytes 0.50.2, MIT), tính bf16, chiếm 5,5 GB VRAM, vì GPU đang chạy song song 2 run huấn luyện. Prompt tiếng Anh, zero-shot (đầy đủ ở phụ lục C của báo cáo cuối kỳ): đưa các cửa sổ của incident (giống đầu vào HybridMIL), kênh, host đích, tên luật khớp; yêu cầu trả lời một từ LEAK hoặc BENIGN. Điểm = P(LEAK) từ logit của token đầu (`LE` / `B`). Ở 3.511 lần chấm, token có xác suất cao nhất luôn là một trong hai token này (LE 1.917, B 1.594). Prompt dài trung bình 834 token (tối đa 2.689).

*Đánh giá:* `pub_v4_cs2_n12000`, val 1.564 + test 1.947 incident; ngưỡng chọn trên val như mọi phương pháp khác.

| Ngưỡng | PR-AUC test | TP sót (test, 211 TP) | FP còn lại (1.736) | Giảm FP % |
|---|---|---|---|---|
| Recall 100% trên val (ngưỡng ≈ 0) | 0,488 (ROC-AUC 0,868) | **1** | 1.566 | **9,8** (KTC 95%: 8,4–11,2) |
| Recall 99% trên val | | 5 | 1.341 | 22,8 |
| 0,5 (nhãn LLM) | | 13 | 873 | 49,7 |

Điểm LLM theo loại nội dung (tỉ lệ P(LEAK) ≥ 0,5 trên test): TP do bộ sinh 98–100%, TP cấu hình công khai 81%, bảng kê 97%; nhưng FP cũng cao: SQL seed 89%, template Jinja 71%, đoạn cấu hình công khai bị v4 đổi thành FP 61%, tài liệu lệnh 35%, mã nguồn chứa regex 32%.

*Thời gian:* trung bình 1.928 ms, trung vị 862 ms, p95 5.361 ms mỗi incident trên GPU. Số này đo khi GPU chạy song song 2 run huấn luyện, phần đầu chạy batch 4 và phần cuối batch 1 (lần chạy batch 4 hết bộ nhớ GPU ở các prompt dài nhất, chạy tiếp từ cache với batch 1). Chỉ nên đọc như bậc độ lớn: chậm hơn HybridMIL (khoảng 0,1 giây mỗi incident trên CPU, C8) khoảng 10–20 lần, trên GPU và với model nặng gấp hơn 100 lần (7,6 tỉ so với 32 triệu tham số).

*Đo lại thời gian khi GPU rảnh (07/12/2026, `runs/h10_do_tre`):* `baseline_llm.py --gioi-han 200 --bs 1`, chỉ chạy LLM trên GPU, 200 incident đầu của val và test (prompt trung bình 862 token, gần với 834 token của toàn bộ test). Trên 200 incident test: **trung bình 351 ms, trung vị 285 ms, p95 742 ms** mỗi incident trên GPU (4-bit, batch 1, không tính thời gian nạp model). Như vậy LLM trên GPU chậm hơn HybridMIL trên CPU 4 luồng (96,6 ms trung bình, H4) khoảng 3–4 lần; số 1.928 ms ở trên bị đội lên vì GPU dùng chung. Điểm và ngưỡng của lần đo này chỉ tính trên 200 incident nên không dùng thay kết quả chính.

*RQ2 (một phần): LLM so với nhãn quy tắc v4 trên test.* Nhãn LLM = P(LEAK) ≥ 0,5. Bảng nhầm lẫn: LLM LEAK & quy tắc TP 198; LLM LEAK & quy tắc FP 873; LLM BENIGN & quy tắc TP 13; LLM BENIGN & quy tắc FP 863. **Cohen's κ = 0,156** (đồng thuận thấp). Đây là so với **nhãn quy tắc**, chưa phải nhãn người.

*Xem bằng mắt 20 ca bất đồng* (ngẫu nhiên, seed 11; `runs/h10_llm/bat_dong_xem_bang_mat.txt`):
- 10 ca LLM nói LEAK, quy tắc nói FP: **quy tắc đúng cả 10**. Gồm 4 tài liệu lệnh có placeholder (`<secret>`, `[string]`), 2 template Jinja, 3 SQL seed với email `@example.com`, 1 fixture trong mã nguồn Go. LLM bị đánh lừa bởi hình dạng bí mật (hash `$6$…`, `password 7 …`) mà không để ý ngữ cảnh "giá trị mẫu".
- 10 ca LLM nói BENIGN, quy tắc nói TP: **quy tắc đúng 4** (cấu hình do bộ sinh có hash và community thật: `pub-006343`, `pub-006119`; cấu hình NetConfigQA có community và IP nội bộ: `pub-006278`, `pub-007070`). LLM bỏ qua vì phía trước có tài liệu chứa placeholder. **6 ca còn lại nhãn quy tắc đáng ngờ:** đều là file test parser batfish (`bgp-policy-from-neighbor`, `asa-nested-network-object-group`, `route-policy-done`, `vrrp-a-enabled`, `bgp_warn`), không có bí mật, chỉ có IP RFC 1918 kiểu `10.0.0.1`, nên nhãn v4 vẫn coi là TP. Theo nghĩa "dữ liệu của hạ tầng thật", LLM có lý ở các ca này.

**Nhận xét:**
- **LLM zero-shot không dùng được cho bài toán này ở ràng buộc recall 100%:** ngưỡng phải hạ về gần 0 (một TP val có P(LEAK) gần 0) mà vẫn sót 1 TP test, chỉ lọc được 9,8% FP. Ở ngưỡng 0,5 lọc được 49,7% FP nhưng sót 13 TP. So với DL (97,5% giảm FP, 0 sót) và TF-IDF (75,6%, 0 sót), LLM kém xa, và chậm hơn nhiều.
- LLM thiên về LEAK khi thấy bất kỳ chuỗi trông giống bí mật nào (SQL seed, template), và đôi khi bỏ qua TP khi đầu payload là tài liệu có placeholder. Prompt zero-shot chưa được tinh chỉnh; few-shot hoặc fine-tune có thể tốt hơn, nhưng không làm trong đề tài này.
- κ thấp (0,156) không có nghĩa nhãn quy tắc sai nhiều: trong 20 ca bất đồng, quy tắc đúng 14. Nhưng 6 ca đáng ngờ đều cùng một nhóm (file test batfish có IP nội bộ được v4 giữ là TP), trùng với nhóm TP mà DL sót ở H1. Đây là điểm yếu cụ thể nhất của quy tắc nhãn v4.
- Sự cố khi chạy: lần đầu, `transformers` tự tải "hub kernel" `kernels-community/liger-kernels` (266 KB mã Python) từ Hugging Face về cache và import một phần trước khi lỗi vì thiếu `triton`, do script mới chưa đặt `USE_HUB_KERNELS=NO` như `model.py`. Đã xoá bản tải về và thêm biến này vào `baseline_llm.py`; lần chạy chính thức không tải kernel nào. Khi kiểm tra cache cũng thấy hai kernel `activation`, `rotary` tải ngày 03/12/2026 (trước khi tắt ở mục 9 ngày 03/12), trái với ghi chú cũ rằng chưa có kernel nào được tải.

**H3. Hãng chưa thấy thứ hai, và thêm seed cho Juniper** (`code/tong_quat_hoa.py --them-tfidf`; run `runs/h3_juniper_v4_s{3,4}`, `runs/h3_huawei_v4_s{2026,1,2}`)

*Thiết lập:*
- **Juniper:** thêm seed 3 và 4 trên `pub_v4_cs2_n12000_c7` (giống N5), đủ 5 seed.
- **Hãng thứ hai: Huawei.** `--n 12000 --nhan-v4 --cua-so-v2 --cfg-da-hang --giu-rieng-hang huawei` → `data/processed/h3_v4_cs2_huawei` (train 8.254 / val 1.559 / test 2.187 incident; test 534 TP). Cần `--cfg-da-hang` để có Huawei thật. Mọi cấu hình Huawei (23 file) và bộ sinh `huawei_vrp` chỉ nằm trong test. Test có **329 TP Huawei** (≥ 50 nên không cần thay bằng `cisco_ios`), nhưng chỉ 6 TP trong số đó là cấu hình Huawei thật công khai; 323 TP còn lại do bộ sinh `huawei_vrp` tạo. Benchmark này khác benchmark chính ở cờ `--cfg-da-hang`, nên chỉ so trong nội bộ thiết lập.
- 3 seed (2026, 1, 2), `evaluate.py --ket-hop`, rồi `tong_quat_hoa.py --them-tfidf`. Tổng TP sót và giảm FP tính lại khớp `ket_qua.json` ở mọi run.

**Bảng H3.** Mỗi ô: TP sót của hãng chưa thấy / TP sót tổng / giảm FP %.

| Hãng chưa thấy | Seed | TP của hãng (test) | DL | TF-IDF (B2) | DL + TF-IDF |
|---|---|---|---|---|---|
| Juniper | 2026 (N5) | 308 | 0 / 1 / 96,7 | 0 / 0 / 97,6 | 1 / 1 / 98,9 |
| | 1 (N5) | 308 | 0 / 0 / **22,1** | 0 / 0 / 97,6 | 1 / 1 / 98,5 |
| | 2 (N5) | 308 | 0 / 0 / 82,6 | 0 / 0 / 97,6 | 1 / 1 / 98,8 |
| | 3 | 308 | **1** / 2 / 98,4 | 0 / 0 / 97,6 | 1 / 2 / 98,9 |
| | 4 | 308 | 0 / 0 / 94,6 | 0 / 0 / 97,6 | 0 / 0 / 98,4 |
| | **5 seed** | | sót hãng 1 lượt, sót tổng 3 lượt / **78,9 ± 32,3** (22,1–98,4) | 0 / 0 / 97,6 | sót hãng 4 lượt / 98,7 ± 0,2 |
| Huawei | 2026 | 329 | 0 / 0 / 95,0 | 0 / 0 / 96,4 | 0 / 0 / 96,6 |
| | 1 | 329 | 0 / **3** / 98,8 | 0 / 0 / 96,4 | 0 / 0 / 98,7 |
| | 2 | 329 | 0 / **1** / 98,6 | 0 / 0 / 96,4 | 0 / 0 / 97,3 |
| | **3 seed** | | sót hãng 0, sót tổng 4 lượt / 97,5 ± 2,1 | 0 / 0 / 96,4 | **0 / 0 / 97,5 ± 1,1** |

- TP bị DL sót: Juniper seed 3: `pub-002554` (file test Junos của batfish, cũng là TP mà DL + TF-IDF sót ở N5) và `pub-011336` (Palo Alto, cũng sót ở N5 seed 2026). Huawei seed 1: `pub-005289`, `pub-006715`, `pub-004604`; seed 2: `pub-004604`. Cả 4 đều là file cấu hình batfish **không phải Huawei** (hãng đã thấy khi huấn luyện), cùng loại TP với H1.
- Điểm DL thấp nhất của TP Huawei là 0,9993: các TP Huawei rất dễ nhận ra, vì 323/329 là cấu hình do bộ sinh (có `irreversible-cipher`, `local-user … password`, `snmp-agent community`), định dạng khác hẳn mọi FP.

**Trả lời câu hỏi:**
- *Độ bất ổn của DL trên hãng chưa thấy là riêng Juniper hay chung?* Trên Huawei, DL **không** bất ổn như Juniper (giảm FP 95,0–98,8% so với 22,1–98,4%) và không sót TP Huawei nào. Nhưng thiết lập Huawei dễ hơn hẳn: TP Huawei gần như đều do bộ sinh tạo, nên kiểm tra này chưa đủ để nói độ bất ổn chỉ riêng Juniper. Với 5 seed, độ bất ổn của DL trên Juniper vẫn còn (ĐLC 32 điểm, một seed 22,1%).
- *TF-IDF có ổn định hơn ở hãng thứ hai không?* Có. TF-IDF 0 sót ở cả hai hãng (97,6% Juniper, 96,4% Huawei). DL + TF-IDF ổn định về giảm FP ở cả hai hãng (98,4–98,9% và 96,6–98,7%); trên Huawei nó 0 sót ở cả 3 seed, trên Juniper sót 1 TP Juniper ở 4/5 seed.
- Ở cả hai thiết lập, TP mà DL sót đều là file test batfish của **hãng đã thấy**, không phải TP của hãng chưa thấy. Điều này khớp với H1: điểm yếu chính là nhóm TP ranh giới do quy tắc nhãn v4 tạo ra, không phải khả năng tổng quát hoá sang cú pháp mới.

**H4. Payload dài và độ trễ trên checkpoint chính thức** (`runs/h4_vodai_v4_s{2026,1,2}`, `runs/h4_do_tre_{thuong,vodai}/do_tre.json`)

*Benchmark payload dài:* `--n 12000 --nhan-v4 --cua-so-v2 --vo-dai` → `data/processed/h4_v4_cs2_vodai` (train 8.451 / val 1.607 / test 1.942; test 268 TP). Độ dài payload (`thong_ke_do_dai.json`): trung vị **4.298 ký tự** (benchmark chính: 1.371), p90 189.118, tối đa 404.195; riêng `llm_api` trung vị 93.073. Lưu ý: `--vo-dai` đổi bộ sinh nên đây là **tập incident khác** benchmark chính, không phải cùng incident với payload dài hơn.

*Kết quả phân loại (cấu hình chính thức, 3 seed, test 268 TP / 1.674 FP):*

| Phương pháp | TP sót (2026/1/2) | Giảm FP % (2026 / 1 / 2) | TB ± ĐLC |
|---|---|---|---|
| B1 vector luật | 1/1/1 | 44,7 | 44,7 |
| B2 TF-IDF | 0/0/0 | 77,8 | 77,8 |
| DL | **1/1/1** | 92,6 / 90,7 / 96,5 | 93,3 ± 2,9 |
| DL + TF-IDF | 0/0/0 | 82,5 / 81,2 / 95,5 | 86,4 ± 7,9 |

TP bị DL sót đều là file test batfish (`pub-003143` ở seed 2026 và 1, điểm 0,002 và 0,001; `pub-009261` ở seed 2). PR-AUC của DL 0,995–0,997.

*Benchmark có lưu toàn bộ payload không?* **Không.** `build_public_bench.py` chỉ lưu 12.000 ký tự đầu vào trường `text` (cửa sổ và vector luật thì tính trên toàn văn). Vì vậy độ trễ đầu-cuối đo trên benchmark cũ chỉ là trên ≤ 12.000 ký tự: trên test của benchmark chính, 37/500 incident cắt lại ra cửa sổ khác benchmark vì payload đã bị cắt. Đã thêm cờ **`--giu-toan-van`** (mặc định giữ hành vi cũ) và dựng lại `h4_v4_cs2_vodai_toanvan`: so với `h4_v4_cs2_vodai`, **0 incident khác** về id, nhãn, cửa sổ hay vector luật ở cả 3 split; chỉ khác trường `text` (tối đa 404.195 ký tự). Khi đo trên bản này, cửa sổ cắt lại khớp benchmark ở 500/500 incident.

*Độ trễ* (`code/xuat_onnx.py --cua-so-v2 --threads 4 --n 500`, checkpoint chính thức `runs/n2_v4_cs2_s2026/best`, batch 1, bỏ 5 lần đầu; ms/incident: TB / trung vị / p95). Thêm vào script: độ dài payload thực sự đưa vào, số cửa sổ, và độ trễ theo nhóm độ dài.

| Test | Payload (trung vị / p90 / max ký tự) | Cửa sổ TB | Chỉ model ONNX | Chỉ model PyTorch CPU | Đầu-cuối ONNX |
|---|---|---|---|---|---|
| Benchmark chính (`pub_v4_cs2_n12000`, cắt 12.000) | 1.410 / 9.635 / 12.000 | 2,51 | 94,0 / 76,9 / 208,0 | 84,0 / 71,2 / 177,3 | **96,6 / 81,3 / 211,9** |
| Payload dài toàn văn (`h4_v4_cs2_vodai_toanvan`) | 4.509 / 198.000 / 384.502 | 2,56 | 96,1 / 76,7 / 222,3 | 86,0 / 73,1 / 191,5 | **230,9 / 138,4 / 737,8** |

Đầu-cuối trên payload dài, theo nhóm độ dài: < 10 KB (301 incident) 105,9 / 92,6 / 223,9; 10–100 KB (97) 231,7 / 222,6 / 361,8; **> 100 KB (97) 618,1 / 600,9 / 954,5**. Điểm ONNX lệch PyTorch tối đa 3·10⁻⁷ và 5·10⁻⁷.

**Nhận xét:**
- Trên payload dài, DL vẫn giảm FP nhiều hơn TF-IDF (93,3% so với 77,8%) nhưng **sót 1 TP ở cả 3 seed** (file test batfish), trong khi TF-IDF và DL + TF-IDF không sót. Kết quả này nhất quán với H1: TP ranh giới loại batfish là điểm yếu của DL.
- Thời gian chạy model gần như không đổi theo độ dài payload (vì chỉ đọc ≤ 8 cửa sổ). Phần tăng thêm nằm ở quét regex và giải escape trên toàn văn: với payload > 100 KB, đầu-cuối khoảng 0,6 giây trung bình, 0,95 giây ở p95, trên 4 luồng CPU. Vẫn dùng được cho chế độ shadow, nhưng cần lưu ý nếu đặt trên đường đi đồng bộ của request.
- Độ trễ đo khi GPU đang chạy song song 4 run huấn luyện (H11, H5), nên CPU không rảnh hoàn toàn. Số ở benchmark chính (96,6 ms đầu-cuối) gần với C8 (104,7 ms, checkpoint khác).
- Đây là độ trễ đo trên payload dài **thật sự**, không chỉ 12.000 ký tự đầu; hạn chế "độ trễ đo trên checkpoint khác" và "chưa đo trên payload hàng trăm KB" đã được xử lý.

**H11. Giai đoạn 1 với Samsung CredData** (`code/creddata_doc.py`, `build_aux.py --creddata`, `runs/gd1_ettin-encoder-32m_creddata`, `runs/h11_creddata_v4_s{2026,1,2}`)

*Tải dữ liệu (người dùng đồng ý ngày 06/12/2026):* clone `Samsung/CredData` vào `data/raw/creddata`. License của repo là **Apache-2.0** (`HOAN_THIEN_12_12.md` ghi MIT là chưa đúng); mỗi file mã nguồn theo license của repo gốc. Đã đọc toàn bộ `download_data.py` và các file nó gọi (`meta_row.py`, `constants.py`, `obfuscate_creds.py`): script chỉ `git init` + `git fetch --depth 1 <commit>` các repo công khai trong `snapshot.json`, chép file có trong `meta/*.csv` và làm mờ giá trị bí mật; không chạy mã tải về, không nạp pickle. Chạy bằng Python của `.venv`, thư mục làm việc `data/raw/creddata` (cần thêm gói `pybase62`).

*Sự cố:* trên Windows, script gốc không chạy hết: `git checkout` hỏng ở các repo có đường dẫn dài hơn 260 ký tự và có tên file chứa `<`, `>`; khi chạy lại, `rmtree` lỗi theo (`FileExistsError`). Phần tải (`git fetch`) vẫn đúng. Vì vậy viết `code/creddata_doc.py`: dùng lại thư mục `tmp/<repo_id>` của script gốc, fetch các repo còn thiếu theo đúng cách đó, rồi **đọc file bằng `git ls-tree` / `git cat-file`** (không checkout ra đĩa, không chạy gì trong repo), khớp FileID = sha256(đường dẫn)[:8] như script gốc. Lấy dòng có nhãn T/F (bỏ X) kèm 2 dòng ngữ cảnh mỗi bên, và **làm mờ giá trị** [ValueStart, ValueEnd) bằng ký tự ngẫu nhiên cùng loại cho **cả T và F** (để cách làm mờ không lộ nhãn). Kết quả: 325/337 repo (12 repo upstream không còn commit: "not our ref"), **54.795 dòng** (T 14.255, F 40.540; bỏ 3.903 dòng X).

*Dữ liệu giai đoạn 1:* `build_aux.py --prowl 150000 --issue 100000 --creddata --out data/processed/aux_gd1_daydu_creddata`. Các nguồn cũ lấy mẫu **y hệt** `aux_gd1_daydu` (CredData đọc sau cùng; số mẫu từng nguồn và split khớp), thêm CredData chia train/val **theo repo nguồn** (băm mã repo, 10% val): train 52.706 (TP 13.946), val 2.089 (TP 309). Không đánh dấu ⟦ ⟧ quanh giá trị, vì tỉ lệ dòng có vị trí giá trị lệch nhiều giữa hai nhãn (F 28%, T 90%): đánh dấu sẽ lộ nhãn. Lưu ý: Prowl có một phần dữ liệu gốc CredData; `build_aux.py` đã dành phần đó cho val/test của Prowl, nên có thể có trùng giữa train CredData và val Prowl (chỉ ảnh hưởng việc chọn checkpoint giai đoạn 1).

*Huấn luyện:* giai đoạn 1 giống mốc (2.000 bước, batch 16, 1 cửa sổ/mẫu), 8,1 phút. Giai đoạn 2: cấu hình chính thức trên `pub_v4_cs2_n12000`, `--init runs\gd1_ettin-encoder-32m_creddata\best` (nạp 80/80 tham số), 3 seed, `--ket-hop`. So với N2 cùng seed (giai đoạn 1 cũ).

| Giai đoạn 1 | Seed | DL PR-AUC | DL TP sót | DL giảm FP % | DL + TF-IDF: sót / giảm FP % |
|---|---|---|---|---|---|
| Cũ (`gd1_…_daydu`, N2) | 2026 | 0,9984 | 0 | 98,6 | 0 / 88,5 |
| | 1 | 0,9982 | 0 | 97,5 | 1 / 98,1 |
| | 2 | 0,9982 | 0 | 98,4 | 0 / 92,4 |
| | **TB** | 0,9983 | **0/0/0** | **98,2 ± 0,6** | 93,0 ± 4,8 |
| Mới (+ CredData) | 2026 | 0,9980 | 0 | 96,0 | 0 / 80,8 |
| | 1 | 0,9981 | 0 | 98,4 | 0 / 96,5 |
| | 2 | 0,9970 | **1** (`pub-011532`) | 98,3 | 0 / 79,8 |
| | **TB** | 0,9977 | 0/0/1 | 97,6 ± 1,4 | 85,7 ± 9,4 |

**Kết luận: đã thử, không giữ.** Tiêu chí giữ (0 TP sót ở cả 3 seed **và** giảm FP trung bình tốt hơn N2) không đạt: giai đoạn 1 có CredData sót 1 TP ở seed 2 (`pub-011532`, file test batfish đã gặp ở N2/N3) và giảm FP trung bình thấp hơn (97,6% so với 98,2%). Cấu hình chính thức giữ nguyên. Giống Phần 4 (Prowl lớn), thêm dữ liệu giai đoạn 1 không giúp ở bài toán này: TP khó là đoạn cấu hình ranh giới, còn dữ liệu giai đoạn 1 là dòng mã nguồn.

**H5. mmBERT-base thêm 2 seed** (`runs/h5_mmbert_v4_s{1,2}`, cùng cấu hình với N6: `--encoder models\mmBERT-base --init runs\gd1_mmBERT-base_daydu\best`, benchmark `pub_v4_cs2_n12000`, `--ket-hop`)

| Backbone | Seed | DL PR-AUC | DL TP sót | DL giảm FP % | DL + TF-IDF: sót / giảm FP % |
|---|---|---|---|---|---|
| ettin-encoder-32m (N2) | 2026 | 0,9984 | 0 | 98,6 | 0 / 88,5 |
| | 1 | 0,9982 | 0 | 97,5 | 1 / 98,1 |
| | 2 | 0,9982 | 0 | 98,4 | 0 / 92,4 |
| | **TB** | 0,9983 | **0/0/0** | **98,2 ± 0,6** | 93,0 ± 4,8 |
| mmBERT-base | 2026 (N6) | 0,9967 | 0 | 94,6 | 0 / 93,1 |
| | 1 | 0,9972 | 0 | 95,3 | 0 / 96,0 |
| | 2 | 0,9980 | 0 | 97,8 | 0 / 95,7 |
| | **TB** | 0,9973 | **0/0/0** | 95,9 ± 1,7 | **0/0/0**, 95,0 ± 1,6 |

- mmBERT-base không sót TP nào ở cả 3 seed, nhưng giảm FP thấp hơn ettin-32m ở **từng** seed (chênh −4,0; −2,2; −0,6 điểm; trung bình −2,3). Kết luận của N6 giữ nguyên: backbone lớn không tốt hơn khi cửa sổ và nhãn đã đúng.
- Kết hợp DL + TF-IDF với mmBERT ổn định hơn với ettin (0 sót ở cả 3 seed, 95,0 ± 1,6% so với 93,0 ± 4,8% và 1 sót ở seed 1), nhưng vẫn thấp hơn DL ettin một mình (98,2%).
- Chỉ đo trên cách chia gốc; chưa chạy mmBERT trên 3 cách chia mới của H1.
- Thời gian: seed 2 chạy một mình mất 42,9 phút cả huấn luyện lẫn đánh giá (1,37 giây/bước). Seed 1 mất 223 phút vì 36 phút đầu chạy cùng seed 2. Hai run mmBERT-base chạy cùng lúc làm GPU 16 GB gần đầy bộ nhớ và gần như đứng yên, nên run seed 2 đầu tiên bị dừng sau 21 phút và chạy lại sau seed 1 (ghi trong `runs/log_h5_mmbert_v4_s2.txt`).

#### K. Chốt kết quả trên tập test giữ kín (tuần 5, `CHOT_KET_QUA_13_12.md`)

**K0. Quy trình viết trước** (`docs/quy_trinh_chot.md`, commit `19bc65a`, 07/12/2026 10:44, push trước mọi thí nghiệm của đợt K)

Ghi trước: tập dev (cách chia cũ, chia1–3) và tập giữ kín (chia4–6); 12 phương pháp ứng viên; luật chọn (tổng TP sót nhỏ nhất trên 4 tập dev, rồi giảm FP trung bình cao nhất); định nghĩa nhãn v5; đúng các số sẽ báo ở K4; cam kết K4 chạy một lần.

**K1. Dựng 3 tập giữ kín** (`--n 12000 --cua-so-v2 --nhan-v4 --muoi-chia chia{4,5,6}` → `data/processed/k1_v4_chia{4,5,6}`; kiểm tra bằng `code/k1_kiem_tra_giu_kin.py`, chỉ đọc kích thước và trường `group`)

Log dựng (có in số TP từng split) ghi vào `runs/k1_log/` và **không mở**. Không xem `stats.json`, `v4_doi_nhan.jsonl`, `examples/` của các tập này.

| Tập giữ kín | train | val | test | file cfg trong test | chung với test cũ / chia1 / chia2 / chia3 | cfg ở cả train/val và test |
|---|---|---|---|---|---|---|
| chia4 | 8.395 | 1.572 | 2.033 | 78 | 7 / 11 / 11 / 6 | 0 |
| chia5 | 8.448 | 1.993 | 1.559 | 96 | 12 / 17 / 12 / 16 | 0 |
| chia6 | 7.746 | 2.192 | 2.062 | 83 | 10 / 15 / 14 / 10 | 0 |

Cả 3 lần dựng chạy xong không lỗi (khoảng 3 phút mỗi lần, chạy song song). Số file cấu hình chung với test của các tập dev (6–17) đúng mức trùng ngẫu nhiên như H1. Không có rò rỉ nhóm nguồn giữa train/val và test. Bản nhãn v5 của chia4–6 sẽ dựng ở K3.

**K2. Ensemble, lưới an toàn, lề ngưỡng (chỉ trên 4 tập dev, nhãn v4)** (`code/ket_hop_nang_cao.py` → `runs/k2_diem/` (điểm val/test), `runs/k2_bang_v4/BANG.md`, hình `docs/hinh/an_toan_nguong.png`)

*Cách làm:* chấm lại điểm DL trên val và test cho 14 run có sẵn (N2 5 seed; H1 nhãn v4 3 seed × 3 cách chia), TF-IDF tính lại giống `evaluate.py`. Kiểm tra: ngưỡng, TP sót và FP còn lại của DL, TF-IDF và DL + TF-IDF tính lại **khớp `ket_qua.json` ở cả 14 run** (42/42 dòng kiểm tra). 12 phương pháp đúng như định nghĩa ở `docs/quy_trinh_chot.md` mục 3; ngưỡng luôn chọn trên val. Phương pháp một seed: TP sót theo seed 2026/1/2; "tổng TP sót" cộng trung bình 3 seed của mỗi tập.

| Phương pháp | cũ: sót / giảm FP | chia1 | chia2 | chia3 | **Tổng TP sót** | Đơn vị có 0 sót | **Giảm FP TB** |
|---|---|---|---|---|---|---|---|
| TFIDF | 0 / 75,6 | 3 / 97,8 | 1 / 98,1 | 0 / 97,6 | 4 | 2/4 | 92,3 |
| DL (1 seed) | 0/0/0 / 98,2 ± 0,6 | 1/0/1 / 94,4 ± 2,7 | 7/3/2 / 99,2 ± 0,2 | 3/3/2 / 99,0 ± 0,8 | 7,33 | 4/12 | 97,7 |
| DL+TFIDF (1 seed) | 0/1/0 / 93,0 ± 4,8 | 2/3/2 / 97,7 | 8/8/4 / 99,3 | 2/3/0 / 98,6 ± 0,9 | 11,00 | 3/12 | 97,1 |
| DL_ens (3 seed) | 1 / 98,7 | 1 / 97,1 | 4 / 99,1 | 2 / 99,3 | 8 | 0/4 | **98,6** |
| DL_ens+TFIDF | 0 / 96,9 | 2 / 97,6 | 6 / 99,3 | 1 / 99,0 | 9 | 1/4 | 98,2 |
| HOAC(DL_ens,TFIDF) | 0 / 75,6 | 1 / 96,9 | 1 / 98,1 | 0 / 97,4 | 2 | 2/4 | 92,0 |
| DL_ens@le0.5 | 0 / 97,9 | 0 / 92,4 | 2 / 99,0 | 2 / 98,8 | 4 | 2/4 | 97,0 |
| DL_ens@le0.2 | 0 / 91,9 | 0 / 53,9 | 1 / 98,1 | 2 / 98,1 | 3 | 2/4 | 85,5 |
| **DL_ens@le0.1** (được chọn) | 0 / 63,2 | 0 / **17,7** | 0 / 97,4 | 0 / 97,0 | **0** | **4/4** | 68,8 |
| HOAC(DL_ens@le0.5,TFIDF) | 0 / 75,6 | 0 / 92,3 | 1 / 98,1 | 0 / 97,4 | 1 | 3/4 | 90,8 |
| HOAC(DL_ens@le0.2,TFIDF) | 0 / 72,8 | 0 / 53,9 | 1 / 97,8 | 0 / 97,2 | 1 | 3/4 | 80,4 |
| HOAC(DL_ens@le0.1,TFIDF) | 0 / 51,7 | 0 / 17,7 | 0 / 97,4 | 0 / 96,7 | 0 | 4/4 | 65,9 |

Test của các tập dev: cũ 211 TP / 1.736 FP; chia1 303 / 1.431; chia2 261 / 1.612; chia3 298 / 1.551.

**Nhận xét:**
- **Ensemble 3 seed giảm dao động nhưng không giảm TP sót.** Trên cách chia cũ (5 seed): DL một seed giảm FP 97,5 ± 1,5% (thấp nhất 95,0%); ensemble của mọi tổ hợp 3/5 seed: 98,2 ± 0,3% (thấp nhất 97,8%). Qua 4 tập dev, ĐLC giảm FP theo đơn vị 1,0 điểm (ensemble) so với 2,4 (một seed). Nhưng DL_ens vẫn sót 8 TP (0/4 tập có 0 sót), ngang DL một seed (7,33). Trên cách chia cũ, 3/10 tổ hợp ensemble sót 1 TP (`pub-004460`) dù cả 5 seed riêng lẻ đều 0 sót: trung bình điểm có thể đẩy một TP xuống dưới ngưỡng mới.
- **Lưới an toàn HOAC(DL_ens, TFIDF)** giảm TP sót từ 8 (DL_ens) và 4 (TF-IDF) xuống 2, nhưng giảm FP bị kéo về mức TF-IDF ở cách chia cũ (75,6%). Hai TP còn sót là `pub-006767` (bảng kê thiết bị không luật nào khớp, H1) và `pub-010569` (chia2).
- **Lề cho ngưỡng** giảm TP sót đều đặn (4 → 3 → 0 khi α = 0,5 → 0,2 → 0,1) nhưng giảm FP sụp mạnh và rất không đều: với α = 0,1 ngưỡng chỉ còn 0,002–0,02; chia1 chỉ còn 17,7% FP được lọc. Lý do: ở chia1 rất nhiều FP có điểm DL trong khoảng 0,004–0,04, nên chỉ cần hạ ngưỡng 10 lần là giữ gần hết.
- **Không phương pháp nào vừa 0 sót vừa giảm FP cao trên cả 4 tập dev.** Đường biên rõ: muốn tổng TP sót = 0 thì giảm FP trung bình chỉ còn 66–69%; chấp nhận 1–2 TP sót trên 4 tập thì đạt 91–92% (HOAC); chấp nhận 7–8 thì 97–99% (DL, DL_ens).
- **Luật chọn (K0, mục 4) chọn `DL_ens@le0.1`:** hai phương pháp đạt tổng TP sót nhỏ nhất (0) là `DL_ens@le0.1` (68,8%) và `HOAC(DL_ens@le0.1,TFIDF)` (65,9%); chọn phương pháp có giảm FP cao hơn. Đây là phương pháp thiên hẳn về an toàn: giảm FP trung bình thấp hơn TF-IDF đơn lẻ (92,3%) và dao động 17,7–97,4% giữa các cách chia.
- **Cảnh báo về thiên lệch chọn:** α = 0,1 được chọn trong 3 giá trị trên chính 4 tập dev, và "0 sót" trên dev có một phần là do chọn. Tập giữ kín (K4) mới cho biết nó có giữ được 0 sót trên dữ liệu chưa thấy hay không.

**K3. Nhãn v5 theo nguồn** (`build_public_bench.py --nhan-v5`; `runs/k3_v5_<chia>_s{2026,1,2}`, bảng `runs/k3_bang_v5/BANG.md`, hình `docs/hinh/an_toan_nguong_v5.png`, 20 mẫu xem bằng mắt `runs/k3_log/mau_xem_bang_mat.md`)

*Quy tắc* (viết trước khi cài, `docs/quy_trinh_chot.md` mục 5): v5 = v4 + đoạn cấu hình lấy từ file kiểm thử của batfish (đường dẫn `batfish_configs/projects/…/src/test/resources/…`) mà **không có giá trị bí mật** (cùng định nghĩa với v4) là FP, bất kể có IP RFC 1918 hay không. Chỉ dùng đường dẫn nguồn; không dùng điểm model. Cài giống v4: chỉ đổi nhãn khi ghi ra.

*Kiểm tra cài đặt:* dựng lại `--nhan-v4` bằng code mới: `train/val/test.jsonl` và `v4_doi_nhan.jsonl` **giống hệt từng byte** với `pub_v4_cs2_n12000`. Mỗi benchmark v5 có cùng 12.000 incident với bản v4 tương ứng (0 incident khác nội dung, cửa sổ, vector luật); chỉ khác nhãn, và chỉ theo chiều TP → FP.

| Cách chia (dev) | TP → FP do v5 (train / val / test) | Test TP v4 → v5 |
|---|---|---|
| cũ | 44 (30 / 10 / 4) | 211 → 207 |
| chia1 | 50 (35 / 7 / 8) | 303 → 295 |
| chia2 | 44 (29 / 6 / 9) | 261 → 252 |
| chia3 | 48 (35 / 8 / 5) | 298 → 293 |

Mọi đoạn bị đổi đều thuộc `cfg_cong_khai:batfish_configs`. **Xem bằng mắt 20 mẫu ngẫu nhiên** (seed 17, trộn 4 cách chia): 20/20 đúng định nghĩa: đều là fixture kiểm thử parser (hostname là tên bài test: `nxos_bgp_med_no`, `static-route-overwrite`, `ios-vrf-leaking`…), không có giá trị bí mật, chỉ có IP nội bộ kiểu `10.0.0.1`. Hai trong 20 mẫu (`pub-003877` chia2, `pub-008913` chia3) là TP mà DL từng sót ở H1; đây là nhóm ranh giới mà v5 nhắm tới, nhưng quy tắc được viết theo nguồn, không theo danh sách TP bị sót.

*Kết quả (12 run, cấu hình chính thức, 14–18 phút mỗi run, 4 run song song; điểm tính lại khớp `ket_qua.json` 36/36):*

| Phương pháp | cũ: sót / giảm FP | chia1 | chia2 | chia3 | **Tổng TP sót** | Đơn vị có 0 sót | **Giảm FP TB** |
|---|---|---|---|---|---|---|---|
| TFIDF | 2 / 98,3 | 3 / 98,0 | 1 / 98,0 | 0 / 98,3 | 6 | 1/4 | 98,1 |
| DL (1 seed) | 5/1/1 / 99,6 ± 0,3 | 4/4/4 / 99,3 ± 0,2 | 2/2/3 / 99,5 ± 0,3 | 0/0/0 / 99,1 ± 1,1 | 8,67 | 3/12 | 99,4 |
| DL+TFIDF (1 seed) | 4/1/1 / 99,4 | 3/3/3 / 98,4 | 1/1/3 / 98,8 | 0/0/0 / 99,0 | 6,67 | 3/12 | 98,9 |
| DL_ens | 1 / 99,8 | 4 / 99,4 | 2 / 99,7 | 0 / 99,7 | 7 | 1/4 | **99,6** |
| DL_ens+TFIDF | 3 / 99,7 | 3 / 98,5 | 2 / 99,1 | 0 / 99,3 | 8 | 1/4 | 99,2 |
| HOAC(DL_ens,TFIDF) | 1 / 98,2 | 2 / 97,9 | 1 / 98,0 | 0 / 98,1 | 4 | 1/4 | 98,1 |
| DL_ens@le0.5 | 1 / 99,7 | 2 / 98,6 | 1 / 99,4 | 0 / 99,2 | 4 | 1/4 | 99,2 |
| DL_ens@le0.2 | 1 / 99,5 | 1 / 97,7 | 1 / 99,1 | 0 / 98,1 | 3 | 1/4 | 98,6 |
| **DL_ens@le0.1** (được chọn) | 1 / 99,2 | 0 / 95,7 | 1 / 98,3 | 0 / 96,2 | **2** | 2/4 | 97,3 |
| HOAC(DL_ens@le0.5,TFIDF) | 1 / 98,2 | 2 / 97,8 | 1 / 98,0 | 0 / 98,1 | 4 | 1/4 | 98,0 |
| HOAC(DL_ens@le0.2,TFIDF) | 1 / 98,2 | 1 / 97,5 | 1 / 98,0 | 0 / 97,6 | 3 | 1/4 | 97,8 |
| HOAC(DL_ens@le0.1,TFIDF) | 1 / 98,2 | 0 / 95,6 | 1 / 97,8 | 0 / 96,0 | 2 | 2/4 | 96,9 |

**Nhận xét:**
- v5 là **định nghĩa bài toán khác, hẹp hơn** (file kiểm thử phần mềm không có bí mật không còn là "lộ hạ tầng"), không phải sửa nhãn cho model đẹp hơn. Kết quả v4 và v5 trình bày song song.
- Với v5, mọi phương pháp giảm FP cao và ổn định hơn (TF-IDF 98,1 ± 0,2%; DL_ens 99,6%). Lề α = 0,1 không còn làm sụp giảm FP như ở v4 (97,3% so với 68,8%): TP val điểm thấp nhất không còn là file test batfish nên ngưỡng gốc cao hơn, nhân 0,1 vẫn đủ lọc FP.
- **Nhưng v5 không làm hết TP sót.** Không phương pháp nào có tổng 0 trên 4 tập dev (nhỏ nhất là 2). Các TP còn sót: `pub-006767` (bảng kê thiết bị không luật nào khớp, đã biết từ H1, chỉ lề α = 0,1 giữ được), và vài file test batfish vẫn là TP vì đoạn có giá trị trông như bí mật (ví dụ `pub-011532`, `pub-008362`), cùng 3 TP khác mà DL một seed sót ở chia1. Nhóm ranh giới vẫn còn, chỉ nhỏ hơn.
- **Luật chọn (K0) cho v5 cũng chọn `DL_ens@le0.1`** (tổng 2 TP sót, giảm FP 97,3%; `HOAC(DL_ens@le0.1,TFIDF)` cũng 2 sót nhưng 96,9%).

**K4. Kết quả trên tập test giữ kín** (chạy một lần, 07/12/2026 11:50–13:08; `runs/k4_<nhãn>_chia<k>_s{2026,1,2}`, bảng `runs/k4_bang_v4/BANG_K4.md`, `runs/k4_bang_v5/BANG_K4.md`, chi tiết và bootstrap `runs/k4_bang_<nhãn>/BANG.md`, KTC theo run `runs/k4_bang_<nhãn>/khoang_tin_cay/KTC.md`)

*Thực hiện:* 18 run (9 v4, 9 v5), cấu hình chính thức mục 2 của `docs/quy_trinh_chot.md`, 4 run song song, 18/18 xong không lỗi, **không chạy lại run nào**. Điểm val/test chấm lại khớp `ket_qua.json` 54/54. Phương pháp đăng ký trước (cả v4 và v5): **`DL_ens@le0.1`**.

*Bảng K4, nhãn v4 (kết quả chính).* Ô: TP sót / giảm FP %. DL và DL+TFIDF: TP sót theo seed 2026/1/2, giảm FP TB ± ĐLC qua 3 seed. Dòng gộp: tổng TP sót (TB qua seed với phương pháp một seed), số đơn vị có 0 sót, giảm FP TB ± ĐLC (9 run hoặc n = 3 cách chia).

| Cách chia | test TP / FP | TFIDF | DL | DL+TFIDF | DL_ens | DL_ens+TFIDF | HOAC(DL_ens,TFIDF) |
|---|---|---|---|---|---|---|---|
| chia4 | 271 / 1.762 | 2 / 98,2 | 0/1/1 / 90,7 ± 5,5 | 0/0/0 / 98,1 ± 0,2 | 1 / 94,6 | 0 / 98,2 | 0 / 94,6 |
| chia5 | 314 / 1.245 | 0 / 88,8 | 5/7/4 / 99,6 ± 0,3 | 4/4/3 / 98,9 ± 0,5 | 5 / 99,5 | 3 / 98,9 | 0 / 88,8 |
| chia6 | 330 / 1.732 | 0 / 96,6 | 0/0/1 / 94,9 ± 2,4 | 0/0/0 / 97,1 ± 0,4 | 1 / 96,8 | 0 / 97,2 | 0 / 95,9 |
| **gộp** | 915 / 4.739 | 2 (2/3) / 94,5 ± 5,1 | 6,33 (3/9) / 95,1 ± 4,9 | 3,67 (6/9) / 98,0 ± 0,9 | 7 (0/3) / 97,0 ± 2,5 | 3 (2/3) / 98,1 ± 0,9 | 0 (3/3) / 93,1 ± 3,8 |

| Cách chia | DL_ens@le0.5 | DL_ens@le0.2 | **DL_ens@le0.1** (đăng ký trước) | HOAC(@le0.5,TFIDF) | HOAC(@le0.2,TFIDF) | HOAC(@le0.1,TFIDF) |
|---|---|---|---|---|---|---|
| chia4 | 0 / 64,4 | 0 / 4,1 | **0 / 0,0** | 0 / 64,4 | 0 / 4,1 | 0 / 0,0 |
| chia5 | 2 / 99,2 | 1 / 98,4 | **0 / 97,8** | 0 / 88,8 | 0 / 88,8 | 0 / 88,7 |
| chia6 | 0 / 89,2 | 0 / 23,8 | **0 / 0,9** | 0 / 88,6 | 0 / 23,8 | 0 / 0,9 |
| **gộp** | 2 (2/3) / 84,3 ± 17,9 | 1 (2/3) / 42,1 ± 49,7 | **0 (3/3) / 32,9 ± 56,2** | 0 (3/3) / 80,6 ± 14,0 | 0 (3/3) / 38,9 ± 44,3 | 0 (3/3) / 29,9 ± 50,9 |

*Bootstrap (2.000 lần, seed 12345, ngưỡng cố định theo val), `DL_ens@le0.1` − TF-IDF, hiệu giảm FP (điểm %):* chia4 −98,2 [−98,8; −97,6]; chia5 +9,0 [+7,4; +10,7]; chia6 −95,7 [−96,6; −94,7]; **gộp −61,6 [−62,3; −61,0]**, P(hiệu gộp > 0) = 0,000. P(0 TP sót) của `DL_ens@le0.1` = 1,000 ở cả 3 cách chia.

*KTC theo run (`khoang_tin_cay.py`), DL một seed − TF-IDF:* chia4 −7,6 [−8,5; −6,7]; chia5 +10,8 [+9,2; +12,5]; chia6 −1,7 [−2,3; −1,0]. (DL+TFIDF) − TF-IDF: −0,1 [−0,3; +0,1]; +10,2 [+8,5; +11,8]; +0,5 [+0,2; +0,8].

*Bảng K4, nhãn v5 (song song, định nghĩa hẹp hơn):*

| Cách chia | test TP / FP | TFIDF | DL | DL+TFIDF | DL_ens | DL_ens+TFIDF | HOAC(DL_ens,TFIDF) |
|---|---|---|---|---|---|---|---|
| chia4 | 265 / 1.768 | 5 / 98,0 | 0/0/1 / 97,8 ± 1,2 | 0/3/3 / 97,9 ± 0,1 | 1 / 97,2 | 1 / 97,9 | 1 / 96,9 |
| chia5 | 308 / 1.251 | 0 / 91,2 | 2/3/1 / 99,5 ± 0,1 | 0/4/0 / 98,2 ± 1,8 | 2 / 99,5 | 2 / 99,4 | 0 / 91,2 |
| chia6 | 324 / 1.738 | 3 / 98,0 | 1/2/1 / 97,6 ± 1,0 | 1/2/1 / 98,3 ± 0,2 | 1 / 98,8 | 1 / 98,3 | 1 / 97,9 |
| **gộp** | 897 / 4.757 | 8 (1/3) / 95,8 ± 3,9 | 3,67 (2/9) / 98,3 ± 1,2 | 4,67 (3/9) / 98,1 ± 0,9 | 4 (0/3) / 98,5 ± 1,2 | 4 (0/3) / 98,5 ± 0,8 | 2 (1/3) / 95,3 ± 3,6 |

| Cách chia | DL_ens@le0.5 | DL_ens@le0.2 | **DL_ens@le0.1** (đăng ký trước) | HOAC(@le0.5,TFIDF) | HOAC(@le0.2,TFIDF) | HOAC(@le0.1,TFIDF) |
|---|---|---|---|---|---|---|
| chia4 | 0 / 93,1 | 0 / 76,5 | **0 / 45,4** | 0 / 93,0 | 0 / 76,5 | 0 / 45,4 |
| chia5 | 0 / 99,0 | 0 / 97,2 | **0 / 88,6** | 0 / 91,2 | 0 / 91,0 | 0 / 84,6 |
| chia6 | 1 / 98,0 | 1 / 95,6 | **0 / 82,2** | 1 / 97,5 | 1 / 95,3 | 0 / 82,2 |
| **gộp** | 1 (2/3) / 96,7 ± 3,2 | 1 (2/3) / 89,8 ± 11,5 | **0 (3/3) / 72,1 ± 23,4** | 1 (2/3) / 93,9 ± 3,3 | 1 (2/3) / 87,6 ± 9,9 | 0 (3/3) / 70,7 ± 22,0 |

Bootstrap v5, `DL_ens@le0.1` − TF-IDF: chia4 −52,7 [−55,0; −50,4]; chia5 −2,6 [−4,4; −0,7]; chia6 −15,8 [−17,7; −14,0]; **gộp −23,7 [−24,8; −22,6]**, P(hiệu gộp > 0) = 0,000; P(0 sót) = 1,000 ở cả 3 cách chia.

**Kết luận K4 (trả lời câu hỏi ở mục 6 của quy trình):** Trên tập giữ kín nhãn v4, phương pháp đăng ký trước `DL_ens@le0.1` **có 0 TP sót ở cả 3 cách chia, nhưng gần như không giảm FP** (0,0% / 97,8% / 0,9%, trung bình 32,9%), **kém TF-IDF rõ rệt** (94,5%; hiệu gộp −61,6 điểm, KTC 95% [−62,3; −61,0]). Với nhãn v5 cũng vậy: 0 sót, giảm FP 72,1% so với TF-IDF 95,8% (hiệu −23,7 điểm). Giả thuyết "ensemble + lề ngưỡng cho vừa 0 sót vừa lọc FP tốt hơn TF-IDF" **không được xác nhận**.

**Nhận xét (đọc sau khi đã có kết quả; không dùng để đổi phương pháp):**
- *Vì sao lề α = 0,1 sụp:* điểm FP của ensemble nằm rất thấp nhưng không bằng 0 (trung vị test 0,008 ở chia4, 0,005 ở chia6), trong khi TP val điểm thấp nhất chỉ 0,019–0,020. Ngưỡng 0,1 × 0,019 = 0,0019 rơi xuống dưới gần như mọi FP. Ở chia5 TP val thấp nhất là 0,119 nên ngưỡng 0,012 vẫn cao hơn khoảng 98% FP (giảm FP 97,8%). Lề nhân trên thang xác suất phụ thuộc hoàn toàn vào một TP val duy nhất, nên rất không ổn định; dấu hiệu này đã thấy ở dev (chia1: 17,7%) nhưng luật chọn K0 chỉ ưu tiên số TP sót.
- *Không phương pháp nào vừa 0 sót vừa hơn TF-IDF trên cả 3 cách chia v4.* Có 0 sót ở cả 3: `HOAC(DL_ens,TFIDF)` 93,1%, `HOAC(DL_ens@le0.5,TFIDF)` 80,6% và các phương pháp lề α = 0,1–0,2. Nếu áp luật mục 4 lên chính tập giữ kín thì sẽ ra `HOAC(DL_ens,TFIDF)`, nhưng đó là chọn sau khi xem kết quả; trên dev phương pháp này sót 2 TP nên không được chọn. Ghi lại để tham khảo, không thay kết quả chính.
- *DL một seed trên tập giữ kín:* giảm FP 95,1% (TF-IDF 94,5%) nhưng sót 19 lượt TP trên 9 run, chỉ 3/9 run 0 sót; hơn TF-IDF ở chia5 (+10,8 điểm) nhưng kém ở chia4 (−7,6) và chia6 (−1,7). `DL+TFIDF` ổn định nhất về giảm FP (98,0 ± 0,9%) và 6/9 run 0 sót, nhưng mọi lượt sót dồn ở chia5.
- *TF-IDF cũng không an toàn tuyệt đối:* sót 2 TP ở chia4 (v4), 8 TP trên 3 cách chia (v5).
- *TP bị sót trên tập giữ kín v4 đều là file kiểm thử batfish* (12/12 id bị sót bởi DL/DL_ens/DL_ens@le0.5–0.2/TF-IDF có nguồn `batfish_configs/projects/batfish/src/test/resources/…`), đúng nhóm ranh giới đã thấy ở H1 và K3. Với v5, các phương pháp DL sót ít hơn (DL_ens 4, DL 3,67 so với 7 và 6,33 ở v4) nhưng vẫn không về 0.
- *Kết luận thực tế:* với dữ liệu công khai hiện có, cái giá để đảm bảo 0 TP sót trên dữ liệu chưa thấy là mất phần lớn lợi ích lọc FP; nếu chấp nhận rủi ro nhỏ, `DL+TFIDF` hoặc `DL_ens+TFIDF` lọc ~98% FP với 3–3,67 TP sót trên 915 TP test (≈0,3–0,4%), nhưng các TP sót dồn vào một cách chia (chia5).

#### V. Vòng 2 (tuần 5, `VONG2_11_12.md`)

**V0. Quy trình viết trước** (`docs/quy_trinh_vong2.md`, push 09/12/2026 trước mọi thí nghiệm vòng 2). Luật chọn mới: loại phương pháp có giảm FP nhỏ nhất qua 7 tập chọn (F_min) < 80%; trong số còn lại chọn tổng TP sót S nhỏ nhất, rồi giảm FP trung bình F cao nhất; nếu loại hết thì chọn TF-IDF.

**V1. Kiểm chứng lý thuyết conformal trên 7 tập chọn** (`code/conformal.py`, bảng đầy đủ `runs/v1_conformal/BANG.md`, hình `docs/hinh/conformal.png`; không huấn luyện, chỉ đọc điểm ở `runs/k2_diem/` và trường `group`)

Ngưỡng = điểm TP val thấp nhất; n, m = số TP val, test; K = số TP test dưới ngưỡng. Nếu điểm TP val và test hoán đổi được: E[K] = m/(n+1), P(K=0) = n/(n+m). Ở 7 tập chọn n = 211–344, m = 207–330, nên E[K] ≈ 0,86–1,17 và P(K=0) ≈ 0,46–0,54 mỗi tập.

*Kiểm tra công thức (không dùng dữ liệu, mô phỏng thứ hạng):* (n, m) = (5, 3): E[K] 0,500 công thức / 0,503 mô phỏng, P(K=0) 0,625 / 0,623; (40, 60): 1,463 / 1,462, 0,400 / 0,401; (250, 280): 1,116 / 1,118, 0,472 / 0,471; P(K ≥ 2) cũng khớp. *Kiểm tra cài đặt trên dữ liệu* (hoán vị theo từng TP, 2.000 lần): Σ E[K] 7,17–7,29 so với công thức 7,20 (v4) và 7,19–7,34 so với 7,23 (v5). Số TP sót tính lại khớp bảng K2/K3/K4 ở 70/70 ô.

| Nhãn | Phương pháp | Σ E[K] công thức | Σ E[K] hoán vị nhóm | **Σ K đo được** | Đo / công thức | p(công thức) | p(nhóm) | Tập 0 sót: đo / kỳ vọng | TP batfish-test / TP sót |
|---|---|---|---|---|---|---|---|---|---|
| v4 | TFIDF | 7,20 | 9,13 | **6** | 0,83 | 0,63 | 0,77 | 4 / 3,46 | 5 / 6 |
| v4 | DL (TB 3 seed) | 7,20 | 8,79 | **13,67** | 1,90 | 0,03–0,18 | 0,08–0,32 | 2,33 / 3,46 | 39 / 41 |
| v4 | DL+TFIDF (TB 3 seed) | 7,20 | 8,64 | **14,67** | 2,04 | 0,01–0,32 | 0,04–0,44 | 3,00 / 3,46 | 41 / 44 |
| v4 | DL_ens | 7,20 | 8,59 | **15** | 2,08 | 0,045 | 0,105 | **0** / 3,46 (p = 0,008) | 14 / 15 |
| v4 | DL_ens+TFIDF | 7,20 | 8,63 | **12** | 1,67 | 0,13 | 0,23 | 3 / 3,46 | 11 / 12 |
| v5 | TFIDF | 7,23 | 9,27 | **14** | 1,94 | 0,066 | 0,18 | 2 / 3,45 | 13 / 14 |
| v5 | DL (TB 3 seed) | 7,23 | 9,57 | **12,33** | 1,71 | 0,07–0,18 | 0,22–0,33 | 1,67 / 3,45 | 30 / 37 |
| v5 | DL+TFIDF (TB 3 seed) | 7,23 | 9,59 | **11,33** | 1,57 | 0,07–0,33 | 0,21–0,53 | 2,00 / 3,45 | 29 / 34 |
| v5 | DL_ens | 7,23 | 9,88 | **11** | 1,52 | 0,18 | 0,40 | 1 / 3,45 | 9 / 11 |
| v5 | DL_ens+TFIDF | 7,23 | 9,27 | **12** | 1,66 | 0,13 | 0,29 | 1 / 3,45 | 11 / 12 |

p = P(ΣK ≥ đo) một phía, giả định 7 tập độc lập (thực tế dùng chung nguồn nên chỉ là xấp xỉ); phương pháp một seed: khoảng qua 3 seed. Hoán vị nhóm: khoá = phần trước `|` của `group` (một file cấu hình hay một nhóm bộ sinh), giữ số nhóm có TP của val. TP batfish-test = TP từ `batfish_configs/projects/…/src/test/resources/`: chiếm 224/1.988 TP test (11%) ở v4 và 180/1.944 (9%) ở v5.

**Trả lời câu hỏi V1:**
- *Công thức đúng* (kiểm bằng hai cách mô phỏng). Với n ≈ m thì mỗi tập chỉ có khoảng 50% khả năng 0 sót và trung bình sót khoảng 1 TP, **bất kể model**.
- *Nhãn v4 khớp dự đoán:* TF-IDF (không dùng val) sót 6 so với kỳ vọng 7,2. Mọi phương pháp DL vượt 1,7–2,1 lần; `DL_ens` không có tập nào 0 sót (kỳ vọng 3,46 tập, p = 0,008).
- *Nhãn v5 không khớp phần TF-IDF:* TF-IDF cũng vượt gần 2 lần (14 so với 7,2; p = 0,07), ngang các phương pháp DL (11–12,3). Vậy phần vượt **không chỉ do chọn checkpoint trên val**.
- *Nguyên nhân chính quan sát được là tương quan trong một cụm nguồn khó:* 81–95% lượt TP sót là file kiểm thử batfish (sửa ở V6, trước đó ghi nhầm 87–100%; số đúng theo cột cuối của bảng trên), dù nhóm này chỉ chiếm 9–11% TP test. Hoán vị theo nhóm (file) nâng kỳ vọng từ 7,2 lên 8,6–9,9, giải thích một phần. Phần còn lại phù hợp với tương quan vượt mức file (nhiều file kiểm thử batfish rất giống nhau, nên số đơn vị độc lập thực sự nhỏ hơn số nhóm). Khoảng 90% của ΣK theo hoán vị nhóm là đến 17–20, nên mọi số đo đều nằm trong khoảng này.
- *Kiểm tra trực tiếp độ lạc quan của val:* AUC "điểm TP val > điểm TP test" là 0,504–0,516 cho mọi phương pháp, kể cả TF-IDF, nên không thấy lệch toàn phân phối. Nếu chọn checkpoint có làm điểm val lạc quan thì chỉ ở đuôi thấp; với dữ liệu này không tách được nó khỏi tương quan cụm. Giả thuyết "chọn checkpoint làm DL sót nhiều hơn" chỉ được ủng hộ yếu (v4), chưa chứng minh được.
- *LabD không phải nguyên nhân:* 16–30 TP LabD trong mỗi test, 0 trong val, nhưng chỉ 0 (v4) và 1 lượt (v5) TP LabD bị sót.

*Ngưỡng theo recall mục tiêu có bảo đảm (P(recall test ≥ mục tiêu) ≥ 0,9; mô tả, không dùng để chọn).* Với recall 99%, được sót tối đa 2–3 TP mỗi tập; ngay cả ngưỡng recall 100% trên val (k = 0) chỉ đạt xác suất 0,85–0,92, nên mục tiêu này **không bảo đảm được** ở 3/7 tập (v4) và 5/7 tập (v5). Với recall 98%, được đặt ngưỡng ở TP val thấp thứ hai (k = 1) ở 13/14 trường hợp:

| Nhãn | Phương pháp | Recall 100% trên val (k = 0): sót / giảm FP TB | Recall 98% có bảo đảm: sót / giảm FP TB | Số tập đạt recall ≥ 98% |
|---|---|---|---|---|
| v4 | TFIDF | 6 / 93,2% | 14 / 97,7% | 7/7 |
| v4 | DL_ens | 15 / 97,9% | 20 / 99,0% | 7/7 |
| v4 | DL_ens+TFIDF | 12 / 98,2% | 23 / 98,9% | 6/7 |
| v5 | TFIDF | 14 / 97,1% | 18 / 98,4% | 7/7 |
| v5 | DL_ens | 11 / 99,2% | 16 / 99,7% | 6/7 |
| v5 | DL_ens+TFIDF | 12 / 98,9% | 16 / 99,4% | 6/7 |

(Tổng TP test qua 7 tập: 1.988 ở v4, 1.944 ở v5.) Đổi mục tiêu từ "0 sót" sang "recall ≥ 98% với độ tin cậy 0,9" cho phép lọc thêm 0,5–4,5 điểm FP, và nói rõ mức rủi ro thay vì hứa 0 sót. Hai tập không đạt 98% (chia2 v4 với `DL_ens+TFIDF` sót 9/261; chia1 v5 với `DL_ens`, `DL_ens+TFIDF` sót 6/295) nằm trong 10% thất bại cho phép, nhưng tần suất 1–2/7 hơi cao, phù hợp với tương quan cụm ở trên.

**V2. Dựng tập giữ kín vòng 2 và chọn phương pháp** (`ket_hop_nang_cao.py chon2`, bảng `runs/v2_chon_{v4,v5}/BANG.md`, hình `docs/hinh/chon_vong2.png`, `chon_vong2_v5.png`)

Chốt chặn `--giu-kin-vong2` được thêm và thử trước khi dựng dữ liệu (chi tiết ở nhật ký của `docs/quy_trinh_vong2.md`). Tập giữ kín (`code/k1_kiem_tra_giu_kin.py`, chỉ đọc kích thước và trường `group`):

| Tập giữ kín | train | val | test | file cfg trong test | chung với test cũ / chia1 / chia2 / chia3 / chia4 / chia5 / chia6 | cfg ở cả train/val và test |
|---|---|---|---|---|---|---|
| chia7 | 8.038 | 2.076 | 1.886 | 78 | 9 / 18 / 12 / 8 / 9 / 13 / 14 | 0 |
| chia8 | 8.214 | 1.927 | 1.859 | 86 | 13 / 16 / 14 / 12 / 12 / 15 / 12 | 0 |
| chia9 | 8.360 | 1.956 | 1.684 | 88 | 6 / 13 / 13 / 10 / 16 / 17 / 18 | 0 |

Số TP val / test (ngoại lệ cho phép, dùng cho V3): v4 chia7 269 / 324, chia8 318 / 278, chia9 292 / 260; v5 260 / 319, 311 / 272, 283 / 254.

Luật vòng 2 trên 7 tập chọn (giảm FP %; S = tổng TP sót, một seed lấy TB 3 seed):

| # | Phương pháp | v4: S / F / F_min | v4: bị loại ở bước | v5: S / F / F_min | v5: bị loại ở bước |
|---|---|---|---|---|---|
| 1 | TFIDF | 6 / 93,3 / 75,6 | 1 | 14 / 97,1 / 91,2 | 2 |
| 2 | DL | 13,67 / 96,6 / 90,7 | 2 | 12,33 / 98,9 / 97,6 | 2 |
| 3 | DL+TFIDF | 14,67 / 97,5 / 93,0 | 2 | 11,33 / 98,6 / 97,9 | 2 |
| 4 | DL_ens | 15 / 97,9 / 94,6 | 2 | 11 / 99,2 / 97,2 | 2 |
| 5 | DL_ens+TFIDF | **12 / 98,2 / 96,9** | **chọn** | 12 / 98,9 / 97,9 | 2 |
| 6 | HOAC(DL_ens,TFIDF) | 2 / 92,5 / 75,6 | 1 | 6 / 96,9 / 91,2 | 2 |
| 7 | DL_ens@le0.5 | 6 / 91,6 / 64,4 | 1 | **5 / 98,2 / 93,1** | **chọn** |
| 8 | DL_ens@le0.2 | 4 / 66,9 / 4,1 | 1 | 4 / 94,8 / 76,5 | 1 |
| 9 | DL_ens@le0.1 | 0 / 53,4 / 0,0 | 1 | 2 / 86,5 / 45,4 | 1 |
| 10 | HOAC(DL_ens@le0.5,TFIDF) | 1 / 86,5 / 64,4 | 1 | 5 / 96,3 / 91,2 | 3 |
| 11 | HOAC(DL_ens@le0.2,TFIDF) | 1 / 62,6 / 4,1 | 1 | 4 / 93,4 / 76,5 | 1 |
| 12 | HOAC(DL_ens@le0.1,TFIDF) | 0 / 50,5 / 0,0 | 1 | 2 / 85,7 / 45,4 | 1 |

Phương pháp được chọn: **v4 `DL_ens+TFIDF`**, **v5 `DL_ens@le0.5`**, khớp dự kiến đã ghi ở mục 5 của quy trình (viết sau khi xem kết quả 7 tập chọn, nên bước chọn chủ yếu là mô tả). Ở v4, mức sàn loại cả TF-IDF vì một tập (cách chia cũ) chỉ giảm 75,6% FP.

**V3. Dự đoán đăng ký trước** (`code/du_doan_vong2.py`, `docs/quy_trinh_vong2.md` mục 6, commit trước khi huấn luyện trên chia7–9). Tóm tắt: E[ΣK] công thức 2,96 (v4) / 2,99 (v5), khoảng 90% 0–8; hoán vị nhóm 3,5–4,1; thực nghiệm theo tỉ lệ V1: TF-IDF 2,47 (v4) / 5,79 (v5), DL 4,5–6,2. `DL_ens@le0.5` (v5): ΣK ≈ 1,4–2,1, không quá `DL_ens`. P(0 sót cả 3 tập) ≈ 0,13. Giảm FP: v4 `DL_ens+TFIDF` 98,2% (96,9–99,3%); v5 `DL_ens@le0.5` 98,1% (93,1–99,7%). Tiêu chí đánh giá ghi ở mục 6.4 của quy trình.

**V4. Kết quả một lần trên tập giữ kín vòng 2 (chia7–9)** (`runs/v4_bang_{v4,v5}`, `runs/v4_so_sanh`, log ở `runs/v4_log/`). 18 run cấu hình chính thức (09/12, 18/18 rc = 0), chấm một lần với `--giu-kin-vong2`, mọi dòng kiểm tra [ok] (ngưỡng, TP sót, FP còn khớp `evaluate.py`). Test: v4 324 / 278 / 260 TP và 1.562 / 1.581 / 1.424 FP; v5 319 / 272 / 254 TP.

Ô: TP sót / giảm FP %. Phương pháp một seed: TP sót từng seed 2026/1/2, giảm FP TB 3 seed. Phương pháp đăng ký trước in đậm.

| # | Phương pháp | v4 chia7 | v4 chia8 | v4 chia9 | **v4 ΣK / F** | v5 chia7 | v5 chia8 | v5 chia9 | **v5 ΣK / F** |
|---|---|---|---|---|---|---|---|---|---|
| 1 | TFIDF | 1 / 98,5 | 0 / 77,4 | 0 / 97,0 | 1 / 91,0 | 1 / 99,2 | 0 / 96,7 | 0 / 96,5 | 1 / 97,5 |
| 2 | DL | 0/0/0 / 87,0 | 0/0/0 / 94,8 | 1/0/0 / 52,9 | 0,33 / 78,2 | 4/4/2 / 99,7 | 0/6/1 / 99,1 | 0/0/0 / 50,8 | 5,67 / 83,2 |
| 3 | DL+TFIDF | 2/1/1 / 98,4 | 0/0/0 / 83,9 | 0/0/0 / 96,6 | 1,33 / 93,0 | 3/3/3 / 99,9 | 0/1/0 / 97,5 | 0/0/0 / 96,1 | 3,33 / 97,8 |
| 4 | DL_ens | 0 / 89,8 | 0 / 95,9 | 0 / 85,5 | 0 / 90,4 | 3 / 99,7 | 1 / 99,6 | 0 / 82,6 | 4 / 94,0 |
| 5 | DL_ens+TFIDF | **1 / 98,1** | **0 / 84,1** | **0 / 96,6** | **1 / 92,9** | 3 / 99,9 | 1 / 98,5 | 0 / 96,0 | 4 / 98,1 |
| 6 | HOAC(DL_ens,TFIDF) | 0 / 89,7 | 0 / 76,6 | 0 / 85,1 | 0 / 83,8 | 1 / 99,2 | 0 / 96,7 | 0 / 82,0 | 1 / 92,6 |
| 7 | DL_ens@le0.5 | 0 / 60,2 | 0 / 82,2 | 0 / 51,8 | 0 / 64,7 | **3 / 99,6** | **1 / 99,4** | **0 / 63,1** | **4 / 87,4** |
| 8 | DL_ens@le0.2 | 0 / 20,5 | 0 / 30,9 | 0 / 3,2 | 0 / 18,2 | 2 / 99,6 | 1 / 99,1 | 0 / 11,3 | 3 / 70,0 |
| 9 | DL_ens@le0.1 | 0 / 5,1 | 0 / 6,1 | 0 / 0,0 | 0 / 3,8 | 2 / 99,2 | 1 / 98,6 | 0 / 0,3 | 3 / 66,0 |
| 10 | HOAC(DL_ens@le0.5,TFIDF) | 0 / 60,2 | 0 / 67,6 | 0 / 51,6 | 0 / 59,8 | 1 / 99,0 | 0 / 96,7 | 0 / 62,9 | 1 / 86,2 |
| 11 | HOAC(DL_ens@le0.2,TFIDF) | 0 / 20,5 | 0 / 25,1 | 0 / 3,2 | 0 / 16,3 | 1 / 99,0 | 0 / 96,7 | 0 / 11,3 | 1 / 69,0 |
| 12 | HOAC(DL_ens@le0.1,TFIDF) | 0 / 5,1 | 0 / 3,9 | 0 / 0,0 | 0 / 3,0 | 1 / 98,9 | 0 / 96,7 | 0 / 0,3 | 1 / 65,3 |

Bootstrap (2.000 lần, ngưỡng cố định theo val), hiệu giảm FP của phương pháp đăng ký trước so với TF-IDF:
- v4 `DL_ens+TFIDF` − TFIDF: chia7 −0,3 (−0,8 – +0,1), chia8 +6,7 (+5,6 – +8,0), chia9 −0,4 (−0,8 – −0,1), **gộp +2,0 (+1,6 – +2,5)**.
- v5 `DL_ens@le0.5` − TFIDF: chia7 +0,4 (+0,0 – +0,9), chia8 +2,7 (+1,9 – +3,6), chia9 −33,4 (−35,7 – −30,9), **gộp −10,1 (−10,9 – −9,2)**.

Dự đoán (V3) so với đo được (`runs/v4_so_sanh/SO_SANH.md`), phương pháp ngưỡng "TP val thấp nhất":

| Nhãn | Phương pháp | ΣK đo | E[ΣK] công thức | hoán vị nhóm | thực nghiệm V1 | trong khoảng 90% (0–8) | số tập 0 sót đo / kỳ vọng |
|---|---|---|---|---|---|---|---|
| v4 | TFIDF | 1 | 2,96 | 3,75 | 2,47 | có | 2 / 1,52 |
| v4 | DL | 0,33 | 2,96 | 3,61 | 5,62 | có | 2,67 / 1,52 |
| v4 | DL+TFIDF | 1,33 | 2,96 | 3,55 | 6,03 | có | 2 / 1,52 |
| v4 | DL_ens | 0 | 2,96 | 3,53 | 6,17 | có | 3 / 1,52 |
| v4 | **DL_ens+TFIDF** | **1** | 2,96 | 3,55 | 4,93 | có | 2 / 1,52 |
| v5 | TFIDF | 1 | 2,99 | 3,83 | 5,79 | có | 2 / 1,51 |
| v5 | DL | 5,67 | 2,99 | 3,95 | 5,10 | có | 1,33 / 1,51 |
| v5 | DL+TFIDF | 3,33 | 2,99 | 3,96 | 4,68 | có | 1,67 / 1,51 |
| v5 | DL_ens | 4 | 2,99 | 4,08 | 4,55 | có | 1 / 1,51 |
| v5 | DL_ens+TFIDF | 4 | 2,99 | 3,83 | 4,96 | có | 1 / 1,51 |
| v5 | **DL_ens@le0.5** (lề, công thức không áp dụng) | **4** | — | — | dự đoán 1,4–2,1 | — | 1 / — |

Tiêu chí mục 6.4 của quy trình: (1) TF-IDF trong khoảng lý thuyết: **có** ở cả hai nhãn (ΣK = 1). (2) DL vượt E[K]: **v4 không (0/4)**, **v5 có (4/4)**. (3) Mọi phương pháp ngưỡng "TP val thấp nhất" trong khoảng 90%: **có** (10/10). (4) Số tập 0 sót: 1–3 so với kỳ vọng ≈ 1,5. (5) Giảm FP của phương pháp được chọn trong khoảng dự đoán: **không** ở cả hai nhãn (v4 92,9% so với 96,9–99,3%; v5 87,4% so với 93,1–99,7%). (6, v5) `DL_ens@le0.5` không sót nhiều hơn `DL_ens` ở từng tập: có (bằng nhau 3/1/0), nhưng ΣK = 4 vượt dự đoán 1,4–2,1.

TP bị sót: 13 TP khác nhau trên 6 tập (mọi phương pháp, mọi seed; v4 3, v5 10); 12 là file kiểm thử batfish (`fastpath_tacacs`, `nat-source`, `asa-*`, `ios-*`, `bgp_warn`…), 1 là NetConfigQA LabD (`PE2.cfg`, v5 chia7). Phương pháp đăng ký trước: v4 sót 1 TP batfish; v5 sót 3 TP batfish và 1 TP LabD.

Vì sao giảm FP thấp hơn dự đoán: ở mỗi nhãn, một tập có TP val điểm rất thấp kéo ngưỡng xuống (v4 chia8: ngưỡng TF-IDF 0,019 so với 0,16 / 0,12 ở chia7 / chia9, nên mọi phương pháp có TF-IDF giảm 77–84%; v5 chia9: ngưỡng `DL_ens` 0,0040 so với 0,12 / 0,31, nên `DL_ens@le0.5` chỉ giảm 63,1%). 7 tập chọn không có trường hợp nặng như vậy cho các phương pháp này, nên khoảng dự đoán quá hẹp.

Hậu kiểm (không dùng để chọn lại): luật vòng 1 (chỉ xét S) áp trên chính chia7–9 sẽ chọn `DL_ens` (v4, 0 sót, 90,4%) và `TFIDF` (v5, 1 sót, 97,5%).

**Kết luận V4.** (a) Phương pháp được chọn **không** giảm FP như dự đoán: v4 `DL_ens+TFIDF` giảm 92,9% (dự đoán 98,2%), sót 1 TP, vẫn hơn TF-IDF 2,0 điểm có ý nghĩa; v5 `DL_ens@le0.5` giảm 87,4% (dự đoán 98,1%), sót 4 TP, kém TF-IDF 10,1 điểm. (b) Số TP sót của **mọi** phương pháp ngưỡng "TP val thấp nhất" nằm trong khoảng lý thuyết 0–8 ở cả hai nhãn. Ở v4, 8 phương pháp đạt 0 sót trên cả 3 tập (`DL_ens`, các HOẶC, các lề) nhưng phần lớn giảm FP rất ít; ở v5 không phương pháp nào đạt 0 sót. Ở v4, DL không vượt E[K] như V1 dự đoán; ở v5 thì vượt. Tức là giả thuyết "DL vượt vì chọn checkpoint trên val" vẫn chưa được xác nhận ổn định. Phương pháp lề `DL_ens@le0.5` sót nhiều hơn dự đoán.

**V5. Tổng hợp hai vòng trên 6 tập giữ kín chia4–9 (chỉ mô tả, không chọn lại)** (`runs/v5_gop_{v4,v5}`, `runs/v5_hai_vong/BANG.md`, hình `docs/hinh/hai_vong.png`). Vòng 1 = chia4–6 (K4), vòng 2 = chia7–9 (V4). v4: 1.777 TP / 9.306 FP test; v5: 1.742 TP / 9.341 FP. S = tổng TP sót (một seed: TB 3 seed mỗi tập), F = giảm FP TB, F_min = nhỏ nhất qua 6 tập.

| # | Phương pháp | v4 vòng 1: S / F | v4 vòng 2: S / F | **v4 6 tập: S / F / F_min** | v5 vòng 1: S / F | v5 vòng 2: S / F | **v5 6 tập: S / F / F_min** |
|---|---|---|---|---|---|---|---|
| 1 | TFIDF | 2 / 94,5 | 1 / 91,0 | **3 / 92,7 / 77,4** ◆ | 8 / 95,8 | 1 / 97,5 | **9 / 96,6 / 91,2** |
| 2 | DL | 6,33 / 95,1 | 0,33 / 78,2 | **6,67 / 86,7 / 52,9** | 3,67 / 98,3 | 5,67 / 83,2 | **9,33 / 90,8 / 50,8** |
| 3 | DL+TFIDF | 3,67 / 98,0 | 1,33 / 93,0 | **5 / 95,5 / 83,9** | 4,67 / 98,1 | 3,33 / 97,8 | **8 / 98,0 / 96,1** |
| 4 | DL_ens | 7 / 97,0 | 0 / 90,4 | **7 / 93,7 / 85,5** | 4 / 98,5 | 4 / 94,0 | **8 / 96,2 / 82,6** |
| 5 | DL_ens+TFIDF | 3 / 98,1 | 1 / 92,9 | **4 / 95,5 / 84,1** ◆ (chọn vòng 2) | 4 / 98,5 | 4 / 98,1 | **8 / 98,3 / 96,0** ◆ |
| 6 | HOAC(DL_ens,TFIDF) | 0 / 93,1 | 0 / 83,8 | **0 / 88,4 / 76,6** ◆ | 2 / 95,3 | 1 / 92,6 | **3 / 94,0 / 82,0** ◆ |
| 7 | DL_ens@le0.5 | 2 / 84,3 | 0 / 64,7 | **2 / 74,5 / 51,8** | 1 / 96,7 | 4 / 87,4 | **5 / 92,1 / 63,1** (chọn vòng 2) |
| 8 | DL_ens@le0.2 | 1 / 42,1 | 0 / 18,2 | **1 / 30,1 / 3,2** | 1 / 89,8 | 3 / 70,0 | **4 / 79,9 / 11,3** |
| 9 | DL_ens@le0.1 | 0 / 32,9 | 0 / 3,8 | **0 / 18,3 / 0,0** (chọn vòng 1) | 0 / 72,1 | 3 / 66,0 | **3 / 69,1 / 0,3** (chọn vòng 1) |
| 10 | HOAC(DL_ens@le0.5,TFIDF) | 0 / 80,6 | 0 / 59,8 | **0 / 70,2 / 51,6** | 1 / 93,9 | 1 / 86,2 | **2 / 90,1 / 62,9** ◆ |
| 11 | HOAC(DL_ens@le0.2,TFIDF) | 0 / 38,9 | 0 / 16,3 | **0 / 27,6 / 3,2** | 1 / 87,6 | 1 / 69,0 | **2 / 78,3 / 11,3** |
| 12 | HOAC(DL_ens@le0.1,TFIDF) | 0 / 29,9 | 0 / 3,0 | **0 / 16,4 / 0,0** | 0 / 70,7 | 1 / 65,3 | **1 / 68,0 / 0,3** ◆ |

◆ = trên đường biên (không bị phương pháp nào khác trội, tức vừa sót ít hơn hoặc bằng vừa giảm FP cao hơn hoặc bằng). Nhận xét (mô tả, không dùng để chọn lại):
- Không có phương pháp nào vừa 0 sót vừa giảm FP ≥ 90% trên 6 tập. Ở v4, phương pháp 0 sót tốt nhất là `HOAC(DL_ens,TFIDF)` (88,4%, F_min 76,6%); ở v5 không phương pháp nào 0 sót.
- Phương pháp chọn ở vòng 2 tốt hơn nhiều so với vòng 1 về giảm FP (v4 95,5% so với 18,3%; v5 92,1% so với 69,1%) với cái giá là sót thêm TP (v4 4 so với 0; v5 5 so với 3).
- Ở v5, `DL_ens@le0.5` bị `HOAC(DL_ens,TFIDF)` trội (3 sót, 94,0%). Các mạng HOẶC nằm trên đường biên ở cả hai nhãn; điều này cần kiểm chứng riêng trên tập giữ kín mới, vì chỉ là mô tả sau khi đã xem.

**Bảng conformal của V1 mở rộng lên 10 tập** (7 tập chọn + chia7–9; `conformal.py --vong2`, `runs/v5_conformal/BANG.md`, hình `docs/hinh/conformal_10_tap.png`; phần 7 tập chọn giống hệt V1). Phương pháp ngưỡng "TP val thấp nhất":

| Nhãn | Phương pháp | Σ E[K] công thức | Σ E[K] hoán vị nhóm | **ΣK đo** | đo / công thức | p(công thức) | số tập 0 sót (kỳ vọng 4,97) | TP batfish-test / tổng lượt sót |
|---|---|---|---|---|---|---|---|---|
| v4 | TFIDF | 10,16 | 13,14 | **7** | 0,69 | 0,78 | 6/10 | 6 / 7 |
| v4 | DL | 10,16 | 12,58 | **14** | 1,38 | 0,09–0,43 (theo seed) | 15/30 | 40 / 42 |
| v4 | DL+TFIDF | 10,16 | 12,69 | **16** | 1,58 | 0,03–0,51 | 15/30 | 45 / 48 |
| v4 | DL_ens | 10,16 | 12,59 | **15** | 1,48 | 0,16 | 3/10 | 14 / 15 |
| v4 | DL_ens+TFIDF | 10,16 | 12,64 | **13** | 1,28 | 0,27 | 5/10 | 12 / 13 |
| v5 | TFIDF | 10,22 | 13,09 | **15** | 1,47 | 0,17 | 4/10 | 14 / 15 |
| v5 | DL | 10,22 | 13,93 | **18** | 1,76 | 0,02–0,22 | 9/30 | 45 / 54 |
| v5 | DL+TFIDF | 10,22 | 13,75 | **14,67** | 1,44 | 0,07–0,35 | 11/30 | 36 / 44 |
| v5 | DL_ens | 10,22 | 13,99 | **15** | 1,47 | 0,17 | 2/10 | 12 / 15 |
| v5 | DL_ens+TFIDF | 10,22 | 13,60 | **16** | 1,57 | 0,13 | 2/10 | 14 / 16 |

Trên 10 tập, không phương pháp nào vượt có ý nghĩa ở mức 0,05 theo hoán vị nhóm (p(b) nhỏ nhất 0,12–0,14). Nhãn v4: các phương pháp DL vượt E[K] 1,3–1,6 lần, TF-IDF dưới E[K]; nhãn v5: mọi phương pháp, kể cả TF-IDF, vượt 1,4–1,8 lần. Kết luận V1 vẫn giữ: giả thuyết "chỉ DL vượt vì chọn checkpoint trên val" không đủ giải thích; cụm file kiểm thử batfish (80–95% lượt sót tùy phương pháp, trong khi chỉ chiếm khoảng 10% TP test) là nguyên nhân lớn hơn.

Ngưỡng recall mục tiêu có bảo đảm (độ tin cậy 0,9), tổng 10 tập:
- Mục tiêu 99%: không bảo đảm được ở 5/10 (v4) và 7/10 (v5) tập (n, m quá nhỏ: chỉ cho sót 2 TP test).
- Mục tiêu 98% (cho phép k = 1 TP val dưới ngưỡng): v4 `DL_ens+TFIDF` sót 25 / 2.850 TP (recall 99,1%), giảm FP 98,8% (so với recall 100% theo val: sót 13, 96,6%); `TFIDF` 16 / 97,7% (so với 7 / 92,6%). v5 `DL_ens+TFIDF` 22 / 2.789 (99,2%), 99,4% (so với 16 / 98,7%); `TFIDF` 21 / 98,5% (so với 15 / 97,2%). Số tập đạt recall ≥ 98%: v4 10/10, 10/10, 9/10; v5 10/10, 9/10, 9/10 (TFIDF, DL_ens, DL_ens+TFIDF).
- Ngưỡng này sửa đúng chỗ V4 hỏng: một TP val điểm rất thấp không còn kéo ngưỡng xuống (v4 chia8 `DL_ens+TFIDF` 84,1% → 97,8%, TF-IDF 77,4% → 96,7%; v5 chia9 `DL_ens` 82,6% → 92,8%).

### 10.2 Bài học

1. **Lỗi nạp trọng số không báo:** bản safetensors của ettin/mmBERT lưu embedding dưới tên `decoder.weight`. Nếu không vá, embedding bị khởi tạo ngẫu nhiên mà không có lỗi nào. `load_encoder` trong `model.py` nay tự vá và dừng hẳn nếu vẫn còn thiếu tham số.
2. **Placeholder bị gán TP:** đã thêm bộ lọc `PLACEHOLDER_RX` trong `sinh_du_lieu.py`.
3. **Một nhãn sai có thể làm mất phần lớn mức giảm FP:** với tiêu chí recall 100%, ngưỡng do TP điểm thấp nhất quyết định. Trước khi chốt ngưỡng, **luôn kiểm tra lại nhãn của các TP bị chấm thấp**.
4. Benchmark sinh tự động dễ hơn thực tế; dùng để chọn kiến trúc, không dùng để báo cáo mức giảm FP thực tế.
5. Tập val quá nhỏ (vài TP) làm ngưỡng không ổn định; chạy thử nhỏ chỉ để kiểm tra code.
6. **Kiểm tra đầu vào của model trước khi đổ lỗi cho nhãn hay backbone** (C5): các TP điểm thấp nhất đều do bằng chứng bị cắt khỏi cửa sổ. Sửa cách cắt cửa sổ (`--cua-so-v2`) có tác dụng hơn mọi thay đổi model (DAPT, backbone lớn, hard-negative).
7. **Mức giảm FP @recall 100% của một lần chạy có nhiễu khoảng ±8 điểm** giữa các seed (C6). So sánh hai cấu hình phải dùng nhiều seed, hoặc ít nhất ghi rõ đây là một lần chạy.
8. Payload dán qua công cụ Read có tiền tố số dòng, nên các luật neo `^` (G01–G07) không khớp. Khi sinh dữ liệu phải kiểm tra bằng chứng theo đúng dạng nó xuất hiện trong payload.

### 10.3 Tổng hợp mọi thí nghiệm ngày 03/12/2026

Tất cả chạy trên GPU RTX 5060 Ti, ettin-encoder-32m (trừ C2), seed 2026 (trừ khi ghi khác). Số liệu là kết quả TEST với ngưỡng recall 100% chọn trên val. Bảng gom bằng `code/tong_hop_ket_qua.py`.

| Thí nghiệm | Cấu hình | Test | PR-AUC (DL) | TP sót (DL) | Giảm FP (DL) | Giữ / bỏ |
|---|---|---|---|---|---|---|
| A1 mốc | `--day-du` | mốc | 0,987 | 1 | 92,5% | Mốc |
| B1 | `--fp-y-dinh 0.2 --fp-cfg-ngan 0.2` | B1 / mốc | 0,984 / 0,992 | 3 / 0 | 79,9% / 17,4% | Giữ cờ (benchmark khó hơn: B2 0,998 → 0,980) |
| B2 | `--cfg-da-hang` | B2 / mốc | 0,993 / 0,989 | 2 / 1 | 84,8% / 54,6% | Giữ cờ (+16% file cấu hình có khớp luật) |
| B3 | `--vo-dai` | B3 / mốc | 0,997 / 0,994 | 0 / 0 | 68,4% / 75,3% | Giữ cờ (payload trung vị ×3,1) |
| B4, B5 | – | – | – | – | – | Chưa làm (cần hỏi) |
| Phần 4 | `--prowl 503027 --buoc-gd1 20000` | mốc | 0,994 | 3 | 96,8% | Bỏ (sót 3 TP) |
| Phần 4 | như trên, `--n 30000` | n30000 | 0,994 | 0 | 44,7% | Bỏ (giảm FP thấp) |
| C1 DAPT | encoder `ettin-encoder-32m-dapt` | mốc | 0,991 | 1 | 57,8% | Bỏ |
| C2 | mmBERT-base (tốt nhất trong 5 backbone) | mốc | 0,997 | 1 | 98,2% | Bỏ (vẫn sót 1 TP) |
| C3 | `evaluate.py --ket-hop`, trung bình xác suất | mốc | 1,000 (C3) | 0 (C3) | 93,2% (C3) | **Giữ** |
| C4 | + 2.000 FP khó | mốc | 0,993 | 1 | 44,9% | Bỏ |
| C5 | `--cua-so-v2` (3 seed) | mốc, cùng incident | 0,999–1,000 | 0 / 0 / 0 | 51–83% | **Giữ** |
| C5 + C3 | `--cua-so-v2` + `--ket-hop` (3 seed) | mốc, cùng incident | 1,000 | **0 / 0 / 0** | **98,6 / 99,1 / 99,0%** | **Giữ, khuyên dùng** |
| C5 | `--nhan-v3 --cua-so-v2` | v3 | 1,000 | 2 | 100% | Giữ cờ, không khuyên dùng |
| C6 | temperature scaling; 3 seed cấu hình mốc | mốc | 0,992 ± 0,004 | 1–2 | 83,5 ± 7,9% | Giữ (công cụ đo) |
| C7 | `--giu-rieng-hang juniper` | C7 | 0,977 | 7 (Juniper) | 65,6% | Giữ (công cụ đo); TF-IDF 0 sót |
| C8 | ONNX, CPU 4 luồng | 500 incident | – | – | đầu-cuối 105 ms, p95 229 ms | Giữ (FP32); INT8 bỏ |

**Kết luận:**
- Cấu hình tốt nhất hiện có: **cửa sổ v2 + kết hợp DL với TF-IDF (C3)**. Kết quả: 0 TP sót ở cả 3 seed, giảm khoảng 99% FP trên test mốc. Muốn dùng: dựng benchmark với `--cua-so-v2` rồi đánh giá với `--ket-hop`.
- Mọi thay đổi model (DAPT, backbone lớn, hard-negative, giai đoạn 1 lớn) làm PR-AUC tăng nhẹ nhưng không hết sót TP. Các TP bị sót luôn là TP có nhãn đáng ngờ hoặc mất bằng chứng do cách cắt cửa sổ. Sửa đầu vào (C5) mới là thay đổi có tác dụng.
- TF-IDF ký tự là baseline rất mạnh trên benchmark này, và tổng quát hoá sang hãng mới tốt hơn DL (C7).

---

## 11. Hướng phát triển

**Nguyên tắc:** mỗi tuần làm trọn **một** phần việc nhỏ, có kết quả đo được, rồi ghi vào mục 9–10.

| Tuần | Việc chính | Đầu ra |
|---|---|---|
| **5** | Dựng benchmark bằng regex công khai (`--n 3000`, nhãn v1 và v2); huấn luyện giai đoạn 1–2 (≥2 epoch); đánh giá với 3 baseline | **Bộ kết quả công khai chính thức**, so sánh nhãn v1 với v2 |
| **6** | Mở rộng dữ liệu: FP khó từ `telecom_intent_config`, cấu hình đa hãng thật (CLAUDE.md B1–B2) | Benchmark khó hơn, thống kê theo hãng |
| **7** | Kết hợp DL với TF-IDF; hard-negative mining (CLAUDE.md C3–C4) | Bảng trước/sau so với mốc |
| **8** | Kiểm tra nhãn, hiệu chỉnh xác suất, độ ổn định ngưỡng nhiều seed (CLAUDE.md C5–C6) | Danh sách nhãn đã sửa, bảng theo seed |
| **9** | RQ3 (ablation: bỏ nhánh luật, chỉ attention / chỉ max-pool, BCE thay focal, bỏ giai đoạn 1; đường recall–giảm FP ở 100/99/95%). RQ4: nếu có GPU (Kaggle/Colab, **chỉ dữ liệu công khai**) thử mmBERT-base / SecureBERT 2.0 | Bảng ablation, biểu đồ |
| **10** | Tổng hợp, viết báo cáo cuối kỳ, demo chế độ shadow (`predict.py` → CSV kèm cửa sổ giải thích) | Báo cáo, slide, demo |

**Cập nhật sau ngày 03/12/2026** (đã làm A1, B1–B3, Phần 4, C1–C8; xem mục 10.3). Việc nên làm tiếp:
1. Quyết định định nghĩa nhãn cho đoạn cấu hình ≥10 dòng không có bí mật lấy từ file test parser (đề xuất "nhãn v4", mục 10.1 C5), rồi đo lại.
2. Chạy lại C2 (mmBERT-base) và C7 (giữ riêng một hãng) với `--cua-so-v2`.
3. Cân nhắc đặt `--cua-so-v2` + `--ket-hop` làm cấu hình chính trong `chay_tat_ca.py`, sau một cờ mới để vẫn tái lập được A1.
4. B4 (CredData/SecretBench) khi người dùng đồng ý hoặc có tài khoản.

**Nếu còn thời gian:**
- Mở rộng dữ liệu theo thứ tự ở mục 5.
- Hiệu chỉnh xác suất (temperature scaling) để ngưỡng ổn định hơn.
- Chưng cất: LLM lớn gán nhãn mềm, HybridMIL làm model nhỏ chạy hằng ngày.
- Xuất model sang ONNX để chạy nhanh trên CPU; đo độ trễ mỗi incident.
- Phát hành benchmark dưới dạng **script dựng** (mục 13).

---

## 12. Thiết kế thí nghiệm

| Câu hỏi | Thí nghiệm | Số đo |
|---|---|---|
| RQ1: trọng số luật học được có hơn cấu hình mặc định? | B0 vs B1 vs DL, cùng recall | % giảm FP @recall 100%, CI95 |
| RQ2: nhãn tự động (LLM) đáng tin đến đâu? | Nhãn người vs từng nguồn nhãn tự động; chỉ nhãn người vs nhãn người + tự động | Cohen's κ; PR-AUC trên holdout |
| RQ3: ngưỡng và ràng buộc an toàn | Ngưỡng recall 100/99/95%; ablation các nhánh | Đường recall – giảm FP |
| RQ4: DL có hơn ML cổ điển? | B2 (TF-IDF+LR) vs HybridMIL; có/không giai đoạn 1, DAPT | PR-AUC, giảm FP, số TP sót |

**Tiêu chí chấp nhận:** một cấu hình chỉ được đề xuất khi **giữ 100% TP trên tập test**, với ngưỡng chọn trên val (không chọn lại ngưỡng sau khi xem test). Precision được quy đổi theo tỉ lệ TP giả định (`--prevalence`) để không bị tỉ lệ TP của benchmark làm đẹp số.

---

## 13. License, hạn chế và quy tắc làm việc

**License cần nhớ:**
- **Prowl** (dữ liệu và encoder) là **CC BY-NC**: chỉ dùng phi thương mại. Nghiên cứu thì được.
- **NetConfigQA2.1** là **CC BY-ND**: không phân phối bản đã sửa. Vì vậy **không phát hành lại benchmark đã dựng**, chỉ phát hành script dựng.
- Bộ regex viết lại từ netconan (Apache 2.0) và RANCID (BSD 3-clause); khi công bố, trích dẫn hai nguồn này.

**Hạn chế:**
- Benchmark công khai dễ hơn và payload ngắn hơn thực tế (mục 5).
- Nhãn tự động từ LLM có thể sai đồng loạt: dùng trọng số < 1 và kiểm tra mẫu.

**Quy tắc làm việc với repo:**
1. **Không commit** `data/`, `models/`, `runs/`, hay bất kỳ dữ liệu, bộ luật, đường dẫn hoặc số liệu nào không công khai. Trước mỗi lần push, chạy `git status` và `git diff --cached`.
2. Báo cáo và tài liệu công khai chỉ dùng số liệu từ dữ liệu công khai.
3. Tính năng làm thay đổi dữ liệu sinh ra phải có **cờ tùy chọn** (như `--nhan-v2`), để vẫn tái lập được kết quả cũ.
4. Mỗi thí nghiệm ghi vào một `runs/<tên>` riêng và cập nhật mục 9–10 của tài liệu này.
