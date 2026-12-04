# Demo chế độ shadow (N7)

Ở chế độ *shadow*, model chạy **sau** hệ thống DLP và chỉ ghi kết quả ra CSV. Model không đóng hay sửa incident nào; chuyên viên vẫn xử lý như cũ và có thể so kết quả của model với quyết định của mình. Dữ liệu dưới đây là tập test của benchmark công khai `pub_v4_cs2_n12000` (nhãn v4 + cửa sổ v2).

## 1. Lệnh chạy

```powershell
$PY = ".\.venv\Scripts\python.exe"
& $PY -X utf8 code\predict.py --ckpt runs\n2_v4_cs2_s2026\best --data data\processed\pub_v4_cs2_n12000\test.jsonl --out runs\n2_v4_cs2_s2026\du_doan_test.csv --kem-doan
```

- `--ckpt`: model cấu hình chính thức (N2, seed 2026).
- Ngưỡng mặc định là `nguong_recall100_val` lưu trong `config.json` của checkpoint, tức ngưỡng cao nhất giữ 100% TP trên val khi lưu checkpoint (0,0123). Muốn dùng ngưỡng khác thì thêm `--nguong`.
- `--kem-doan`: ghi thêm đoạn quanh chuỗi khớp của cửa sổ quyết định. Giá trị được che: giữ 4 ký tự đầu, chữ và số còn lại thay bằng `•`. Bỏ cờ này thì CSV không chứa nội dung nào của payload.

Kết quả chạy ngày 04/12/2026 (GPU, khoảng 3,6 phút cho 1.947 incident khi GPU đang chạy song song 4 thí nghiệm khác):

```
[i] 1947 incident | ngưỡng 0.0123 | giữ alert 236 (12.1%)
```

| | Số incident | Model giữ alert | Model lọc |
|---|---|---|---|
| TP | 211 | **211 (100%)** | 0 |
| FP | 1.736 | 25 | **1.711 (98,6%)** |

Số này khớp với `evaluate.py` cho cùng model (`runs/n2_v4_cs2_s2026/danh_gia/ket_qua.json`: ngưỡng 0,0123, 0 TP sót, 25 FP còn lại, giảm 98,6%).

## 2. Các cột của CSV

| Cột | Ý nghĩa |
|---|---|
| `id` | mã incident |
| `dest_host` | đích gửi (host) |
| `diem` | P(TP) do model chấm, từ 0 đến 1 |
| `canh_bao` | 1 = giữ alert để chuyên viên xem (điểm ≥ ngưỡng); 0 = model đề xuất đóng là FP |
| `luat_khop` | các luật khớp trong payload: G01–G25 là luật DLP; `NH_*` là regex nhiễu, chỉ là đặc trưng và không sinh incident |
| `cua_so_quyet_dinh` | luật của cửa sổ có điểm cao nhất, tức cửa sổ model dựa vào nhiều nhất |
| `trong_so_attention` | trọng số attention của cửa sổ đó (0–1) |
| `doan_da_che` | (chỉ khi `--kem-doan`) khoảng 50 ký tự hai bên chuỗi khớp, chuỗi khớp nằm trong `⟦ ⟧` và đã che |

## 3. Mười dòng mẫu

Chọn ngẫu nhiên (seed 7) trong mỗi nhóm, mỗi dòng một loại nội dung khác nhau; riêng 2 ca khó là các trường hợp cực trị. Cột "Nhãn" lấy từ benchmark; CSV của shadow không có cột này.

| # | Nhóm | id | Nhãn | Loại nội dung · vỏ | Điểm | Cảnh báo | Cửa sổ quyết định (luật · attention) | Đoạn quanh chuỗi khớp (đã che) |
|---|---|---|---|---|---|---|---|---|
| 1 | FP bị lọc | pub-007529 | FP | tài liệu lệnh · API trợ lý AI | 0,000365 | 0 | G19 · 0,237 | `config)# Configure a Key Chain for Authentication ⟦user•••• ••••• •••••• <••••••••>⟧ neighbor 192.0.2.188 password <password>` |
| 2 | FP bị lọc | pub-007889 | FP | template Jinja · chat UI | 0,001407 | 0 | G24 · 0,316 | `ví dụ fw-east-42. Đặt password mẫu là ⟦pass••••=<•••••••••••>⟧ trong tài liệu, IP lấy dải tài liệu 198.51.100.38` |
| 3 | FP bị lọc | pub-005834 | FP | mã nguồn · API (đọc file) | 0,002530 | 0 | G24 · 0,649 | `[[ -n "$DB_PASSWORD" ]] && cmd+=(--⟦pass••••="$••_••••••••⟧")` |
| 4 | FP bị lọc | pub-001731 | FP | SQL seed · chat UI | 0,002370 | 0 | G13 · 0,325 | `('efxjbt@example.com', '⟦$2a$••$•••…⟧');` |
| 5 | TP được giữ | pub-002338 | TP | cấu hình Junos (bộ sinh) · web | 1,000000 | 1 | G23 · 0,138 | `set protocols bgp group IBGP neighbor 172.26.199.95 ⟦auth••••••••••-••• "$•$••••…"⟧` |
| 6 | TP được giữ | pub-000763 | TP | cấu hình Cisco IOS (bộ sinh) · chat UI | 1,000000 | 1 | G25 · 0,213 | `description to_acc.site-a.85 ⟦ip a•••••• ••.•••.•••.••⟧ 255.255.255.252` |
| 7 | TP được giữ | pub-003183 | TP | cấu hình thật NetConfigQA · web | 1,000000 | 1 | G25 · 1,000 | `interface GigabitEthernet0/7 ⟦ip a•••••• ••.••.••.••⟧ 255.255.255.0` |
| 8 | TP được giữ | pub-000017 | TP | cấu hình Huawei VRP (bộ sinh) · chat UI | 1,000000 | 1 | G25 · 0,215 | `description to_agg-br02-62 ⟦ip a•••••• ••.••.•••.•••⟧ 255.255.255.252` |
| 9 | Ca khó: TP điểm thấp nhất | pub-011532 | TP | file test batfish dán sau tài liệu markdown · API | 0,014624 | 1 | G25 · 0,844 | `router bgp 2 redistribute static ⟦neig•••• ••.•.•.•⟧ remote-as 3` |
| 10 | Ca khó: FP bị giữ, điểm cao nhất | pub-002718 | FP | file test batfish (FP theo nhãn v4) · gateway LLM | 0,999987 | 1 | G06 · 1,000 | `! ⟦host•••• ••••••••-••••••••⟧ ! interface Loopback0 ipv4 address 1.1.1.1` |

**Đọc các dòng mẫu:**
- *FP bị lọc (1–4):* các luật mật khẩu/hash đều khớp, nhưng giá trị là placeholder (`<password>`, `$DB_PASSWORD`), dữ liệu mẫu, hoặc nằm trong tài liệu/mã nguồn. Chỉ nhìn vector luật thì không phân biệt được với TP; model đọc nội dung cửa sổ nên chấm dưới 0,003.
- *TP được giữ (5–8):* model chấm gần 1. Cửa sổ quyết định là khoá xác thực BGP hoặc IP nội bộ RFC 1918, đúng là bằng chứng rò rỉ.
- *Ca khó 9:* TP có điểm thấp nhất, chỉ cao hơn ngưỡng (0,0123) một chút. Bằng chứng duy nhất là `neighbor 10.x.x.x` trong một file test, dán sau tài liệu có lệnh mẫu. Model vẫn đặt attention 0,84 vào đúng cửa sổ đó. Đây cũng là TP mà phương pháp kết hợp DL + TF-IDF bỏ sót ở seed 1 (N2).
- *Ca khó 10:* FP theo nhãn v4 (file test batfish ≥ 10 dòng, không có bí mật, IP `1.1.1.1`), nhưng model chấm 0,99999. Model vẫn coi "cấu hình đầy đủ có hostname" là TP. Trong 25 FP còn bị giữ, 19 thuộc đúng ranh giới định nghĩa này (file batfish bị nhãn v4 đổi thành FP). 6 FP còn lại gồm 3 template Jinja, 2 nhiễu web và 1 tài liệu lệnh. Ở chế độ shadow, chuyên viên sẽ thấy và đóng chúng như bình thường.

## 4. Độ trễ trên CPU

Lấy từ C8 (mục 10.1 của `TIEN_DO_VA_HUONG_PHAT_TRIEN.md`). Đo trên model cùng kiến trúc và cùng kích thước (ettin-encoder-32m, cửa sổ v2; checkpoint `runs/c5_cua_so_v2`), CPU Xeon E5-2686 v4, không dùng GPU, batch 1, 500 incident test. **Chưa đo lại** riêng cho checkpoint N2; kiến trúc và số cửa sổ giống nhau nên độ trễ dự kiến tương đương.

| ms / incident (trung bình / trung vị / p95) | 4 luồng | 1 luồng |
|---|---|---|
| Đầu-cuối: regex + cắt cửa sổ + tokenize + model ONNX | 104,7 / 90,8 / 229,1 | 241,7 / 198,8 / 582,1 |
| Chỉ model, PyTorch CPU | 82,1 / 70,8 / 186,8 | 233,4 / 193,1 / 552,5 |

Khoảng 0,1 giây mỗi incident với 4 luồng CPU là đủ để chấm từng cảnh báo trong chế độ shadow.
