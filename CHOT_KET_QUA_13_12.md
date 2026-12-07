# Chốt kết quả trên tập test giữ kín (hạn thí nghiệm 12/12/2026)

File này dành cho **Claude Code trên máy mới**, làm sau `HOAN_THIEN_12_12.md` (H1–H12 đã xong). Người dùng chỉ cần nói *"đọc CHOT_KET_QUA_13_12.md rồi làm"*. Làm K0 → K7 theo thứ tự, không cần hỏi lại. Trả lời người dùng bằng tiếng Việt.

## Vì sao cần đợt này

H1 cho thấy kết quả chính trên cách chia gốc **không giữ được** trên 3 cách chia mới. Ở recall 100%, DL sót TP ở 8/9 run và chỉ ngang TF-IDF. Nguyên nhân có hai:
1. **Ngưỡng recall 100% chọn trên val rất mong manh:** nó do vài TP val có điểm thấp nhất quyết định, nên dao động mạnh theo seed và theo cách chia.
2. **Nhóm TP ranh giới:** file test parser batfish có IP nội bộ nhưng không có bí mật. Nhãn v4 tách nhóm này thành TP hay FP chỉ dựa vào IP RFC 1918.

Đợt này thử các cách **có nguyên tắc** để giải quyết hai vấn đề trên: ensemble nhiều seed, lưới an toàn, lề cho ngưỡng, và một định nghĩa nhãn rõ ràng hơn. Quan trọng nhất là chốt kết quả cuối cùng trên **tập test giữ kín**, chưa ai xem, theo một quy trình viết ra **trước khi** chạy. Đây là cách làm chuẩn để tránh "chỉnh theo test" (đúng lỗi mà nhãn v4 đã mắc phải).

**Hạn:** thí nghiệm xong **trước hết ngày 12/12/2026**, báo cáo cập nhật xong **trước hết 13/12**. Nếu thiếu thời gian thì bỏ K3 (nhãn v5) trước, nhưng **phải làm K4** (đánh giá trên tập giữ kín).

---

## Quy tắc (như các file trước, cộng thêm quy tắc "giữ kín")

1. Chỉ dùng dữ liệu công khai. Không commit `data/`, `models/`, `runs/`. Mỗi mục một commit (`K1:`, `K2:`…), rồi push. Cập nhật mục 9–10 của `TIEN_DO_VA_HUONG_PHAT_TRIEN.md` (nhật ký tuần 5).
2. Báo cáo trung thực. **Kết quả trên tập giữ kín được báo cáo đúng như đo được, dù tốt hay xấu.** Không chạy lại K4 với cấu hình khác sau khi đã xem kết quả của nó.
3. **Tập phát triển (dev)** gồm cách chia cũ, `chia1`, `chia2`, `chia3`. Được xem, phân tích và chọn phương pháp trên các tập này.
4. **Tập giữ kín** gồm `chia4`, `chia5`, `chia6`, dựng ở K1.
   - Trước K4: **không** huấn luyện, **không** chấm điểm, **không** mở file test của chúng, **không** in thống kê nhãn của test.
   - Chỉ được ghi kích thước split và kiểm tra rằng dựng thành công.
5. Không sửa quy tắc nhãn v4. Nhãn v5 (K3) là **cờ mới**, định nghĩa chỉ dựa trên **siêu dữ liệu nguồn**, viết ra trước khi chạy.
6. Thay đổi dữ liệu sinh ra thì phải đặt sau cờ mới; mặc định giữ nguyên.

```powershell
git pull
$PY = ".\.venv\Scripts\python.exe"
$GD1 = "runs\gd1_ettin-encoder-32m_daydu\best"
```

---

## K0. Viết quy trình trước (pre-registration)

Tạo `docs/quy_trinh_chot.md` **trước khi chạy bất cứ thứ gì** và commit ngay (`K0: quy trình chốt kết quả`). Nội dung:
- Danh sách tập dev và tập giữ kín.
- Các phương pháp ứng viên (K2, K3), và **luật chọn phương pháp cuối** (xem K2, bước 4).
- Đúng các số sẽ báo cáo ở K4:
  - TP sót (từng run và tổng);
  - giảm FP (TB ± ĐLC qua 9 run);
  - KTC bootstrap;
  - tỉ lệ run có 0 TP sót.
- Cam kết: K4 chạy **một lần**; nếu có lỗi kỹ thuật (crash) thì được chạy lại đúng cấu hình đó, và ghi lại.

Commit này có timestamp trên GitHub nên là bằng chứng quy trình được viết trước khi có kết quả. Ghi điều này vào báo cáo.

## K1. Dựng 3 tập giữ kín

Dựng `--n 12000 --cua-so-v2 --nhan-v4 --muoi-chia chia4` (rồi `chia5`, `chia6`) → `data\processed\k1_v4_chia{4,5,6}`. Chỉ ghi kích thước train/val/test và số nhóm nguồn chung với test của các tập dev; **không ghi số TP/FP của test**. Nếu làm K3 thì dựng thêm bản `--nhan-v5` của cùng 3 cách chia.

## K2. Phương pháp chống "ngưỡng mong manh" (chỉ trên tập dev)

Viết `code/ket_hop_nang_cao.py`. Script chấm lại điểm **val và test** cho mọi run có sẵn, vì `evaluate.py` hiện chỉ lưu `diem_test_DL.csv`. Chấm cho các tập dev nhãn v4:
- cách chia cũ: run N2, 5 seed;
- `chia1–3`: run H1, 3 seed mỗi cách chia.

TF-IDF tính lại giống `evaluate.py`. Lưu điểm ra `runs\k2_diem\<run>\diem_{val,test}.csv` để không phải chấm lại.

Các phương pháp ứng viên (ngưỡng luôn chọn trên **val**):

| Tên | Định nghĩa |
|---|---|
| `DL` | như cũ (một seed) |
| `TFIDF` | B2 như cũ |
| `DL_ens` | trung bình xác suất của 3 seed (2026, 1, 2) trên cùng cách chia; ngưỡng recall 100% trên val của điểm ensemble |
| `DL_ens+TFIDF` | trung bình của `DL_ens` và TF-IDF |
| `HOAC(DL_ens, TFIDF)` | lưới an toàn: giữ alert nếu **bất kỳ** phương pháp nào giữ, mỗi phương pháp với ngưỡng recall 100% của riêng nó |
| `DL_ens@le` | lề cho ngưỡng: ngưỡng = α × (điểm thấp nhất của TP val), với α ∈ {0,5; 0,2; 0,1} |
| `HOAC(DL_ens@le, TFIDF)` | kết hợp hai cách trên |

Làm:
1. Tính mọi phương pháp trên 4 tập dev. Báo: TP sót, giảm FP, số tập có 0 sót.
2. Hình `docs/hinh/an_toan_nguong.png`: trục x là giảm FP, trục y là tổng TP sót trên 4 tập dev; mỗi phương pháp một điểm.
3. Kiểm tra thêm: DL ensemble có giảm dao động so với DL một seed không (so ĐLC).
4. **Luật chọn** (đã ghi ở K0): trong các phương pháp có **tổng TP sót nhỏ nhất** trên 4 tập dev, chọn phương pháp có **giảm FP trung bình cao nhất**. Ghi tên phương pháp được chọn vào `docs/quy_trinh_chot.md` (commit riêng, **trước** K4).

Commit `K2: ensemble, lưới an toàn, lề ngưỡng (tập dev)`.

## K3. (Nếu kịp) Nhãn v5 dựa trên nguồn

**Vấn đề:** nhãn v4 tách file test parser batfish thành TP hay FP chỉ dựa vào việc có IP RFC 1918 hay không. Hai nhóm gần như giống hệt nhau, và đây là nguồn gốc của mọi TP bị sót (H1, H3, H4, H10).

**Quy tắc v5** (cờ `--nhan-v5`, gồm v4): một đoạn cấu hình công khai lấy từ **bộ file kiểm thử parser** (nguồn `batfish_configs`; xem trường nguồn/đường dẫn trong `load_configs()`), nếu **không có giá trị bí mật** (định nghĩa như v4), thì là FP, **bất kể có IP nội bộ hay không**.
- Lý do: đó là file kiểm thử của phần mềm, không phải dữ liệu hạ tầng của tổ chức nào.
- Đoạn có giá trị bí mật vẫn là TP như cũ.
- Các nguồn khác giữ nguyên v4.

Chỉ dùng siêu dữ liệu nguồn, không dùng điểm của model hay danh sách TP bị sót.

Làm:
1. Thêm cờ và ghi `v5_doi_nhan.jsonl`. Ghi số nhãn đổi so với v4 trên tập dev (cách chia cũ và `chia1–3`).
2. Xem bằng mắt 20 mẫu bị đổi, chọn ngẫu nhiên.
3. Chạy cấu hình chính thức 3 seed trên 4 tập dev nhãn v5 (12 run; cách chia cũ chỉ cần dựng lại benchmark với `--nhan-v5`).
4. Chạy lại K2 trên các run này. Áp dụng luật chọn của K0 cho nhãn v5 **riêng**, ghi vào `docs/quy_trinh_chot.md` trước K4.

Báo cáo cần nói rõ: v5 là **định nghĩa bài toán khác** (hẹp hơn), không phải "sửa cho model đẹp hơn". Kết quả v4 và v5 phải trình bày song song, không thay thế nhau.

Commit `K3: nhãn v5 theo nguồn`.

## K4. Đánh giá một lần trên tập giữ kín

Chỉ làm sau khi K0 và K2 (và K3 nếu có) đã commit phương pháp được chọn.

1. Huấn luyện cấu hình chính thức 3 seed (2026, 1, 2) trên `k1_v4_chia{4,5,6}` → 9 run `runs\k4_v4_chia<k>_s<seed>`. Nếu có K3 thì thêm `k1_v5_chia{4,5,6}` → 9 run.
2. Chạy `evaluate.py --ket-hop` và `ket_hop_nang_cao.py`.
3. Báo cáo **tất cả** phương pháp, không chỉ phương pháp được chọn: TF-IDF, DL, DL + TF-IDF, `DL_ens`, các lưới an toàn, và phương pháp được chọn ở K2 (đánh dấu rõ).
4. Bootstrap KTC (`code/khoang_tin_cay.py`) cho phương pháp được chọn, so với TF-IDF.
5. Bảng K4: mỗi cách chia một dòng, thêm dòng gộp. Cột gồm: test TP/FP, rồi TP sót / giảm FP cho từng phương pháp.

**Xong khi** có bảng K4 và một câu kết luận trung thực: trên tập giữ kín, phương pháp được chọn có giữ 0 TP sót không, giảm bao nhiêu FP, và hơn hay ngang TF-IDF.

Commit `K4: kết quả trên tập giữ kín`.

## K5. Sắp xếp lại báo cáo cuối kỳ quanh kết quả chốt

Sửa `BAO_CAO_CUOI_KY.md`:
1. **Kết quả chính = bảng K4** (tập giữ kín, nhiều cách chia, nhiều seed). Ghi rõ quy trình K0 (link commit). Bảng 1–2 cũ chuyển xuống thành "kết quả trên cách chia gốc (giai đoạn phát triển)". Bảng 1b (H1) thành "tập dev".
2. Viết lại **Tóm tắt**, **Đóng góp**, **RQ3**, **RQ4**, **Hạn chế** và **Hướng phát triển** theo kết quả K2–K4. Giữ phong cách nói thẳng như hiện tại.
3. Thêm một mục ngắn **"Bài học phương pháp"**: chỉnh nhãn sau khi xem test, ngưỡng recall 100% mong manh, và cách đợt này xử lý (dev và tập giữ kín, quy trình viết trước). Đây là đóng góp phương pháp luận của đề tài.
4. Cập nhật hình `ket_qua_chinh.png` theo K4 (sửa `code/ve_hinh.py`), thêm `an_toan_nguong.png`.
5. Đọc lại toàn bộ: không còn câu nào mâu thuẫn với K4, mọi số khớp mục 10.

Commit `K5: báo cáo cuối kỳ theo kết quả chốt`.

## K6. Bản tóm tắt cho slide

Tạo `docs/tom_tat_slide.md` (người dùng và Claude máy cũ sẽ dùng để làm slide). Nội dung:
- 12–15 ý chính, mỗi ý 1–2 câu, kèm số;
- danh sách hình nên dùng;
- 5 câu hỏi phản biện khó nhất mà hội đồng có thể hỏi, kèm câu trả lời ngắn dựa trên số liệu.

Commit `K6: tóm tắt cho slide`.

## K7. Báo lại cho người dùng

Gửi bằng tiếng Việt, ngắn gọn:
- phương pháp được chọn ở K2 và vì sao;
- bảng K4 kèm một câu kết luận;
- những gì đã đổi trong báo cáo;
- danh sách việc tuần 5 để người dùng viết báo cáo tuần.
