# Tóm tắt cho slide (K6, cập nhật theo vòng 2 ở V6)

Nguồn số liệu: `BAO_CAO_CUOI_KY.md` (mục 4a, 4b là kết quả chính; mục 5.0 là phần lý thuyết) và mục 10.1 của
`TIEN_DO_VA_HUONG_PHAT_TRIEN.md` (phần V). Mọi số đo trên dữ liệu và luật công khai. Kết quả chính là **hai vòng đo trên tập
giữ kín** (vòng 1: chia4–6; vòng 2: chia7–9); số của cách chia gốc chỉ là giai đoạn phát triển.

## 1. Ý chính (18 ý)

1. **Bài toán.** DLP dựa trên regex tạo rất nhiều báo động giả (FP). Mục tiêu: model đặt sau DLP tự đóng FP, với ràng buộc
   **không sót cảnh báo thật (TP)**: ngưỡng chọn trên val để giữ 100% TP val.
2. **Dữ liệu công khai.** Không có dataset DLP công khai có nhãn, nên dựng benchmark **NexusLeak-Pub**: 12.000 incident ghép
   từ 22 nguồn công khai, bộ **25 regex công khai** (netconan/RANCID, định dạng hash), chia train/val/test theo nhóm nguồn.
3. **Regex một mình gần như vô dụng.** Học trọng số trên vector 25 luật (B1) chỉ giảm 1,5–4,5% FP ở recall 100% (cách chia
   gốc), vì luật nào cũng khớp ở cả TP lẫn FP. Phải đọc nội dung quanh chuỗi khớp.
4. **Model HybridMIL.** Encoder nhỏ ettin-encoder-32m đọc ≤ 8 cửa sổ quanh chuỗi khớp, multiple-instance learning (attention ⊕
   max-pool) + vector luật; chỉ ra cửa sổ quyết định. Huấn luyện 2 giai đoạn (chuỗi bí mật có nhãn người → incident).
5. **Sửa dữ liệu có tác dụng hơn sửa model.** Lỗi cắt cửa sổ làm mất bằng chứng ở mép (sửa bằng cửa sổ v2: DL từ 1–2 TP sót
   mỗi seed còn 0 ở cả 3 seed, nhãn v2). DAPT, hard-negative mining, giai đoạn 1 lớn, backbone lớn, CredData: không cải thiện.
6. **Giai đoạn phát triển trông rất tốt…** Cách chia gốc, nhãn v4: DL 0 TP sót ở 5 seed, giảm FP **97,5 ± 1,5%**, hơn TF-IDF
   (75,6%) 21,9 điểm (KTC 95%: 20,0–23,8).
7. **…nhưng không giữ được.** Nhãn v4 được chỉnh sau khi xem TP bị sót trên test. Trên 3 cách chia khác: DL sót TP ở **8/9 run**,
   ngang TF-IDF (97,5% so với 97,8%; hiệu −3,4 đến +1,4 điểm).
8. **Vòng 1: quy trình chốt viết trước.** Commit K0 (07/12/2026) trước mọi thí nghiệm: 4 tập dev + 3 tập giữ kín (chia4–6),
   12 phương pháp ứng viên, luật chọn "ít TP sót nhất", cam kết chạy K4 **một lần**.
9. **Vòng 1 chọn phương pháp suy biến.** Luật chọn **`DL_ens@le0.1`** (ensemble 3 seed, ngưỡng hạ 10 lần): trên tập giữ kín
   **0 TP sót nhưng chỉ giảm 32,9% FP** (0,0 / 97,8 / 0,9%), kém TF-IDF (94,5%, sót 2 TP) **61,6 điểm**. Lề nhân trên xác suất
   phụ thuộc một TP val duy nhất (điểm FP sát 0, TP val thấp nhất 0,019 → ngưỡng 0,0019).
10. **Câu hỏi thật sự: vì sao không phương pháp nào giữ 0 sót ổn định?** Ở mọi lần đo (dev, chia4–6), mọi phương pháp lọc FP
    tốt đều thỉnh thoảng sót TP. Đây là trọng tâm của vòng 2.
11. **Lý thuyết (conformal).** Ngưỡng = điểm TP val thấp nhất. Nếu điểm TP val và test hoán đổi được: **P(0 sót) = n/(n+m)**,
    **E[số TP sót] = m/(n+1)**, **không phụ thuộc model** khi ngưỡng đặt tại TP val thấp nhất (kết quả đã biết của conformal prediction; đề tài áp dụng và kiểm chứng). Ví dụ chia7: n = 269, m = 324 → P(0 sót) ≈ 0,45, kỳ vọng sót 1,2;
    0 sót ở cả 3 tập chỉ ≈ 0,13. Muốn P(0 sót) ≥ 0,95 với m = 300 cần ≥ 5.700 TP val.
12. **Kiểm chứng trên 10 tập** (7 tập chọn + chia7–9). Công thức đúng khi kiểm bằng mô phỏng và hoán vị. TF-IDF sót 7 (v4) /
    15 (v5) so với kỳ vọng 10,2; các phương pháp DL 13–18 (×1,3–1,8), không có ý nghĩa ở mức 0,05 khi tính tương quan nhóm.
    80–95% lượt sót là file kiểm thử batfish (chỉ ~10% TP test): **cụm nguồn có tương quan**, không phải lỗi của một model.
13. **Vòng 2: luật mới có mức sàn.** Commit V0 (09/12/2026) trước mọi thí nghiệm: loại phương pháp có giảm FP nhỏ nhất qua
    7 tập chọn < 80%, rồi chọn ít TP sót nhất. Ghi rõ luật viết sau khi xem 7 tập chọn. Chọn **`DL_ens + TF-IDF`** (v4) và
    **`DL_ens@le0.5`** (v5). Dự đoán số TP sót và giảm FP được commit trước khi huấn luyện trên chia7–9.
14. **Kết quả vòng 2 (chia7–9, 862 TP / 4.567 FP, nhãn v4).** `DL_ens + TF-IDF`: **sót 1 TP, giảm FP 92,9%**, hơn TF-IDF
    (91,0%, cũng sót 1) **+2,0 điểm** (KTC 95%: 1,6–2,5), nhưng hiệu đổi dấu theo cách chia (−0,3 / +6,7 / −0,4). Nhãn v5:
    `DL_ens@le0.5` sót 4, giảm 87,4%, **kém TF-IDF 10,1 điểm**.
15. **Dự đoán đúng và sai.** Số TP sót của **mọi** phương pháp nằm trong khoảng lý thuyết 0–8 (đúng). Giảm FP thấp hơn dự đoán
    ~98% ở cả hai nhãn (sai): ở mỗi nhãn có một tập mà một TP val điểm rất thấp kéo ngưỡng xuống (84,1% và 63,1%).
16. **Đường biên an toàn – giảm FP trên 6 tập giữ kín (nhãn v4, 1.777 TP).** 0 sót ↔ 88,4% (`HOAC(DL_ens, TF-IDF)`, chưa được
    chọn trước) → 3 sót ↔ 92,7% (TF-IDF) → 4 sót ↔ 95,5% (`DL_ens + TF-IDF`). Không phương pháp nào vừa 0 sót vừa lọc ≥ 90%.
17. **Mục tiêu đúng: recall có bảo đảm.** Recall ≥ 98% với độ tin cậy 0,9 (ngưỡng ở TP val thấp thứ hai): `DL_ens + TF-IDF`
    lọc **98,8% FP**, recall đo được 99,1% (v4, 10 tập); giảm FP ổn định hơn (chia8: 84,1% → 97,8%). Recall 99% không bảo đảm
    được ở 5/10 tập vì val quá nhỏ.
18. **Kết luận và giá trị thực tế.** DL **không hơn TF-IDF một cách tin cậy**; giá trị của DL là khi kết hợp với TF-IDF và ở khả
    năng giải thích. Cả hai vượt xa CredSweeper (0%) và LLM zero-shot (Qwen2.5-7B: 9,8%, sót 1 TP). Đóng góp chính: **0 TP sót
    với ngưỡng chọn trên val bị giới hạn bởi số TP val, không bởi model**. HybridMIL chạy **~0,1 giây/incident trên CPU**.

## 2. Hình nên dùng (`docs/hinh/`)

| Hình | Dùng cho ý | Ghi chú |
|---|---|---|
| `kien_truc.png` | 4 | kiến trúc HybridMIL |
| `ket_qua_chia_goc.png` | 3, 6 | cách chia gốc (giai đoạn phát triển), kèm B3 CredSweeper và B4 LLM; ghi rõ "không phải kết quả chính" |
| `chia_lai.png` | 7 | 3 cách chia dev H1: lợi thế của DL biến mất |
| `cua_so_v2.png` | 5 | trước/sau sửa lỗi cắt cửa sổ |
| `an_toan_nguong.png` | 8, 9 | vòng 1: dev | giữ kín, điểm ★ là phương pháp chọn trước |
| `ket_qua_chinh.png` | 9 | kết quả vòng 1 (K4): 12 phương pháp, nhãn v4 và v5 |
| `conformal_10_tap.png` | 11, 12 | **hình quan trọng nhất cho phần lý thuyết**: số TP sót đo được so với m/(n+1), P(0 sót), tổng qua 10 tập với khoảng 90% |
| `chon_vong2.png` | 13 | luật vòng 2 trên 7 tập chọn: mức sàn 80% loại TF-IDF và các HOẶC (nhãn v4); `chon_vong2_v5.png` cho v5 |
| `hai_vong.png` | 14, 16 | **kết quả hai vòng**: 12 phương pháp trên 6 tập giữ kín, đường biên, điểm chọn ở vòng 1 và vòng 2 |
| `an_toan_nguong_v5.png` | phụ | vòng 1, nhãn v5 |
| `tong_quat_hoa.png` | phụ | hãng chưa thấy (Juniper, Huawei) |
| `ablation.png` | phụ | ablation 3 seed trên cách chia gốc |

Gợi ý một slide "quy trình hai vòng": dev → luật chọn (commit K0) → chia4–6 (chạy một lần) → phát hiện lỗi luật và giới hạn
"0 sót" → lý thuyết + luật có mức sàn + dự đoán (commit V0, V2, V3) → chia7–9 (chạy một lần) → so dự đoán với đo được. Kèm ảnh
chụp lịch sử commit trên GitHub. Một slide "ví dụ bằng số" cho ý 11 (n = 269, m = 324) dễ hiểu hơn công thức.

## 3. Năm câu hỏi phản biện khó nhất

**1. "Vòng 1 âm, vòng 2 em sửa luật rồi đo lại. Đó chẳng phải là chọn đến khi có kết quả đẹp sao?"**
Không, vì ba lý do. (a) Vòng 1 được giữ nguyên số và báo đầy đủ (mục 4a); vòng 2 không thay nó. (b) Vòng 2 đo trên tập giữ kín
**mới** (chia7–9), chưa từng huấn luyện hay chấm điểm; luật, phương pháp được chọn và dự đoán đều được commit trước, và code chấm
điểm từ chối tập đó nếu thiếu cờ. (c) Quy trình ghi rõ luật vòng 2 viết sau khi xem 7 tập chọn, nên bước chọn chỉ là mô tả;
phần kiểm chứng là chia7–9. Và kết quả vòng 2 cũng không "đẹp": giảm FP thấp hơn dự đoán ở cả hai nhãn, và ở nhãn v5 phương
pháp được chọn kém TF-IDF 10 điểm.

**2. "Model của em vẫn sót TP. Sao không làm model tốt hơn cho đến khi 0 sót?"**
Vì với ngưỡng đặt bằng TP val thấp nhất, xác suất 0 sót là n/(n+m), khoảng 0,5 mỗi tập, **bất kể model** (mục 5.0). Model hoàn
hảo trên val cũng không thay đổi được điều đó; chỉ có nhiều TP val hơn mới giúp (cần ~5.700 TP val để đạt 0,95). Đo trên 10 tập
khớp bậc của lý thuyết; mọi số TP sót của vòng 2 nằm trong khoảng đã dự đoán. Vì vậy mục tiêu đúng là recall có bảo đảm (ví dụ
≥ 98% với độ tin cậy 0,9), không phải "0 sót".

**3. "Sao không chọn HOẶC(DL_ens, TF-IDF)? Nó nằm trên đường biên ở cả hai vòng."**
Vì nó chưa từng được chọn trước: vòng 1 nó sót 2 TP trên dev; vòng 2 (nhãn v4) nó bị mức sàn loại vì chỉ lọc 75,6% ở cách chia
cũ. Chọn nó bây giờ là chọn sau khi xem 6 tập giữ kín. Báo cáo ghi nó là ứng viên cần kiểm chứng riêng trên tập giữ kín mới
(chia10 trở đi), cùng với ngưỡng recall có bảo đảm.

**4. "Deep learning không hơn TF-IDF, vậy dùng DL làm gì?"**
Trên 6 tập giữ kín, DL một seed thua hoặc ngang TF-IDF tuỳ cách chia. Nhưng trung bình DL và TF-IDF lọc nhiều FP nhất ổn định
nhất (v4: 95,5% so với TF-IDF 92,7% trên 6 tập, đổi lại sót 4 TP so với 3; vòng 2 +2,0 điểm, KTC 1,6–2,5), và DL chỉ ra cửa sổ quyết định cho chuyên viên.
Nếu buộc phải chọn một phương pháp đơn lẻ, TF-IDF đơn giản và ổn định hơn (cả trên hãng chưa thấy: Juniper 0 sót, 97,6%).

**5. "Benchmark tổng hợp thì kết quả có ý nghĩa gì cho DLP thật?"**
Con số giảm FP không chuyển sang vận hành thật được, và báo cáo nói rõ điều đó. Cái chuyển được là phương pháp: (a) regex một
mình không lọc được FP ở recall 100%; (b) với ngưỡng chọn trên val, xác suất sót TP do số TP val quyết định, nên phải tính
trước n/(n+m) và đặt mục tiêu recall có bảo đảm; (c) phải đánh giá trên nhiều cách chia, có tập giữ kín tách theo thời gian, và
viết dự đoán trước khi đo. Tập giữ kín ở đây chỉ khác cách chia, cùng bộ sinh, nên vẫn dễ hơn dữ liệu thật.
