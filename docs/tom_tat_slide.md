# Tóm tắt cho slide (K6)

Nguồn số liệu: `BAO_CAO_CUOI_KY.md` (mục 4 là kết quả chính) và mục 10.1 của `TIEN_DO_VA_HUONG_PHAT_TRIEN.md`. Mọi số đo trên
dữ liệu và luật công khai. Kết quả chính là **tập test giữ kín (K4)**; số của cách chia gốc chỉ là giai đoạn phát triển.

## 1. Ý chính (14 ý)

1. **Bài toán.** DLP dựa trên regex tạo rất nhiều báo động giả (FP). Mục tiêu: model đặt sau DLP tự đóng FP, với ràng buộc
   **không sót cảnh báo thật (TP)**: ngưỡng chọn trên val để giữ 100% TP.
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
8. **Quy trình chốt viết trước.** Commit K0 (07/12/2026 10:44) trước mọi thí nghiệm: 4 tập dev + 3 tập test giữ kín
   (chia4–6), 12 phương pháp ứng viên, luật chọn, số sẽ báo, cam kết chạy K4 **một lần**.
9. **Chọn trên dev.** Luật "ít TP sót nhất trên 4 tập dev" chọn **`DL_ens@le0.1`** (ensemble 3 seed, ngưỡng hạ 10 lần):
   0 sót trên dev, giảm FP 68,8%. Đã biết là đổi giảm FP lấy an toàn.
10. **Kết quả chính (K4, nhãn v4, 915 TP / 4.739 FP, 9 run).** `DL_ens@le0.1`: **0 TP sót ở 3/3 cách chia nhưng giảm FP chỉ
    32,9%** (0,0 / 97,8 / 0,9%). TF-IDF: 94,5%, sót 2 TP. Hiệu **−61,6 điểm** (KTC 95%: −62,3 đến −61,0). Giả thuyết không được
    xác nhận.
11. **Vì sao sụp.** Điểm FP nằm sát 0 (trung vị 0,005–0,008), TP val thấp nhất chỉ 0,019 → ngưỡng 0,0019 thấp hơn gần hết FP. Lề
    nhân trên xác suất phụ thuộc một TP val duy nhất.
12. **Đường biên an toàn – lọc FP trên tập giữ kín.** DL một seed 95,1% nhưng sót ở 6/9 run; DL + TF-IDF **98,0 ± 0,9%**, sót TB
    3,67/915 TP (0,4%); HOẶC(DL_ens, TF-IDF) 0 sót, 93,1% (nhưng sót 2 TP trên dev, chưa kiểm chứng độc lập). Không phương pháp
    nào vừa 0 sót vừa hơn TF-IDF ở cả 3 cách chia.
13. **Mọi TP bị sót đều cùng một nhóm:** 12/12 TP bị sót trên tập giữ kín nhãn v4 là file kiểm thử parser của batfish có IP nội
    bộ, không có bí mật. Nhãn v5 (coi nhóm này là FP, viết trước khi chạy) giảm TP sót nhưng không về 0 (DL_ens 4, TF-IDF 8).
14. **Kết luận và giá trị thực tế.** Trên benchmark công khai này, DL **không hơn TF-IDF một cách tin cậy** ở recall 100%; giá trị
    của DL là khi kết hợp với TF-IDF và ở khả năng giải thích. Cả hai vượt xa công cụ có sẵn (CredSweeper 0%) và LLM zero-shot
    (Qwen2.5-7B: 9,8%, sót 1 TP). HybridMIL chạy **~0,1 giây/incident trên CPU** (0,6 s với payload > 100 KB).

## 2. Hình nên dùng (`docs/hinh/`)

| Hình | Dùng cho ý | Ghi chú |
|---|---|---|
| `kien_truc.png` | 4 | kiến trúc HybridMIL |
| `ket_qua_chia_goc.png` | 3, 6 | cách chia gốc (giai đoạn phát triển), kèm B3 CredSweeper và B4 LLM; ghi rõ "không phải kết quả chính" |
| `chia_lai.png` | 7 | 3 cách chia dev H1: lợi thế của DL biến mất |
| `cua_so_v2.png` | 5 | trước/sau sửa lỗi cắt cửa sổ |
| `an_toan_nguong.png` | 9, 11, 12 | **hình quan trọng nhất cho phần phương pháp**: dev | giữ kín, điểm ★ là phương pháp chọn trước |
| `ket_qua_chinh.png` | 10, 12 | **kết quả chính K4**: 12 phương pháp, nhãn v4 và v5, TP sót và số đơn vị 0 sót |
| `an_toan_nguong_v5.png` | 13 | như trên, nhãn v5 (dự phòng) |
| `tong_quat_hoa.png` | phụ | hãng chưa thấy (Juniper, Huawei) |
| `ablation.png` | phụ | ablation 3 seed trên cách chia gốc |

Gợi ý một slide "quy trình": sơ đồ dev (4 cách chia) → luật chọn (commit trước) → tập giữ kín (3 cách chia, chạy một lần), kèm
ảnh chụp lịch sử commit K0 → K2 (ghi phương pháp) → K4 trên GitHub.

## 3. Năm câu hỏi phản biện khó nhất

**1. "Kết quả chính của em là âm. Vậy đề tài đóng góp gì?"**
Ba thứ đo được: (a) benchmark và bộ regex công khai, tái lập được bằng script; (b) phân tích lỗi dữ liệu chỉ ra đúng nhóm TP
ranh giới (12/12 TP sót trên tập giữ kín là file kiểm thử batfish); (c) bằng chứng rằng ở recall 100%, một con số trên một cách
chia có thể sai 20 điểm (DL hơn TF-IDF 21,9 điểm ở cách chia gốc, ngang nhau ở 3 cách chia khác), và một quy trình viết trước
để tránh điều đó. Kết quả âm được đo theo quy trình đăng ký trước có giá trị hơn kết quả dương chọn sau.

**2. "Sao không chọn HOẶC(DL_ens, TF-IDF)? Nó 0 sót và lọc 93,1% trên tập giữ kín."**
Vì luật chọn được viết và commit trước, và trên 4 tập dev phương pháp đó sót 2 TP (lề 0,1 sót 0). Chọn nó bây giờ là chọn sau
khi xem tập giữ kín, nên con số 93,1% không còn là ước lượng không thiên lệch. Báo cáo ghi nó như một quan sát cần kiểm chứng trên
tập giữ kín mới (chia7 trở đi).

**3. "Nhãn do quy tắc sinh ra, và em đã sửa quy tắc nhiều lần. Làm sao tin nhãn?"**
Mỗi lần sửa có lý do ghi lại và 20 mẫu xem bằng mắt (v4: 20/20, v5: 20/20 đúng định nghĩa). Nhãn v4 bị chỉnh sau khi xem test,
nên kết quả chính đo trên tập giữ kín chưa từng dùng, với nhãn v4 không sửa thêm; v5 viết trước khi chạy, chỉ dựa vào đường dẫn
nguồn. Hạn chế còn lại thật sự: chưa có nhãn người cho cấu hình thiết bị mạng; LLM zero-shot đồng thuận với nhãn quy tắc thấp
(κ = 0,156), và trong 20 ca bất đồng xem bằng mắt, LLM sai ở cả 10 ca nó gán LEAK cho FP.

**4. "Deep learning không hơn TF-IDF, vậy dùng DL làm gì?"**
Trên tập giữ kín, DL một seed 95,1% so với TF-IDF 94,5%, hiệu đổi dấu theo cách chia (−7,6; +10,8; −1,7 điểm). Nhưng trung bình
xác suất DL và TF-IDF ổn định nhất (98,0 ± 0,9%, sót khoảng 0,4% TP), và DL chỉ ra cửa sổ quyết định cho chuyên viên. Nếu buộc
phải chọn một phương pháp đơn lẻ cho recall 100%, TF-IDF đơn giản và ổn định hơn (cả trên hãng chưa thấy: Juniper 0 sót, 97,6%).

**5. "Benchmark tổng hợp thì kết quả có ý nghĩa gì cho DLP thật?"**
Con số giảm FP không chuyển sang vận hành thật được, và báo cáo nói rõ điều đó. Cái chuyển được là phương pháp: (a) regex một
mình không lọc được FP ở recall 100%; (b) ngưỡng recall 100% chọn trên val không đảm bảo 0 sót trên dữ liệu mới; (c) phải đánh
giá trên nhiều cách chia, có tập giữ kín tách theo thời gian, trước khi tin một con số. Tập giữ kín ở đây chỉ khác cách chia,
cùng bộ sinh, nên vẫn dễ hơn dữ liệu thật.
