# Hướng dẫn cho Claude Code khi làm việc trong repo này

Đề tài nghiên cứu sinh viên **NEXUS 2026**: phân loại cảnh báo DLP thật/giả (TP/FP) bằng model HybridMIL. Tài liệu chính: `TIEN_DO_VA_HUONG_PHAT_TRIEN.md` (dữ liệu, regex, kiến trúc, tiến độ, lộ trình). Hướng dẫn cài và chạy trên máy mới: `HUONG_DAN_MAY_MOI.md`. Người dùng nói tiếng Việt; trả lời bằng tiếng Việt.

> **Ưu tiên hiện tại (hạn nộp 17/12/2026):** `NUOC_RUT_17_12.md` (N1–N8) và `HOAN_THIEN_12_12.md` (H1–H12) đã xong. `CHOT_KET_QUA_13_12.md` (K0–K7, vòng 1) đã xong. Giờ làm theo [VONG2_11_12.md](VONG2_11_12.md) (V0–V7): vòng 2, kiểm chứng lý thuyết conformal về TP sót, luật chọn có mức sàn, đo trên tập giữ kín mới chia7–9.
>
> **Trên máy mới:** khi người dùng bảo "làm", hãy đọc và làm theo [VIEC_CHO_CLAUDE.md](VIEC_CHO_CLAUDE.md) từ phần 0 đến hết. File đó gồm cài môi trường, chạy mốc, mở rộng dữ liệu và hoàn thiện model.

## Quy tắc bắt buộc

1. **Chỉ dùng dữ liệu công khai.** Repo đang công khai. Chỉ dùng dataset công khai (Hugging Face, Kaggle, Zenodo, GitHub… có license cho phép) và luật `code/regex_cong_khai.txt`. Không commit, không ghi vào tài liệu hay báo cáo bất kỳ dữ liệu, bộ luật, tên tổ chức, đường dẫn hay số liệu nào không công khai. Trước mỗi lần push: chạy `git status`, xem lại diff, và tìm các từ khóa nhạy cảm bằng `git grep --cached`.
2. **Báo cáo trung thực.** Phần nào chưa chạy thử thì nói rõ là chưa chạy. Không bịa số liệu, không ước lượng như thể đã đo.
3. **Tiến độ chậm mà chắc.** Đề tài kéo dài khoảng 10 tuần; người dùng muốn mỗi tuần làm trọn một phần việc nhỏ, có kết quả đo được, rồi viết báo cáo tuần đúng với phần đó. Không gộp nhiều mục kế hoạch vào một lần trừ khi người dùng yêu cầu. Người dùng **đã yêu cầu** máy mới tự làm hết theo `VIEC_CHO_CLAUDE.md`, nên được làm liên tục nhiều mục, nhưng vẫn mỗi mục một commit riêng để chia báo cáo theo tuần. Sau mỗi phần việc, cập nhật mục 9–10 của `TIEN_DO_VA_HUONG_PHAT_TRIEN.md`.
4. **Báo cáo tuần** (form của trường, tiếng Việt, gồm 5 ô: Đã làm gì / Kết quả / Khó khăn / Kế hoạch tuần tới / Số giờ làm việc): người đọc là giảng viên, hạn nộp 23:59 Chủ nhật. Số liệu chỉ lấy từ dữ liệu công khai. Số giờ thì để người dùng tự điền hoặc ước theo việc thật đã làm; không thổi phồng.
5. **Giữ khả năng tái lập.** Thay đổi nào làm khác dữ liệu sinh ra thì thêm cờ tùy chọn (như `--nhan-v2`), không sửa hành vi mặc định. Mỗi thí nghiệm ghi vào một `runs/<tên>` riêng.
6. **An toàn khi tải dữ liệu.** Không nạp file pickle (`.bin`, `.pt` của người khác, `.pkl`). Model chỉ lấy `.safetensors`; nếu repo chỉ có `.bin`, tìm PR chuyển đổi của `SFconvertbot` (xem `HF_REVISION` trong `scripts/tai_ve.py`). Không chạy script nằm trong dữ liệu tải về. Kiểm tra license trước khi dùng; nguồn không rõ license thì hỏi người dùng.
7. **Sửa file hàng loạt bằng PowerShell rất dễ hỏng:** `@(@('a','b'))` bị làm phẳng thành từng ký tự, đã từng làm hỏng `evaluate.py`. Dùng công cụ Edit, hoặc Python. Sau khi sửa, so diff với bản trước rồi mới commit.
8. Thư mục dữ liệu không đặt tên `aux`, `con`, `nul`, `prn`, `com1`… vì đó là tên dành riêng của Windows.

## Việc tiếp theo trên máy mới (1 TB): mở rộng dữ liệu và hoàn thiện model

> **Trạng thái 03/12/2026:** đã làm A1, B1–B3, Phần 4, C1–C8 (mỗi mục một commit; kết quả ở mục 10.1 và bảng tổng hợp 10.3 của `TIEN_DO_VA_HUONG_PHAT_TRIEN.md`). Còn B4 (chờ người dùng đồng ý chạy script CredData hoặc có BigQuery), B5 (license chưa rõ), và câu hỏi về "nhãn v4" (mục 10.1, C5). Cấu hình tốt nhất hiện có: `--cua-so-v2` + `evaluate.py --ket-hop`.

Làm **theo thứ tự**, mỗi lần một mục. Mỗi mục có tiêu chí "xong" đo được. Trước khi tải nguồn mới phải xác nhận license; sau khi thêm, cập nhật bảng nguồn ở mục 2 của `TIEN_DO_VA_HUONG_PHAT_TRIEN.md`.

### A. Chạy nền (làm trước, theo `HUONG_DAN_MAY_MOI.md`)
- A1. `python chay_tat_ca.py --nhanh`, rồi `python chay_tat_ca.py --day-du --bo-qua-tai`. Chế độ `--day-du` **chưa từng chạy thử**; nếu lỗi thì sửa. **Xong khi** có `BANG_KET_QUA.md`, đã chép vào mục 10. Đây là mốc so sánh cho mọi cải tiến sau.

### B. Mở rộng dữ liệu
- B1. **Nội dung FP khó từ tài liệu thật:** `data/raw/telecom_intent_config` đã tải nhưng chưa dùng. Thêm thành một loại FP (cấu hình/ý định không chứa giá trị bí mật) trong `build_public_bench.py`, sau một cờ mới. **Xong khi** benchmark có loại FP mới và B2 (TF-IDF) không còn đạt PR-AUC ~1,0 dễ dàng.
- B2. **Thêm cấu hình Huawei/đa hãng thật:** tìm repo GitHub công khai chứa file cấu hình lab (Huawei VRP, Nokia, MikroTik…) có license cho phép; thêm vào `GITHUB_ZIPS` hoặc một hàm tải riêng, và vào `load_configs()`. **Xong khi** số file cấu hình có khớp luật tăng rõ và có thống kê theo hãng.
- B3. **"Vỏ" payload đa dạng và dài hơn:** `nebius/SWE-agent-trajectories` (CC BY 4.0, ~1,1 GB). Viết bộ chuyển về định dạng session trong `load_sessions()`; thêm tùy chọn ghép nhiều lượt để payload dài hàng trăm KB. **Xong khi** độ dài payload trung vị của benchmark tăng lên đáng kể.
- B4. **Giai đoạn 1 lớn hơn:** Samsung CredData (chạy script tải của họ trong một thư mục riêng, sau khi đọc script và được người dùng đồng ý); SecretBench chỉ làm được khi người dùng có tài khoản Google BigQuery. **Xong khi** `build_aux.py` có thêm nguồn và giai đoạn 1 được đo lại.
- B5. Chỉ cân nhắc `nlile/misc-merged-claude-code-traces-v1` khi đã xác minh được license.

### C. Hoàn thiện model (sau khi có mốc A1)
- C1. **DAPT:** chạy `code/dapt_mlm.py` trên văn bản công khai không nhãn (session, cấu hình, tài liệu lệnh), rồi huấn luyện lại giai đoạn 1–2 từ encoder đã DAPT. So sánh với mốc A1.
- C2. **So sánh backbone (RQ4):** `python chay_tat_ca.py --day-du --so-sanh-backbone --bo-qua-tai`; nên dùng GPU.
- C3. **Kết hợp DL với TF-IDF** (stacking hoặc lấy trung bình điểm), vì B2 rất mạnh trên benchmark: thêm vào `evaluate.py` thành một phương pháp so sánh mới.
- C4. **Hard-negative mining:** lấy các FP được chấm điểm cao nhất ở lần chạy trước, sinh thêm mẫu cùng dạng, huấn luyện lại.
- C5. **Kiểm tra nhãn (confident learning):** liệt kê các TP bị chấm điểm thấp và FP bị chấm điểm cao, xem bằng mắt, sửa quy tắc sinh nếu nhãn sai. Đây là bài học 3 ở mục 10.2 của tài liệu chính.
- C6. **Hiệu chỉnh xác suất** (temperature scaling) và kiểm tra độ ổn định ngưỡng bằng nhiều seed.
- C7. **Kiểm tra tổng quát hoá:** đo riêng trên hãng hoặc topology chưa thấy khi huấn luyện (ví dụ NetConfigQA LabD, hoặc giữ riêng một hãng).
- C8. Xuất ONNX và đo độ trễ mỗi incident trên CPU.

Với mỗi cải tiến: chạy cùng cấu hình với mốc, ghi bảng so sánh "trước/sau" vào mục 10, và **chỉ giữ thay đổi khi số TP sót vẫn bằng 0 và giảm FP tốt hơn mốc.**
