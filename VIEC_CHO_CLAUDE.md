# Việc cho Claude Code trên máy mới (tự làm từ đầu đến cuối)

File này dành cho **Claude Code** chạy trong thư mục repo trên máy mới (ổ 1 TB). Người dùng chỉ cần mở Claude Code ở thư mục repo và nói: *"đọc VIEC_CHO_CLAUDE.md rồi làm"*. Claude tự làm lần lượt các phần dưới đây, không cần hỏi lại, **trừ** các trường hợp ghi rõ "HỎI NGƯỜI DÙNG".

Trả lời người dùng bằng tiếng Việt. Đọc `CLAUDE.md` (quy tắc bắt buộc) và `TIEN_DO_VA_HUONG_PHAT_TRIEN.md` (bối cảnh đề tài) trước khi bắt đầu.

---

## Quy tắc khi tự làm

1. **Chỉ dùng dữ liệu công khai:** Hugging Face, Kaggle, Zenodo, GitHub… có license cho phép. Nguồn nào không rõ license thì bỏ qua và ghi vào danh sách "cần hỏi" ở cuối báo cáo.
2. **Không bao giờ commit** `data/`, `models/`, `runs/`, file model hay dữ liệu. Trước mỗi lần push: chạy `git status`, xem `git diff --cached --stat`, và chỉ `git add` đúng file code/tài liệu đã sửa.
3. **An toàn khi tải:** không nạp pickle (`.bin`, `.pkl`, `.pt` của người khác); model chỉ lấy `.safetensors`. Không chạy script nằm trong dữ liệu tải về.
4. **Giữ khả năng tái lập:** thay đổi nào làm khác dữ liệu sinh ra hoặc cách huấn luyện thì thêm **cờ tùy chọn mới**, không đổi hành vi mặc định. Mỗi thí nghiệm ghi vào một `runs/<tên>` riêng.
5. **Báo cáo trung thực:** chỉ ghi số đã đo thật. Bước nào lỗi hoặc bỏ qua thì ghi rõ.
6. **Mỗi mục là một commit riêng**, message bắt đầu bằng mã mục (ví dụ `B1: thêm FP từ telecom_intent_config`), rồi `git push`. Nhờ vậy người dùng tách được việc theo tuần để viết báo cáo.
7. Sửa file bằng công cụ Edit hoặc Python, **không** dùng PowerShell để thay chuỗi hàng loạt (xem `CLAUDE.md`, quy tắc 7).
8. Lệnh chạy lâu (hơn 10 phút): chạy nền và theo dõi log, không ngồi chờ.
9. Một lỗi đã thử sửa 3 lần không được: ghi lại lỗi, bỏ qua mục đó, làm mục tiếp theo, và báo ở cuối.

---

## Phần 0. Kiểm tra và cài môi trường

```powershell
git --version
python --version          # cần 3.10–3.12
nvidia-smi                # có GPU NVIDIA không
Get-PSDrive -PSProvider FileSystem   # ổ chứa repo còn trống > 50 GB
```

- Thiếu Python: `winget install -e --id Python.Python.3.12`, rồi mở lại terminal.
- Tạo môi trường và cài thư viện:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
# Không có GPU:
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
# Có GPU: tra lệnh CUDA mới nhất ở https://pytorch.org/get-started/locally/ (dạng --index-url https://download.pytorch.org/whl/cu12x)
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Từ đây trở đi, mọi lệnh `python` đều dùng `.\.venv\Scripts\python.exe`.

**Xong khi:** torch import được; nếu máy có GPU thì `cuda.is_available()` là `True`.

## Phần 1. Chạy thử nhanh

```powershell
.\.venv\Scripts\python.exe chay_tat_ca.py --nhanh
```

Lệnh này tải khoảng 4,3 GB (dữ liệu và model công khai), rồi chạy pipeline thu nhỏ. Lần sửa code gần nhất **mới chỉ kiểm tra cú pháp, chưa chạy thử**, nên có thể lỗi. Lỗi thì sửa, commit `Sửa lỗi chạy thử: ...`, rồi chạy lại.

**Xong khi:** in ra bảng 4 dòng B0/B1/B2/DL.

## Phần 2. Mốc so sánh (mục A1 trong CLAUDE.md)

```powershell
.\.venv\Scripts\python.exe chay_tat_ca.py --day-du --bo-qua-tai
```

Chế độ này **chưa từng chạy**; lỗi thì sửa. Khi xong:
- Chép `runs\gd2_ettin-encoder-32m_v2_n12000\danh_gia\BANG_KET_QUA.md` vào mục 10.1 của `TIEN_DO_VA_HUONG_PHAT_TRIEN.md`, ghi ngày, chế độ, CPU hay GPU, và thời gian chạy.
- Thêm dòng vào mục 9 (nhật ký), commit `A1: kết quả mốc --day-du`, push.

**Đây là mốc cho mọi so sánh sau.** Mỗi cải tiến phải chạy cùng cấu hình (benchmark `pub_v2_n12000`, cùng seed).

## Phần 3. Mở rộng dữ liệu (mục B1 → B5 trong CLAUDE.md)

Làm đúng thứ tự B1, B2, B3, B4, B5. Với mỗi mục:
1. Kiểm tra license nguồn (đọc trang dataset hoặc file LICENSE). Không rõ thì bỏ qua.
2. Thêm nguồn vào `scripts/tai_ve.py` (tải vào `data/raw/<tên>`, ghi MANIFEST), rồi tải.
3. Thêm cách dùng vào `build_public_bench.py` hoặc `build_aux.py` **sau một cờ mới**.
4. Dựng benchmark mới vào thư mục riêng (ví dụ `data\processed\pub_v2_n12000_b1`), in thống kê.
5. Huấn luyện và đánh giá giống mốc, ghi bảng "trước/sau" vào mục 10.
6. Cập nhật bảng nguồn ở mục 2 của `TIEN_DO_VA_HUONG_PHAT_TRIEN.md`, commit, push.

Ghi chú riêng:
- **B4, Samsung CredData:** phải chạy `download_data.py` của họ. **HỎI NGƯỜI DÙNG** trước khi chạy script này. SecretBench cần BigQuery, nên bỏ qua nếu người dùng chưa có tài khoản.
- **B5:** chỉ dùng khi license đã rõ ràng.
- Có thể tìm thêm nguồn trên **Kaggle** (cần `kaggle.json` của người dùng; chưa có thì **HỎI NGƯỜI DÙNG**) hoặc Hugging Face: dữ liệu secret/credential có nhãn, file cấu hình mạng, log/session của trợ lý AI.

## Phần 4. Dùng nhiều dữ liệu hơn (máy có dung lượng lớn)

Hiện `--day-du` chỉ lấy 150.000/503.027 mẫu Prowl, và giai đoạn 1 chỉ chạy 2.000 bước (khoảng 32 nghìn mẫu được nhìn thấy). Sau khi xong phần 3:
1. Thêm vào `chay_tat_ca.py` các cờ **tùy chọn** `--prowl`, `--issue`, `--buoc-gd1`, mặc định giữ nguyên như hiện tại.
2. Chạy bản lớn, ví dụ `--prowl 503027 --buoc-gd1 20000 --n 30000`. Trên CPU bản này rất lâu: chạy nền qua đêm, hoặc chỉ chạy khi có GPU.
3. So với mốc, ghi vào mục 10.

## Phần 5. Hoàn thiện model (mục C1 → C8 trong CLAUDE.md)

Làm đúng thứ tự C1 → C8, mỗi mục một commit. **Chỉ giữ thay đổi khi số TP sót vẫn bằng 0 và mức giảm FP tốt hơn mốc**; không thì ghi lại kết quả, revert phần code, và để lại cờ tắt.
- C2 (so sánh 5 backbone) rất lâu trên CPU, nên chạy nền.
- C8 (ONNX): ghi độ trễ trung bình và p95 mỗi incident trên CPU.

## Phần 6. Báo cáo cho người dùng

Sau mỗi phần, báo ngắn gọn: đã làm gì, số đo (trước/sau), lỗi gặp phải, việc tiếp theo. Cuối cùng, tổng hợp:
- Bảng tất cả thí nghiệm với các cột: tên, cấu hình, PR-AUC, TP sót, giảm FP, giữ hay bỏ.
- Danh sách mục "cần hỏi" (license chưa rõ, cần tài khoản, cần đồng ý chạy script).
- Gợi ý chia các mục đã xong theo tuần để viết báo cáo tuần (mẫu báo cáo ở `CLAUDE.md`, quy tắc 4).
