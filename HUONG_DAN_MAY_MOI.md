# Hướng dẫn chạy trên máy mới (từ máy trắng, làm theo thứ tự)

Làm lần lượt từ bước 1 đến bước 8. Mỗi bước có lệnh cần gõ và **cách kiểm tra đã đúng chưa**. Bước sau chỉ làm khi bước trước đã đúng.

Mọi lệnh gõ trong **PowerShell** (bấm Start, gõ `PowerShell`, Enter).

---

## Bước 1. Cài Git và Python (một lần)

1. **Git:** tải ở https://git-scm.com/download/win, cài với tùy chọn mặc định.
2. **Python 3.12:** tải ở https://www.python.org/downloads/ (chọn bản 3.12.x). Ở màn hình đầu tiên của bộ cài, **tích ô "Add python.exe to PATH"**, rồi bấm *Install Now*.
3. **Đóng PowerShell, mở lại**, rồi kiểm tra:

```powershell
git --version
python --version
```

✅ Đúng khi thấy `git version 2.x` và `Python 3.12.x`. Nếu báo không tìm thấy lệnh, chạy lại bộ cài Python và nhớ tích "Add to PATH".

## Bước 2. Lấy code về ổ đĩa lớn

Chọn ổ còn nhiều chỗ trống (ví dụ `D:`). Cần ít nhất **15 GB** cho dữ liệu, model và kết quả.

```powershell
cd D:\
git clone https://github.com/andangiudayne/nexus.git
cd D:\nexus
```

✅ Đúng khi `dir` thấy các file `chay_tat_ca.py`, `requirements.txt`, `README.md` và thư mục `code`.

Repo đang để **Private** thì Git sẽ bật cửa sổ đăng nhập GitHub; đăng nhập bằng tài khoản có quyền vào repo.

## Bước 3. Tạo môi trường Python riêng (khuyên dùng)

Môi trường riêng giúp thư viện của đề tài không lẫn với thứ khác trên máy.

```powershell
cd D:\nexus
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

✅ Đúng khi đầu dòng lệnh có chữ `(.venv)`.

- Nếu báo lỗi *"running scripts is disabled"*: chạy `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, gõ `Y`, rồi chạy lại dòng `Activate.ps1`.
- **Mỗi lần mở PowerShell mới** để làm tiếp, phải chạy lại hai dòng `cd D:\nexus` và `.\.venv\Scripts\Activate.ps1`.

## Bước 4. Cài thư viện

**Máy không có card NVIDIA** (chỉ CPU):

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

**Máy có card NVIDIA** (nhanh hơn nhiều): cài driver NVIDIA mới nhất trước. Sau đó vào https://pytorch.org/get-started/locally/, chọn *Stable → Windows → Pip → Python → CUDA (bản cao nhất)*, rồi chép đúng lệnh trang đó đưa ra. Lệnh sẽ có dạng:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu1xx
pip install -r requirements.txt
```

Kiểm tra:

```powershell
python -c "import torch, transformers; print('torch', torch.__version__, '| GPU:', torch.cuda.is_available())"
```

✅ Đúng khi in ra phiên bản torch. Với máy có card NVIDIA, phải thấy `GPU: True`; nếu ra `False`, kiểm tra lại driver. Code **tự dùng GPU** khi có, không cần sửa gì.

## Bước 5. Chạy thử nhanh (bắt buộc, để kiểm tra máy)

```powershell
python chay_tat_ca.py --nhanh
```

Lệnh này sẽ:
1. **Tải dữ liệu và model công khai, khoảng 4,3 GB.** Đây là bước lâu nhất, tùy tốc độ mạng. Dòng cảnh báo `unauthenticated requests to the HF Hub` là bình thường, bỏ qua.
2. Dựng dữ liệu giai đoạn 1 và benchmark nhỏ (600 incident).
3. Huấn luyện mỗi giai đoạn 20 bước, rồi đánh giá.

✅ Đúng khi cuối cùng in ra bảng có 4 dòng: B0, B1, B2, DL HybridMIL. Số liệu ở chế độ này **không dùng để báo cáo**, chỉ chứng minh máy chạy được.

- **Bị ngắt hoặc lỗi mạng:** chạy lại **đúng lệnh đó**; phần đã tải và các bước đã xong sẽ tự bỏ qua.
- **Báo `Chưa tải được: <tên>`:** chạy `python -I -X utf8 scripts\tai_ve.py --ten <tên>` để tải riêng nguồn đó, rồi chạy lại lệnh `--nhanh`.

## Bước 6. Chạy đầy đủ

```powershell
python chay_tat_ca.py --day-du --bo-qua-tai
```

(`--bo-qua-tai` vì bước 5 đã tải xong.)

Chế độ đầy đủ làm những việc sau:
- Dựng dữ liệu giai đoạn 1 với toàn bộ Issue Reports và 150.000 mẫu Prowl.
- Dựng benchmark **12.000 incident** bằng bộ regex công khai, nhãn v2.
- Huấn luyện giai đoạn 1 với 2.000 bước, giai đoạn 2 với 3 epoch (backbone ettin-encoder-32m).
- Đánh giá với 3 baseline.

**Thời gian:** máy gốc (CPU 18 luồng) mất khoảng 0,85 giây/bước ở giai đoạn 1 và 1,6–1,9 giây/bước ở giai đoạn 2. Ước tính tổng **khoảng 1,5–2 giờ trên CPU**; có GPU thì nhanh hơn nhiều. Trong lúc chạy, nên đóng trình duyệt và ứng dụng nặng cho đủ RAM.

✅ Đúng khi in ra bảng kết quả và có file `runs\gd2_ettin-encoder-32m_v2_n12000\danh_gia\BANG_KET_QUA.md`.

Chế độ này đã chạy thành công trên máy mới ngày 03/12/2026 (GPU RTX 5060 Ti, 23,5 phút sau khi tải xong). Nếu lỗi giữa chừng, chụp lại dòng báo lỗi (dòng bắt đầu bằng `[!]` hoặc `Traceback`) để sửa. Sửa xong chạy lại đúng lệnh cũ, các bước đã xong sẽ tự bỏ qua.

## Bước 7 (tùy chọn). So sánh 5 backbone, phục vụ RQ4

```powershell
python chay_tat_ca.py --day-du --so-sanh-backbone --bo-qua-tai
```

Lệnh này lặp lại giai đoạn 1, giai đoạn 2 và đánh giá cho từng backbone: ettin-encoder-32m (đã chạy ở bước 6 nên tự bỏ qua), mmBERT-small, ettin-encoder-150m, SecureBERT 2.0 và mmBERT-base. Backbone lớn chậm hơn ettin-32m vài lần đến cả chục lần, nên **trên CPU có thể mất cả ngày**; nên chạy khi có GPU, hoặc để máy chạy qua đêm. Mỗi backbone có thư mục `runs\gd2_<tên>_v2_n12000\` riêng, nên dừng giữa chừng rồi chạy lại cũng không mất phần đã xong.

## Bước 8. Đọc và lưu kết quả

| Cần xem | Ở đâu |
|---|---|
| Bảng so sánh với baseline | `runs\gd2_<backbone>_v2_n12000\danh_gia\BANG_KET_QUA.md` |
| Chi tiết, danh sách TP bị sót | `runs\gd2_<backbone>_v2_n12000\danh_gia\ket_qua.json` |
| Diễn biến huấn luyện | `runs\gd2_<backbone>_v2_n12000\log.jsonl` |
| Thống kê benchmark | `data\processed\pub_v2_n12000\stats.json` |
| Vài incident mẫu để đọc bằng mắt | `data\processed\pub_v2_n12000\examples\` |

Cách đọc bảng kết quả: xem mục 10 của [TIEN_DO_VA_HUONG_PHAT_TRIEN.md](TIEN_DO_VA_HUONG_PHAT_TRIEN.md). Cột quan trọng nhất là **TP sót** (phải bằng 0) và **Giảm FP (%)**.

**Sau khi có kết quả:**
1. Chép bảng `BANG_KET_QUA.md` vào mục 10 của file hướng dẫn chính, ghi rõ ngày chạy và chế độ (`--day-du`, backbone).
2. Commit và đẩy lên **chỉ phần tài liệu**: `git add TIEN_DO_VA_HUONG_PHAT_TRIEN.md`, rồi `git commit -m "Kết quả ..."`, rồi `git push`. **Không** dùng `git add -A` khi chưa xem `git status`. Thư mục `data/`, `models/`, `runs/` đã bị chặn sẵn, nhưng vẫn nên kiểm tra.
3. Dùng số liệu này cho báo cáo tuần. Đây là số đo trên dữ liệu công khai, nên được phép đưa vào báo cáo.

---

## Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| `python` không nhận | Cài lại Python và tích "Add python.exe to PATH" (bước 1), mở lại PowerShell |
| Không có `(.venv)` ở đầu dòng | Chạy lại `cd D:\nexus` và `.\.venv\Scripts\Activate.ps1` |
| `[!] Thiếu thư viện` | Kích hoạt `.venv` rồi làm lại bước 4 |
| Tải lỗi, mạng chập chờn | Chạy lại đúng lệnh cũ; phần đã tải được giữ lại |
| Máy đơ, tràn RAM khi huấn luyện | Đóng trình duyệt và ứng dụng khác rồi chạy lại. Nếu vẫn tràn, chạy bản gọn `python chay_tat_ca.py --bo-qua-tai` (benchmark 3.000 incident) |
| Muốn làm lại một bước từ đầu | Xoá thư mục đầu ra của bước đó trong `data\processed\` hoặc `runs\`, rồi chạy lại lệnh |
| `GPU: False` dù máy có card NVIDIA | Cài driver NVIDIA mới nhất; gỡ torch (`pip uninstall torch`), rồi cài lại bằng lệnh CUDA lấy từ pytorch.org ở bước 4 |

## Làm tiếp với Claude Code trên máy mới

Mở Claude Code trong thư mục `D:\nexus`. Claude sẽ tự đọc `CLAUDE.md`, trong đó có quy tắc của đề tài và danh sách việc mở rộng dữ liệu (mục B) và hoàn thiện model (mục C). Chỉ cần nói: *"làm tiếp mục A1"*, rồi *"làm tiếp mục B1"*…

## Những thứ KHÔNG mang sang máy mới

- **Không cần chép gì từ máy cũ.** Mọi thứ được tải lại từ nguồn gốc và dựng lại bằng script.
