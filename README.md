# NEXUS 2026: Phân loại cảnh báo DLP thật/giả bằng deep learning

Đề tài: *Toward an Operations Support System for Data Loss Prevention: Automated Incident Collection and True/False-Positive Classification.*

Model **HybridMIL** (Transformer encoder + Multiple-Instance Learning + nhánh vector luật) chấm điểm các incident mà hệ thống DLP dựa trên regex sinh ra. Mục tiêu là giảm báo động giả mà **không bỏ sót TP nào**. Model chạy được trên CPU.

**Đọc trước:** [TIEN_DO_VA_HUONG_PHAT_TRIEN.md](TIEN_DO_VA_HUONG_PHAT_TRIEN.md). File này mô tả đầy đủ: dữ liệu lấy từ đâu và bao nhiêu, benchmark mô phỏng bài toán ra sao, cách dựng bộ regex công khai, dữ liệu có đủ rộng không, cách chạy từng bước, tiến độ và hướng phát triển.

> **Máy mới:** clone repo, mở Claude Code trong thư mục repo và nói *"đọc VIEC_CHO_CLAUDE.md rồi làm"*; Claude sẽ tự cài, tải dữ liệu, chạy và hoàn thiện model. Muốn tự làm tay thì theo [HUONG_DAN_MAY_MOI.md](HUONG_DAN_MAY_MOI.md).

## Clone về máy mới và chạy (một lệnh)

```powershell
git clone https://github.com/andangiudayne/nexus.git
cd nexus
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python chay_tat_ca.py --nhanh     # chạy thử ~5 phút (sau khi tải xong) để kiểm tra máy
python chay_tat_ca.py --day-du    # đầy đủ: tải ~4,3 GB, dùng hết dữ liệu có nhãn, benchmark 12.000 incident
python chay_tat_ca.py             # hoặc bản chuẩn gọn hơn: benchmark 3.000 incident
```

`chay_tat_ca.py` tự tải dữ liệu và model công khai, dựng dữ liệu, huấn luyện 2 giai đoạn, đánh giá, rồi in bảng kết quả. Nếu bị ngắt giữa chừng, chạy lại đúng lệnh cũ: các bước đã xong sẽ tự bỏ qua. Tham số khác: `--so-sanh-backbone` (so 5 backbone), `--encoder`, `--n`, `--epochs`, `--nhan v1`, `--bo-qua-tai`. Chi tiết ở mục 8.0 của file hướng dẫn.

### Hoặc chạy từng bước

```powershell

# 1. Tải dataset + model công khai (~1,9 GB)
python -I -X utf8 scripts\tai_ve.py
# 2. Dựng dữ liệu (dùng bộ regex công khai code\regex_cong_khai.txt)
python -I -X utf8 code\build_aux.py --prowl 20000 --issue 20000
python -I -X utf8 code\build_public_bench.py --n 3000 --nhan-v2 --out data\processed\pub
# 3. Huấn luyện + đánh giá
python -X utf8 code\train.py --train data\processed\aux_gd1\train.jsonl --val data\processed\aux_gd1\val.jsonl --out runs\stage1_aux --epochs 1 --bs 16 --accum 1 --k 1 --limit-val 2000 --max-steps 300
python -X utf8 code\train.py --train data\processed\pub\train.jsonl --val data\processed\pub\val.jsonl --init runs\stage1_aux\best --out runs\stage2_pub --epochs 2 --bs 8 --accum 2 --eval-every 200
python -X utf8 code\evaluate.py --ckpt runs\stage2_pub\best --train data\processed\pub\train.jsonl --val data\processed\pub\val.jsonl --test data\processed\pub\test.jsonl --out runs\stage2_pub\danh_gia
```

Lệnh chi tiết hơn (ablation, GPU, dữ liệu cần tài khoản) có trong [docs/04_HUONG_DAN_CHAY.md](docs/04_HUONG_DAN_CHAY.md).

## Không có trong repo

| Thứ | Lý do | Cách có lại |
|---|---|---|
| `data/`, `models/`, `runs/` | Lớn (khoảng 2 GB) và một số dataset không được phân phối lại | `scripts/tai_ve.py` và các script dựng dữ liệu |

Trước mỗi lần push, chạy `git status` để chắc chắn không có file nhạy cảm nào được thêm vào.

## License dữ liệu cần lưu ý

Prowl là **CC BY-NC** (chỉ phi thương mại); NetConfigQA2.1 là **CC BY-ND** (không phân phối bản đã sửa). Vì vậy repo chỉ phát hành *script dựng* benchmark, không phát hành dữ liệu đã dựng.
