# Hướng dẫn chạy từng bước (PowerShell, mỗi lệnh một dòng)

Dùng Python của Anaconda: `D:\anaconda\python.exe` (đã có torch 2.10 CPU, transformers 5.1, sklearn, pandas, pyarrow, safetensors).
Mọi lệnh chạy **từ thư mục `D:\nexus`**. Kiểm tra thư mục hiện tại trước khi chạy:

```powershell
Set-Location D:\nexus
Get-Location
```

## A. Dữ liệu công khai (đã chạy xong — chỉ cần chạy lại khi muốn dựng lại)

```powershell
D:\anaconda\python.exe -I -X utf8 scripts\tai_ve.py
D:\anaconda\python.exe -I -X utf8 code\build_aux.py --prowl 20000 --issue 20000
D:\anaconda\python.exe -I -X utf8 code\build_public_bench.py --n 12000 --pos 0.13 --out data\processed\pub
```

## B. Huấn luyện trên dữ liệu công khai (CPU, ettin-32m)

```powershell
D:\anaconda\python.exe -X utf8 code\train.py --train data\processed\aux_gd1\train.jsonl --val data\processed\aux_gd1\val.jsonl --out runs\stage1_aux --epochs 1 --bs 16 --accum 1 --k 1 --limit-val 2000 --max-steps 300
D:\anaconda\python.exe -X utf8 code\train.py --train data\processed\pub\train.jsonl --val data\processed\pub\val.jsonl --init runs\stage1_aux\best --out runs\stage2_pub --epochs 2 --bs 8 --accum 2 --eval-every 200
D:\anaconda\python.exe -X utf8 code\evaluate.py --ckpt runs\stage2_pub\best --train data\processed\pub\train.jsonl --val data\processed\pub\val.jsonl --test data\processed\pub\test.jsonl --out runs\stage2_pub\danh_gia
```

Đổi backbone (đa ngữ, có tiếng Việt — chậm hơn ~3–4 lần): thêm `--encoder models\mmBERT-small` vào lệnh giai đoạn 1.
Khởi tạo từ model đã biết phát hiện secret: `--encoder models\prowl-secret-encoder`.

## C. Dữ liệu cần tài khoản (bạn tự làm nếu muốn mở rộng)

- **SecretBench**: tạo tài khoản Google Cloud → BigQuery bảng `dev-range-332204.secretbench.secrets` (theo README của repo `setu1421/SecretBench`).
- **CredData**: `git clone https://github.com/Samsung/CredData` rồi trong thư mục đó chạy `python download_data.py` **hai lần** (tải file từ ~297 repo, vài GB, nhiều giờ).
- **GUIDE (Microsoft)**: đăng nhập Kaggle, tìm "Microsoft Security Incident Prediction".

## D. Huấn luyện backbone lớn trên GPU miễn phí (CHỈ dữ liệu công khai)

Kaggle Notebook / Google Colab (GPU T4): tải thư mục `code\` + `data\processed\aux_gd1` + `data\processed\pub` lên, chạy giai đoạn 1–2 với `--encoder jhu-clsp/mmBERT-base` hoặc `cisco-ai/SecureBERT2.0-base`, rồi tải `runs\stage2_pub\best` về máy.

## E. Thí nghiệm cho bài báo (ablation — mỗi dòng một cấu hình)

```powershell
D:\anaconda\python.exe -X utf8 code\train.py --train data\processed\pub\train.jsonl --val data\processed\pub\val.jsonl --out runs\abl_no_rules --no-rules --epochs 2
D:\anaconda\python.exe -X utf8 code\train.py --train data\processed\pub\train.jsonl --val data\processed\pub\val.jsonl --out runs\abl_attn_only --pooling attn --epochs 2
D:\anaconda\python.exe -X utf8 code\train.py --train data\processed\pub\train.jsonl --val data\processed\pub\val.jsonl --out runs\abl_no_stage1 --epochs 2
D:\anaconda\python.exe -X utf8 code\train.py --train data\processed\pub\train.jsonl --val data\processed\pub\val.jsonl --out runs\abl_bce --gamma 0 --epochs 2
```
Sau mỗi lệnh chạy `evaluate.py` với `--ckpt runs\<tên>\best` để có bảng so sánh.
