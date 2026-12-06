# Môi trường chạy thí nghiệm (H12)

Mọi số trong `BAO_CAO_CUOI_KY.md` và mục 10 của `TIEN_DO_VA_HUONG_PHAT_TRIEN.md` từ A1 (03/12/2026) trở đi được đo trên máy dưới đây. Ghi lại ngày 06/12/2026 bằng lệnh `python -c "import torch, transformers; ..."` trong `.venv`.

## Phần cứng

| Thành phần | Giá trị |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti, 16 GB (driver 591.74, chế độ WDDM) |
| CPU | Intel Xeon E5-2686 v4 @ 2,30 GHz (18 nhân / 36 luồng) |
| RAM | 128 GB |
| Hệ điều hành | Windows 10 Pro for Workstations 10.0.19045 |

## Phần mềm (`.venv`)

| Gói | Phiên bản |
|---|---|
| Python | 3.11.9 |
| torch | 2.14.1+cu130 (CUDA 13.0) |
| transformers | 5.25.1 |
| tokenizers | 0.23.3 |
| safetensors | 0.8.0 |
| huggingface_hub | 2.5.0 |
| scikit-learn | 1.9.1 |
| numpy | 2.4.6 |
| pandas | 3.1.2 |
| onnxruntime | 1.32.0 (C8, H4: đo độ trễ CPU) |
| credsweeper | 1.20.0 (H9, cài `--no-deps`, không có `twofish`) |
| bitsandbytes / accelerate | 0.50.2 / 1.16.0 (H10: nạp LLM 4-bit) |

Biến môi trường: `USE_HUB_KERNELS=NO` (đặt sẵn trong `code/model.py`; tắt việc transformers tự tải "hub kernel" từ mạng, xem mục 9 ngày 03/12).

## Ghi chú về thời gian chạy

- Thời gian huấn luyện ghi trong báo cáo đo khi GPU chạy song song 2–4 thí nghiệm, nên chỉ để tham khảo. Một run giai đoạn 2 (ettin-encoder-32m, 3 epoch) mất khoảng 12–15 phút khi chạy cùng 3 việc khác ở tuần 4, và 22–44 phút khi chạy cùng 1–3 việc khác ở tuần 5 (GPU gần đầy bộ nhớ). mmBERT-base (H5): hai run chạy cùng lúc làm tràn bộ nhớ GPU và gần như đứng yên, nên phải chạy lần lượt; một run chạy một mình mất khoảng 43 phút (1,37 giây/bước) cả huấn luyện lẫn đánh giá.
- Độ trễ CPU (C8, H4) đo bằng `code/xuat_onnx.py --threads 4` khi GPU đang chạy các thí nghiệm khác.
- Kết quả có thể lệch nhẹ giữa các máy do phép toán GPU không tất định; mỗi bảng chính dùng 3–5 seed vì lý do này.
