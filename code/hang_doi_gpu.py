# -*- coding: utf-8 -*-
"""
Hàng đợi thí nghiệm chạy song song trên một GPU (H1–H11).

Mỗi việc là một file JSON trong thư mục hàng đợi:  {"ten": "...", "lenh": [[argv...], [argv...]]}
Các lệnh trong một việc chạy lần lượt; nhiều việc chạy song song (--so-luong). Có thể thêm file JSON mới
khi hàng đợi đang chạy. Việc đã có `runs/<ten>/danh_gia/ket_qua.json` thì bỏ qua (chạy lại an toàn).
Trạng thái: <ten>.json -> <ten>.dang_chay -> <ten>.xong / <ten>.loi. Log: runs/log_<ten>.txt (UTF-8).

  .venv\\Scripts\\python.exe -X utf8 code\\hang_doi_gpu.py --thu-muc runs\\h_logs\\hang_doi --so-luong 4
"""
import argparse
import json
import os
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KHOA = threading.Lock()


def lay_viec(td):
    with KHOA:
        if (td / "DUNG").exists():   # file DUNG: không nhận việc mới (việc đang chạy vẫn chạy hết)
            return None
        for f in sorted(td.glob("*.json")):
            dich = f.with_suffix(".dang_chay")
            try:
                f.rename(dich)
            except OSError:
                continue
            return dich
    return None


def chay(f):
    v = json.loads(f.read_text(encoding="utf-8"))
    ten = v["ten"]
    log = ROOT / "runs" / f"log_{ten}.txt"
    if (ROOT / "runs" / ten / "danh_gia" / "ket_qua.json").exists() and not v.get("luon_chay"):
        print(f"[{datetime.now():%m-%d %H:%M}] BO QUA {ten} (đã có ket_qua.json)", flush=True)
        f.rename(f.with_suffix(".xong"))
        return
    env = dict(os.environ, PYTHONIOENCODING="utf-8", USE_HUB_KERNELS="NO")
    print(f"[{datetime.now():%m-%d %H:%M}] BAT DAU {ten}", flush=True)
    t0 = time.time()
    rc = 0
    with open(log, "a", encoding="utf-8") as lf:
        lf.write(f"[{datetime.now().isoformat(timespec='seconds')}] START {ten}\n")
        for lenh in v["lenh"]:
            lf.write("$ " + " ".join(map(str, lenh)) + "\n")
            lf.flush()
            rc = subprocess.call([str(x) for x in lenh], cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT, env=env)
            if rc:
                break
        lf.write(f"[{datetime.now().isoformat(timespec='seconds')}] END {ten} rc={rc} ({(time.time() - t0) / 60:.1f} phút)\n")
    f.rename(f.with_suffix(".xong" if rc == 0 else ".loi"))
    print(f"[{datetime.now():%m-%d %H:%M}] {'XONG' if rc == 0 else 'LOI'} {ten} rc={rc} {(time.time() - t0) / 60:.1f} phút",
          flush=True)


def tho(td, cho):
    while True:
        f = lay_viec(td)
        if f is None:
            if not cho or (td / "DUNG").exists():
                return
            time.sleep(30)
            continue
        try:
            chay(f)
        except Exception as e:  # noqa: BLE001
            print(f"[!] {f.name}: {e}", flush=True)
            try:
                f.rename(f.with_suffix(".loi"))
            except OSError:
                pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thu-muc", required=True)
    ap.add_argument("--so-luong", type=int, default=4)
    ap.add_argument("--cho", action="store_true", help="không thoát khi hết việc; chờ việc mới (dừng bằng file DUNG)")
    a = ap.parse_args()
    td = Path(a.thu_muc)
    ts = [threading.Thread(target=tho, args=(td, a.cho), daemon=True) for _ in range(a.so_luong)]
    for t in ts:
        t.start()
        time.sleep(20)   # khởi động lệch nhau, tránh tranh tải model cùng lúc
    while any(t.is_alive() for t in ts):   # file DUNG: thợ rảnh thì thoát, việc đang chạy vẫn chạy hết
        time.sleep(10)
    print("HET_VIEC", flush=True)


if __name__ == "__main__":
    main()
