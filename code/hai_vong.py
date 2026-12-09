# -*- coding: utf-8 -*-
"""
(V5) Tổng hợp hai vòng: gộp 6 tập giữ kín (chia4–6 của vòng 1, chia7–9 của vòng 2) CHỈ để mô tả đường biên giữa an toàn
(tổng TP sót) và giảm FP của 12 phương pháp; không dùng để chọn lại phương pháp.

Đầu vào: ket_qua.json của `ket_hop_nang_cao.py tinh` trên 6 tập (runs/v5_gop_<nhãn>), vòng 1 (runs/k4_bang_<nhãn>) và
vòng 2 (runs/v4_bang_<nhãn>). Ra: bảng markdown và hình docs/hinh/hai_vong.png (hai panel: nhãn v4, nhãn v5).

  .venv\\Scripts\\python.exe -X utf8 code\\hai_vong.py --out runs\\v5_hai_vong --hinh docs\\hinh\\hai_vong.png
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ket_hop_nang_cao import MOT_SEED, THU_TU   # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CHON = {"v4": {"vòng 1": "DL_ens@le0.1", "vòng 2": "DL_ens+TFIDF"},
        "v5": {"vòng 1": "DL_ens@le0.1", "vòng 2": "DL_ens@le0.5"}}


def doc(p):
    return json.loads((ROOT / "runs" / p / "ket_qua.json").read_text(encoding="utf-8"))


def bien_pareto(diem):
    """Các điểm không bị trội: (giảm FP cao hơn hoặc bằng VÀ sót ít hơn hoặc bằng, ít nhất một chặt)."""
    out = []
    for p, (x, y) in diem.items():
        if not any((x2 >= x and y2 <= y) and (x2 > x or y2 < y) for q, (x2, y2) in diem.items() if q != p):
            out.append(p)
    return sorted(out, key=lambda p: diem[p][0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--hinh", default=None)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    L = ["# V5: tổng hợp hai vòng trên 6 tập giữ kín (chia4–9), chỉ để mô tả", "",
         "S = tổng TP sót (DL, DL+TFIDF: TB 3 seed mỗi tập); F = giảm FP TB qua tập; F_min = nhỏ nhất qua tập. "
         "Đường biên = các phương pháp không bị phương pháp nào khác trội (vừa sót ít hơn hoặc bằng vừa giảm FP cao hơn hoặc bằng)."]
    kq = {}
    for nhan in ("v4", "v5"):
        g, r1, r2 = doc(f"v5_gop_{nhan}"), doc(f"k4_bang_{nhan}"), doc(f"v4_bang_{nhan}")
        tens = list(g["bang"])
        # làm tròn để tránh sai số dấu phẩy động (vd. 4,67 + 3,33 của TB seed) khi so trội
        diem = {p: (round(g["tong"][p]["giam_FP_TB"], 2), round(g["tong"][p]["tong_TP_sot"], 2)) for p in THU_TU}
        bien = bien_pareto(diem)
        fmin = {p: min(g["bang"][t]["pp"][p]["giam_FP_TB"] for t in tens) for p in THU_TU}
        L += ["", f"## Nhãn {nhan} ({', '.join(tens)}; {sum(g['bang'][t]['so_TP'] for t in tens)} TP / "
                  f"{sum(g['bang'][t]['so_FP'] for t in tens)} FP test)", "",
              "| # | Phương pháp | vòng 1 (chia4–6): S / F | vòng 2 (chia7–9): S / F | **6 tập: S / F / F_min** | số đơn vị 0 sót | trên đường biên |",
              "|---|---|---|---|---|---|---|"]
        for i, p in enumerate(THU_TU, 1):
            t1, t2, tg = r1["tong"][p], r2["tong"][p], g["tong"][p]
            dau = [k for k, v in CHON[nhan].items() if v == p]
            nm = f"**{p}** (chọn {', '.join(dau)})" if dau else p
            L.append(f"| {i} | {nm} | {t1['tong_TP_sot']:.2f} / {t1['giam_FP_TB']:.1f} | {t2['tong_TP_sot']:.2f} / {t2['giam_FP_TB']:.1f} | "
                     f"**{tg['tong_TP_sot']:.2f} / {tg['giam_FP_TB']:.1f} / {fmin[p]:.1f}** | {tg['so_don_vi_0_sot']}/{tg['so_don_vi']} | "
                     f"{'có' if p in bien else ''} |")
        kq[nhan] = {"diem": diem, "bien": bien, "F_min": fmin,
                    "vong1": {p: (r1["tong"][p]["giam_FP_TB"], r1["tong"][p]["tong_TP_sot"]) for p in THU_TU},
                    "vong2": {p: (r2["tong"][p]["giam_FP_TB"], r2["tong"][p]["tong_TP_sot"]) for p in THU_TU}}
        L += ["", "Đường biên (theo giảm FP tăng dần): " + " → ".join(f"{p} ({diem[p][1]:.2f} sót, {diem[p][0]:.1f}%)" for p in bien) + "."]
    (out / "ket_qua.json").write_text(json.dumps(kq, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "BANG.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    if a.hinh:
        ve(kq, a.hinh)


def ve(kq, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)
    for ax, nhan in zip(axs, ("v4", "v5")):
        d = kq[nhan]
        for i, p in enumerate(THU_TU, 1):
            c = "#7f7f7f" if p == "TFIDF" else ("#d62728" if p.startswith("HOAC") else ("#1f77b4" if p in MOT_SEED else "#2ca02c"))
            x, y = d["diem"][p]
            ax.scatter(x, y, c=c, s=55, zorder=3)
            lech = {"DL+TFIDF": (-6, -14), "DL_ens": (-22, 4)}.get(p)
            if lech is None:
                lech = (5, -11) if p.startswith("HOAC") else ((-20, 4) if p in MOT_SEED else (5, 4))
            ax.annotate(f"#{i}", (x, y), textcoords="offset points", xytext=lech, fontsize=8)
        b = d["bien"]
        ax.plot([d["diem"][p][0] for p in b], [d["diem"][p][1] for p in b], "k:", lw=1, zorder=2, label="đường biên (6 tập)")
        for vong, p in CHON[nhan].items():
            x, y = d["diem"][p]
            ax.scatter(x, y, s=260, facecolors="none", edgecolors="k" if vong == "vòng 2" else "#ff7f0e", linewidths=1.6,
                       marker="o" if vong == "vòng 2" else "s", zorder=4, label=f"chọn ở {vong}: {p}")
        ax.set_xlabel("Giảm FP trung bình trên 6 tập giữ kín (%)")
        ax.set_ylabel("Tổng TP sót trên 6 tập giữ kín\n(DL, DL+TFIDF: TB 3 seed)")
        ax.set_title(f"Nhãn {nhan}: 12 phương pháp trên 6 tập giữ kín chia4–9 (chỉ mô tả)", fontsize=9)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="upper left")
    chu = "   ".join(f"#{i} {p}" for i, p in enumerate(THU_TU, 1))
    fig.text(0.5, 0.01, chu, ha="center", fontsize=6.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    print(f"[i] hình: {path}")


if __name__ == "__main__":
    main()
