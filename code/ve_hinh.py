# -*- coding: utf-8 -*-
"""
(H6) Vẽ hình cho báo cáo và slide. CHỈ đọc kết quả đã có (runs/*/danh_gia/ket_qua.json), không chạy lại model.
Ghi PNG (dpi 150) vào docs/hinh/. Hình nào thiếu run thì bỏ qua và in cảnh báo.

  .venv\\Scripts\\python.exe -X utf8 code\\ve_hinh.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "hinh"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
MAU = {"B1": "#9e9e9e", "B2": "#e69f00", "DL": "#0072b2", "DL + TF-IDF": "#009e73", "LLM": "#cc79a7", "CredSweeper": "#d55e00"}
TEN_X = {"B1": "B1 vector luật", "B2": "B2 TF-IDF", "DL": "DL HybridMIL", "DL + TF-IDF": "DL + TF-IDF"}
TIEN_TO = {"B1": "B1 ", "B2": "B2 ", "DL": "DL ", "DL + TF-IDF": "C3 DL + B2: trung bình xác suất"}


def kq(run, pp):
    p = ROOT / "runs" / run / "danh_gia" / "ket_qua.json"
    if not p.exists():
        return None
    k = json.loads(p.read_text(encoding="utf-8"))
    r = [x for x in k["ket_qua"] if x["phuong_phap"].startswith(TIEN_TO[pp])]
    return r[0]["recall_val100"] if r else None


def du(runs):
    ok = all((ROOT / "runs" / r / "danh_gia" / "ket_qua.json").exists() for r in runs)
    if not ok:
        print("[!] thiếu run:", [r for r in runs if not (ROOT / "runs" / r / "danh_gia" / "ket_qua.json").exists()])
    return ok


def luu(fig, ten):
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / ten
    fig.savefig(f, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[i] {f} ({f.stat().st_size / 1024:.0f} KB)")


def cham_seed(ax, x, ys, mau):
    ax.scatter([x] * len(ys), ys, s=12, color="black", zorder=3, alpha=0.7)


def hinh_ket_qua_chinh():
    nhom = {"Nhãn v4": [f"n2_v4_cs2_s{s}" for s in (2026, 1, 2, 3, 4)],
            "Nhãn v2": ["c5_cua_so_v2", "c5_cua_so_v2_seed1", "c5_cua_so_v2_seed2", "n2_v2_cs2_s3", "n2_v2_cs2_s4"]}
    if not all(du(r) for r in nhom.values()):
        return
    # baseline một lần chạy (không phụ thuộc seed): B3 CredSweeper (H9), B4 LLM zero-shot (H10, chỉ nhãn v4)
    ngoai = {"Nhãn v4": {}, "Nhãn v2": {}}
    p9 = ROOT / "runs" / "h9_credsweeper" / "ket_qua.json"
    if p9.exists():
        k9 = json.loads(p9.read_text(encoding="utf-8"))
        for ten, b in (("Nhãn v4", "pub_v4_cs2_n12000"), ("Nhãn v2", "pub_v2_n12000_c5")):
            if b in k9:
                ngoai[ten]["CredSweeper"] = k9[b]["recall_val100"]
    p10 = ROOT / "runs" / "h10_llm" / "ket_qua.json"
    if p10.exists():
        ngoai["Nhãn v4"]["LLM"] = json.loads(p10.read_text(encoding="utf-8"))["recall_val100"]
    pps = ["B1", "B2", "DL", "DL + TF-IDF"]
    ten_x = {"B1": "B1\nvector luật", "B2": "B2\nTF-IDF", "CredSweeper": "B3\nCredSweeper", "LLM": "B4 LLM\nzero-shot",
             "DL": "DL\nHybridMIL", "DL + TF-IDF": "DL +\nTF-IDF"}
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 3.8), sharey=True, gridspec_kw={"width_ratios": [6, 5]})
    for ax, (ten, runs) in zip(axs, nhom.items()):
        cot = ["B1", "B2"] + list(ngoai[ten]) + ["DL", "DL + TF-IDF"]
        nhan_x = []
        for i, pp in enumerate(cot):
            if pp in ngoai[ten]:
                ys, sot = [ngoai[ten][pp]["giam_FP_%"]], [ngoai[ten][pp]["TP_sot"]]
            else:
                ys = [kq(r, pp)["giam_FP_%"] for r in runs]
                sot = [kq(r, pp)["TP_sot"] for r in runs]
            tb = sum(ys) / len(ys)
            dl = (sum((y - tb) ** 2 for y in ys) / (len(ys) - 1)) ** 0.5 if len(ys) > 1 else 0
            ax.bar(i, tb, yerr=dl if dl else None, color=MAU[pp], capsize=3, width=0.65)
            if len(ys) > 1:
                cham_seed(ax, i, ys, MAU[pp])
            ax.text(i, min(tb + dl + 2, 104), f"{tb:.1f}".replace(".", ","), ha="center", fontsize=8)
            nhan_x.append(f"{ten_x[pp]}\nsót {'/'.join(map(str, sot))}")
        ax.set_xticks(range(len(cot)), nhan_x, fontsize=7.5)
        ax.set_title(f"{ten} (test; DL: 5 seed)")
        ax.set_ylim(0, 108)
    axs[0].set_ylabel("Giảm FP trên test (%) ở recall 100%")
    fig.suptitle("Kết quả chính (N2, chia gốc): cột = trung bình ± ĐLC, chấm = từng seed, 'sót' = TP sót (từng seed); "
                 "B3 = CredSweeper, B4 = LLM zero-shot", fontsize=9, y=1.03)
    luu(fig, "ket_qua_chinh.png")


def hinh_ablation():
    cau_hinh = [("Chính thức", "n2_v4_cs2_s{}"), ("Bỏ vector luật", "n3_khong_luat_s{}"), ("Bỏ host", "n3_khong_host_s{}"),
                ("Chỉ attention", "n3_chi_attn_s{}"), ("BCE", "n3_bce_s{}"), ("Bỏ giai đoạn 1", "n3_khong_gd1_s{}")]
    runs = {t: [m.format(s) for s in (2026, 1, 2)] for t, m in cau_hinh}
    if not all(du(r) for r in runs.values()):
        return
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    for i, (t, rs) in enumerate(runs.items()):
        ys = [kq(r, "DL")["giam_FP_%"] for r in rs]
        sot = sum(kq(r, "DL")["TP_sot"] for r in rs)
        tb = sum(ys) / 3
        ax.bar(i, tb, color=MAU["DL"] if sot == 0 else "#7fa7c9", width=0.65)
        cham_seed(ax, i, ys, MAU["DL"])
        ax.text(i, 91.2, f"sót {sot}", ha="center", fontsize=8, color="white" if sot == 0 else "black")
        ax.text(i, max(ys) + 0.3, f"{tb:.1f}".replace(".", ","), ha="center", fontsize=8)
    ax.set_xticks(range(len(runs)), list(runs), fontsize=8)
    ax.set_ylim(90, 100.5)
    ax.set_ylabel("DL: giảm FP trên test (%)")
    ax.set_title("Ablation (N3), nhãn v4, 3 seed (2026/1/2): 'sót' = tổng TP sót trên 3 seed", fontsize=9)
    luu(fig, "ablation.png")


def hinh_cua_so_v2():
    cu = ["gd2_ettin-encoder-32m_v2_n12000", "c6_seed1", "c6_seed2"]
    moi = ["c5_cua_so_v2", "c5_cua_so_v2_seed1", "c5_cua_so_v2_seed2"]
    if not (du(cu) and du(moi)):
        return
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    for ax, pp in zip(axs, ["DL", "DL + TF-IDF"]):
        for j, (ten, rs) in enumerate([("Cửa sổ cũ", cu), ("Cửa sổ v2", moi)]):
            vals = []
            for r in rs:
                m = kq(r, pp)
                if m is None and pp == "DL + TF-IDF":   # A1 (seed 2026) chưa có --ket-hop: lấy bản đánh giá lại C3
                    p = ROOT / "runs" / r / "danh_gia_c3" / "ket_qua.json"
                    if p.exists():
                        k = json.loads(p.read_text(encoding="utf-8"))
                        m = [x for x in k["ket_qua"] if x["phuong_phap"].startswith(TIEN_TO[pp])][0]["recall_val100"]
                vals.append(m)
            if any(v is None for v in vals):
                continue
            ys = [v["giam_FP_%"] for v in vals]
            sot = "/".join(str(v["TP_sot"]) for v in vals)
            ax.bar(j, sum(ys) / 3, color=MAU[pp], alpha=0.5 if j == 0 else 1.0, width=0.6)
            cham_seed(ax, j, ys, MAU[pp])
            ax.text(j, 3, f"TP sót\n{sot}", ha="center", fontsize=8)
        ax.set_xticks([0, 1], ["Cửa sổ cũ", "Cửa sổ v2"])
        ax.set_title(pp)
        ax.set_ylim(0, 105)
    axs[0].set_ylabel("Giảm FP trên test nhãn v2 (%)")
    fig.suptitle("Trước/sau sửa cách cắt cửa sổ (C5), test nhãn v2, 3 seed (2026/1/2)", fontsize=9, y=1.03)
    luu(fig, "cua_so_v2.png")


def hinh_tong_quat_hoa():
    nhom = [("Juniper", [f"n5_v4_c7_s{s}" for s in (2026, 1, 2)] + [f"h3_juniper_v4_s{s}" for s in (3, 4)]),
            ("Huawei", [f"h3_huawei_v4_s{s}" for s in (2026, 1, 2)])]
    nhom = [(t, [r for r in rs if (ROOT / "runs" / r / "danh_gia" / "ket_qua.json").exists()]) for t, rs in nhom]
    nhom = [(t, rs) for t, rs in nhom if rs]
    if not nhom:
        print("[!] chưa có run tổng quát hoá")
        return
    pps = ["DL", "B2", "DL + TF-IDF"]
    fig, axs = plt.subplots(1, len(nhom), figsize=(4.2 * len(nhom), 3.3), sharey=True, squeeze=False)
    for ax, (t, rs) in zip(axs[0], nhom):
        for i, pp in enumerate(pps):
            ys = [kq(r, pp)["giam_FP_%"] for r in rs]
            sot = "/".join(str(kq(r, pp)["TP_sot"]) for r in rs)
            ax.bar(i, sum(ys) / len(ys), color=MAU[pp], width=0.6)
            cham_seed(ax, i, ys, MAU[pp])
            ax.text(i, 2, f"sót\n{sot}", ha="center", fontsize=6.5, color="white")
        ax.set_xticks(range(3), ["DL", "TF-IDF", "DL +\nTF-IDF"])
        ax.set_title(f"Hãng chưa thấy: {t} ({len(rs)} seed)")
        ax.set_ylim(0, 105)
    axs[0][0].set_ylabel("Giảm FP trên test (%), nhãn v4")
    fig.suptitle("Tổng quát hoá sang hãng chưa thấy khi huấn luyện (N5, H3): chấm = từng seed; 'sót' = TP sót (mọi hãng)",
                 fontsize=9, y=1.04)
    luu(fig, "tong_quat_hoa.png")


def hinh_chia_lai():
    p = ROOT / "runs" / "h1_bang" / "bang.json"
    if not p.exists():
        print("[!] chưa có runs/h1_bang/bang.json")
        return
    js = json.loads(p.read_text(encoding="utf-8"))
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.4), sharey=True)
    pps = [("B2 TF-IDF", "B2"), ("DL HybridMIL", "DL"), ("DL + TF-IDF", "DL + TF-IDF")]
    for ax, nh in zip(axs, ("v4", "v2")):
        chia = [c for c in ("cũ (N2)", "chia1", "chia2", "chia3") if c in js[nh]]
        w = 0.26
        for j, (khoa, mau) in enumerate(pps):
            for i, c in enumerate(chia):
                d = js[nh][c].get(khoa)
                if not d:
                    continue
                ys = d["giam_FP"]
                x = i + (j - 1) * w
                ten_cot = {"B2": "TF-IDF (B2)"}.get(mau, mau)
                ax.bar(x, sum(ys) / len(ys), width=w, color=MAU[mau], label=ten_cot if i == 0 else None)
                ax.scatter([x] * len(ys), ys, s=8, color="black", zorder=3, alpha=0.7)
                ax.text(x, 3, "sót " + "/".join(map(str, d["sot"])), ha="center", va="bottom", rotation=90, fontsize=6.5,
                        color="white" if not sum(d["sot"]) else "#ffe08a", fontweight="bold" if sum(d["sot"]) else None)
        ax.set_xticks(range(len(chia)), [c.replace("chia", "chia ") for c in chia])
        ax.set_title(f"Nhãn {nh}: 3 seed mỗi cách chia")
        ax.set_ylim(0, 105)
    axs[0].set_ylabel("Giảm FP trên test (%) ở recall 100%")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7.5, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06), frameon=False)
    fig.suptitle("Kiểm tra trên cách chia dữ liệu mới (H1): chấm = từng seed; chữ trong cột = TP sót theo seed 2026/1/2",
                 fontsize=9)
    luu(fig, "chia_lai.png")


def hinh_kien_truc():
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.set_xlim(0, 101)
    ax.set_ylim(0, 52)
    ax.axis("off")

    def hop(x, y, w, h, chu, mau="#e8f1fa", vien="#0072b2"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0", fc=mau, ec=vien, lw=1))
        ax.text(x + w / 2, y + h / 2, chu, ha="center", va="center", fontsize=7.5)

    def mui(x1, y1, x2, y2, dau=True):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>" if dau else "-", mutation_scale=10, lw=1,
                                     color="#444", shrinkA=0, shrinkB=0))

    hop(1, 20, 14, 10, "Payload\n(request gửi\nra ngoài)", "#f5f5f5", "#666")
    hop(20, 40, 20, 8, "25 luật regex công khai\n→ vector luật", "#fff4e0", "#e69f00")
    hop(20, 19, 20, 12, "Giải escape, cắt ≤ 8 cửa sổ\n±256 ký tự quanh\nchuỗi khớp (cửa sổ v2)")
    hop(20, 3, 20, 8, "Host đích, kênh gửi", "#f5f5f5", "#666")
    hop(45, 19, 19, 12, "Transformer encoder\n(ettin-encoder-32m)\n+ embedding luật\ncủa từng cửa sổ")
    hop(68, 20, 15, 10, "MIL:\ngated attention\n⊕ max-pool")
    hop(68, 33, 15, 7, "Điểm từng cửa sổ\n(giải thích được)", "#e9f7ef", "#009e73")
    hop(87, 20, 13, 10, "Nối + MLP\n→ P(TP)\ncủa incident", "#e9f7ef", "#009e73")
    mui(15, 25, 20, 25)
    mui(8, 30, 8, 44, False); mui(8, 44, 20, 44)
    mui(8, 20, 8, 7, False); mui(8, 7, 20, 7)
    mui(40, 25, 45, 25)
    mui(64, 25, 68, 25)
    mui(75.5, 30, 75.5, 33)
    mui(83, 25, 87, 25)
    mui(40, 44, 93.5, 44, False); mui(93.5, 44, 93.5, 30)
    mui(40, 7, 93.5, 7, False); mui(93.5, 7, 93.5, 20)
    ax.text(66, 45, "MLP(vector luật)", fontsize=7, color="#a06b00")
    ax.text(66, 8, "embedding host", fontsize=7, color="#555")
    ax.text(50, 0.2, "Ngưỡng: mức cao nhất vẫn giữ 100% TP trên val; incident dưới ngưỡng được tự đóng (chế độ shadow).",
            ha="center", fontsize=7.5, style="italic")
    ax.set_title("Kiến trúc HybridMIL", fontsize=10)
    luu(fig, "kien_truc.png")


if __name__ == "__main__":
    for h in (hinh_ket_qua_chinh, hinh_ablation, hinh_cua_so_v2, hinh_tong_quat_hoa, hinh_chia_lai, hinh_kien_truc):
        try:
            h()
        except Exception as e:  # noqa: BLE001
            print(f"[!] {h.__name__}: {e}")
