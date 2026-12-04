"""(N1) So sánh hai benchmark dựng từ CÙNG incident nhưng khác quy tắc nhãn (vd. nhãn v2 và nhãn v4, cùng --cua-so-v2).

Kiểm tra id, payload, vector luật và cửa sổ có giống hệt không; đếm số nhãn đổi theo split; nếu benchmark B có
v4_doi_nhan.jsonl thì thống kê theo lý do/nguồn và (tuỳ chọn) lấy ngẫu nhiên N mẫu bị đổi để xem bằng mắt.

    python -X utf8 code\\so_sanh_nhan.py --a data\\processed\\pub_v2_n12000_c5 --b data\\processed\\pub_v4_cs2_n12000 \\
        --out runs\\n1_nhan_v4 --mau 20
"""
import argparse, json, random
from collections import Counter
from pathlib import Path


def doc(p):
    return {r["id"]: r for r in (json.loads(l) for l in open(p, encoding="utf-8"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="benchmark gốc (vd. nhãn v2)")
    ap.add_argument("--b", required=True, help="benchmark nhãn mới (vd. nhãn v4)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mau", type=int, default=20, help="số mẫu bị đổi nhãn lấy ra để xem bằng mắt")
    ap.add_argument("--seed", type=int, default=17)
    a = ap.parse_args()
    A, B, out = Path(a.a), Path(a.b), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    tong = {}
    for sp in ("train", "val", "test"):
        x, y = doc(A / f"{sp}.jsonl"), doc(B / f"{sp}.jsonl")
        if x.keys() != y.keys():
            raise SystemExit(f"[!] {sp}: tập id khác nhau, hai benchmark không cùng incident")
        khac = sum(x[i]["text"] != y[i]["text"] or x[i]["windows"] != y[i]["windows"] or x[i]["rules"] != y[i]["rules"]
                   for i in x)
        c = Counter(f"{x[i]['label']}->{y[i]['label']}" for i in x)
        tong[sp] = {"n": len(x), "incident_khac_noi_dung": khac, "TP_a": sum(r["label"] for r in x.values()),
                    "TP_b": sum(r["label"] for r in y.values()), "doi_nhan": dict(sorted(c.items()))}
    kq = {"a": str(A), "b": str(B), "theo_split": tong}

    f_doi = B / "v4_doi_nhan.jsonl"
    if f_doi.exists():
        doi = [json.loads(l) for l in open(f_doi, encoding="utf-8")]
        kq["so_tp_doi_nhan"] = len(doi)
        kq["theo_ly_do"] = dict(Counter(d["ly_do"] for d in doi))
        kq["theo_nguon"] = dict(Counter(d["kind"] for d in doi))
        mau = random.Random(a.seed).sample(doi, min(a.mau, len(doi)))
        kq["mau_xem_bang_mat"] = [d["id"] for d in mau]
        with open(out / "mau_xem_bang_mat.txt", "w", encoding="utf-8") as f:
            for i, d in enumerate(mau, 1):
                f.write(f"\n{'#' * 90}\n[{i}] {d['split']} {d['id']} {d['kind']} ly_do={d['ly_do']}\n")
                f.write((d.get("doan_cfg") or "")[:3500] + "\n")
    (out / "so_sanh_nhan.json").write_text(json.dumps(kq, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(kq, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
