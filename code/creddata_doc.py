# -*- coding: utf-8 -*-
"""
(H11) Đọc Samsung CredData (nhãn người, Apache-2.0) thành từng dòng có nhãn, không cần checkout ra đĩa.

Vì sao không dùng thẳng download_data.py của CredData: trên Windows, `git checkout` của script gốc hỏng ở các repo có
tên file chứa ký tự không hợp lệ (`<`, `>`) hoặc đường dẫn > 260 ký tự, và khi thử lại thì `rmtree` lỗi theo. Phần tải
(`git fetch --depth 1 <commit>` các repo công khai trong snapshot.json) vẫn dùng đúng cách của script gốc. Script này:
  1. với repo chưa có commit trong tmp/<repo_id>: git init + fetch đúng commit (không checkout);
  2. liệt kê file bằng `git ls-tree`, tính FileID = sha256(đường dẫn)[:8] như download_data.py, khớp với meta/*.csv;
  3. đọc nội dung bằng `git cat-file` (không ghi file mã nguồn ra đĩa, không chạy gì trong repo);
  4. lấy dòng có nhãn (T/F; bỏ X) kèm 2 dòng ngữ cảnh mỗi bên; làm mờ giá trị [ValueStart, ValueEnd) bằng ký tự ngẫu
     nhiên cùng loại (chữ hoa/thường/số giữ nguyên loại), áp dụng cho CẢ T và F để không lộ nhãn qua cách làm mờ.
Ghi data/raw/creddata/creddata_dong.jsonl (không commit).

  .venv\\Scripts\\python.exe -I -X utf8 code\\creddata_doc.py --goc data\\raw\\creddata
"""
import argparse
import csv
import hashlib
import json
import os
import random
import string
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ENV = dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="core.longpaths",
           GIT_CONFIG_VALUE_0="true")


def git(args, cwd, **kw):
    return subprocess.run(["git", *args], cwd=cwd, env=ENV, capture_output=True, **kw)


def co_commit(d, sha):
    return d.exists() and git(["cat-file", "-e", f"{sha}^{{commit}}"], d).returncode == 0


def tai(goc, repo_id, url):
    d = goc / "tmp" / repo_id
    sha = repo_id[:40]
    if co_commit(d, sha):
        return repo_id, "co_san"
    d.mkdir(parents=True, exist_ok=True)
    if not (d / ".git").exists():
        git(["init", "-q"], d)
        git(["remote", "add", "origin", url], d)
    r = git(["fetch", "-q", "--depth", "1", "origin", sha], d)
    return repo_id, "tai_moi" if co_commit(d, sha) else f"loi: {r.stderr.decode('utf-8', 'replace')[:200]}"


def lam_mo(s, rng):
    out = []
    for ch in s:
        if ch in string.ascii_lowercase:
            out.append(rng.choice(string.ascii_lowercase))
        elif ch in string.ascii_uppercase:
            out.append(rng.choice(string.ascii_uppercase))
        elif ch in string.digits:
            out.append(rng.choice(string.digits))
        else:
            out.append(ch)
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--goc", required=True, help="thư mục clone Samsung/CredData")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--ngu-canh", type=int, default=2, help="số dòng ngữ cảnh mỗi bên")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    goc = Path(a.goc).resolve()
    snap = json.loads((goc / "snapshot.json").read_text(encoding="utf-8"))
    with ThreadPoolExecutor(a.jobs) as ex:
        tt = list(ex.map(lambda kv: tai(goc, *kv), snap.items()))
    loi = [x for x in tt if x[1].startswith("loi")]
    print(f"[i] repo: {len(tt)}; có sẵn {sum(x[1] == 'co_san' for x in tt)}, tải mới {sum(x[1] == 'tai_moi' for x in tt)}, lỗi {len(loi)}")
    for x in loi[:10]:
        print("   ", x)

    import binascii
    rng = random.Random(a.seed)
    thong_ke = {"T": 0, "F": 0, "X_bo": 0, "khong_thay_file": 0, "repo_loi": len(loi), "repo_dung": 0}
    out = open(goc / "creddata_dong.jsonl", "w", encoding="utf-8")
    repo_loi = {x[0] for x in loi}
    for repo_id in snap:
        if repo_id in repo_loi:
            continue
        new_id = f"{binascii.crc32(binascii.unhexlify(repo_id)):08x}"
        mp = goc / "meta" / f"{new_id}.csv"
        if not mp.exists():
            continue
        with open(mp, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue
        thong_ke["repo_dung"] += 1
        d = goc / "tmp" / repo_id
        ls = git(["ls-tree", "-r", "-z", "--name-only", repo_id[:40]], d).stdout.decode("utf-8", "replace").split("\0")
        theo_id = {}
        for p in ls:
            if not p or "/.git/" in p or p.endswith(".xml"):
                continue
            theo_id.setdefault(hashlib.sha256(p.encode()).hexdigest()[:8], []).append(p)
        cache = {}
        for r in rows:
            if r["GroundTruth"] not in ("T", "F"):
                thong_ke["X_bo"] += 1
                continue
            ext = os.path.splitext(r["FilePath"])[1].lower()
            cands = [p for p in theo_id.get(r["FileID"], []) if os.path.splitext(p)[1].lower() == ext]
            if not cands:
                thong_ke["khong_thay_file"] += 1
                continue
            p = cands[0]
            if p not in cache:
                b = git(["cat-file", "-p", f"{repo_id[:40]}:{p}"], d).stdout
                cache[p] = b.decode("utf-8", "replace").splitlines()
            lines = cache[p]
            ls_, le = int(r["LineStart"]), int(r["LineEnd"])
            if not (1 <= ls_ <= len(lines)):
                thong_ke["khong_thay_file"] += 1
                continue
            le = min(max(le, ls_), len(lines), ls_ + 20)
            dong = lines[ls_ - 1:le]
            vs = int(r["ValueStart"]) if r["ValueStart"] not in ("", None) else -1
            ve = int(r["ValueEnd"]) if r["ValueEnd"] not in ("", None) else -1
            vi_tri = None
            if vs >= 0 and ls_ == le:
                ve = ve if ve > vs else len(dong[0])
                dong[0] = dong[0][:vs] + lam_mo(dong[0][vs:ve], rng) + dong[0][ve:]
                if ve <= 1000:
                    vi_tri = (vs, ve)
            elif vs >= 0:
                dong = [lam_mo(x, rng) for x in dong]   # giá trị nhiều dòng (khoá PEM...): làm mờ toàn bộ
            truoc = [x[:300] for x in lines[max(0, ls_ - 1 - a.ngu_canh):ls_ - 1]]
            sau = lines[le:le + a.ngu_canh]
            text = "\n".join(truoc + [x[:1000] for x in dong] + [x[:300] for x in sau])
            if vi_tri:   # vị trí giá trị trong text (để build_aux quyết định có đánh dấu ⟦ ⟧ hay không)
                goc_dong = sum(len(x) + 1 for x in truoc)
                vi_tri = [goc_dong + vi_tri[0], goc_dong + vi_tri[1]]
            thong_ke[r["GroundTruth"]] += 1
            out.write(json.dumps({"repo": new_id, "file": r["FileID"], "ext": ext, "dong": ls_, "nhan": int(r["GroundTruth"] == "T"),
                                  "loai": r["Category"], "vi_tri": vi_tri, "text": text}, ensure_ascii=False) + "\n")
    out.close()
    (goc / "creddata_thong_ke.json").write_text(json.dumps(thong_ke, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(thong_ke, ensure_ascii=False))


if __name__ == "__main__":
    main()
