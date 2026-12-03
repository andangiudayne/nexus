# -*- coding: utf-8 -*-
"""
Tải "gói thiết yếu" (~1,8 GB) các dataset + model công khai cho đề tài NEXUS 2026 vào D:\\nexus.

Chạy:   D:\\anaconda\\python.exe -X utf8 D:\\nexus\\scripts\\tai_ve.py            (tải tất cả)
        D:\\anaconda\\python.exe -X utf8 D:\\nexus\\scripts\\tai_ve.py --chi datasets
        D:\\anaconda\\python.exe -X utf8 D:\\nexus\\scripts\\tai_ve.py --chi models
        D:\\anaconda\\python.exe -X utf8 D:\\nexus\\scripts\\tai_ve.py --ten prowl_secrets   (một mục)

Nguyên tắc an toàn:
- Mỗi nguồn tải vào MỘT thư mục riêng (data/raw/<ten> hoặc models/<ten>).
- KHÔNG tải file thực thi/pickle: bỏ *.py, *.bin, *.pt, *.pkl, *.h5, *.onnx (model chỉ lấy *.safetensors).
- Không chạy bất kỳ script nào trong dữ liệu tải về.
- Ghi manifest (nguồn, license, kích thước) vào data/MANIFEST_TAI_VE.json để trích dẫn.
"""
import argparse
import io
import json
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # D:\nexus
RAW = ROOT / "data" / "raw"
MODELS = ROOT / "models"
UA = {"User-Agent": "nexus-research-downloader"}
BO_QUA = ["*.py", "*.bin", "*.pt", "*.pkl", "*.pickle", "*.h5", "*.onnx", "*.ckpt", "*.gguf", "*.png", "*.jpg"]

# ---------------------------------------------------------------- danh mục
HF_DATASETS = [
    # ten,                       repo_id,                                          allow_patterns,                                 license
    ("prowl_secrets",            "Podric/prowl-secrets-corpus",                   ["*.parquet", "README.md"],                     "CC BY-NC 4.0"),
    ("netconfigqa21",            "hbnunlp/NetConfigQA2.1",                        None,                                           "CC BY-ND 4.0"),
    ("egemma_synthetic",         "nekomimi-llc/egemma-pii-secrets-synthetic",     ["*.jsonl", "*.json", "*.md", "*.csv"],          "CC0 1.0"),
    ("um_dlp_benchmark",         "alibustami/UM-DLP-Public-Benchmarking-Dataset", ["data/dataset.csv", "README.md", "dataset_info.json"], "CC BY 4.0"),
    ("synthetic_sensitive_code", "nisaefendioglu/synthetic-sensitive-data-in-source-code-n300", ["*.json", "*.csv", "*.md"], "MIT"),
    ("multivendor_cli",          "gesh75/multivendor-cli-commands",               None,                                           "MIT"),
    ("telecom_intent_config",    "nraptisss/telecom-intent-config-sft-10k",       ["data/*", "README.md"],                        "Apache-2.0"),
    ("claude_code_traces_mimo",  "choucsan/mimo-claude-code-traces-1k",           ["*.jsonl", "*.json", "*.md", "*.parquet"],      "MIT"),
    ("claude_code_traces_fable5","AlinCiocan/fable-5-claude-code-traces",         ["*.jsonl", "*.md"],                            "CC BY 4.0"),
]

# (B3) nguồn mở rộng, KHÔNG tải mặc định (lớn): chỉ tải khi chạy --chi mo_rong hoặc --ten <tên>
HF_DATASETS_MO_RONG = [
    # nebius/SWE-agent-trajectories: 80.036 trajectory (12 file parquet, ~1,1 GB); lấy 2 file đầu (~13 nghìn trajectory) là đủ làm "vỏ"
    ("swe_agent_trajectories",   "nebius/SWE-agent-trajectories",                 ["data/train-0000[01]-of-00012.parquet", "README.md"], "CC BY 4.0"),
]

# Ghi chú: ettin/mmBERT chỉ có pytorch_model.bin (pickle) ở nhánh main -> lấy bản .safetensors
# do bot chính thức SFconvertbot của Hugging Face chuyển đổi (PR mới nhất), tránh nạp pickle.
HF_REVISION = {"ettin-encoder-32m": "refs/pr/4", "mmBERT-small": "refs/pr/12",
               "mmBERT-base": "refs/pr/14", "ettin-encoder-150m": "refs/pr/4"}

HF_MODELS = [
    ("ettin-encoder-32m",        "jhu-clsp/ettin-encoder-32m",                    "MIT"),
    ("mmBERT-small",             "jhu-clsp/mmBERT-small",                         "MIT"),
    ("prowl-secret-encoder",     "Podric/prowl-secret-encoder",                   "CC BY-NC 4.0"),
    ("cbx-secrets-detector-32M", "CobuildX-AI/cbx-secrets-detector-32M",          "Apache-2.0"),
    ("credential-line-32m",      "zaindanaharper/credential-line-32m",            "MIT"),
    ("dlp-tier2-en-electra",     "querypieai/dlp-tier2-en-electra-auto-f2",       "Apache-2.0"),
    # backbone lớn hơn (RQ4) — ~2,4 GB, chậm hơn nhiều trên CPU, hợp với GPU
    ("ettin-encoder-150m",       "jhu-clsp/ettin-encoder-150m",                   "MIT"),
    ("mmBERT-base",              "jhu-clsp/mmBERT-base",                          "MIT"),
    ("SecureBERT2.0-base",       "cisco-ai/SecureBERT2.0-base",                   "Apache-2.0"),
]
MODEL_FILES = ["*.safetensors", "*.json", "*.txt", "*.model", "README.md", "tokenizer*", "*.md"]

GITHUB_ZIPS = [
    # ten,             url zip,                                                                       license
    ("netconan",        "https://codeload.github.com/intentionet/netconan/zip/refs/heads/master",   "Apache-2.0"),
    ("netpilot_labs",   "https://codeload.github.com/netpilot-labs/network-labs/zip/refs/heads/main", "BSD-3-Clause"),
]

# (B2) cấu hình thiết bị đa hãng từ test fixture / lab công khai — CHỈ giải nén file cấu hình (không lấy *.py)
GITHUB_ZIPS_CFG = [
    # ten,                    url zip,                                                                           license,        mẫu đường dẫn giữ lại
    ("cfg_netutils",          "https://codeload.github.com/networktocode/netutils/zip/refs/heads/develop",     "Apache-2.0",   ["*/tests/unit/mock/config/*.txt"]),
    ("cfg_hier_config",       "https://codeload.github.com/netdevops/hier_config/zip/refs/heads/master",       "MIT",          ["*/testdata/cases/*.conf"]),
    ("cfg_napalm",            "https://codeload.github.com/napalm-automation/napalm/zip/refs/heads/develop",   "Apache-2.0",   ["*/mocked_data/test_get_config*/*.txt"]),
    ("cfg_napalm_huawei_vrp", "https://codeload.github.com/napalm-automation-community/napalm-huawei-vrp/zip/refs/heads/master", "Apache-2.0", ["*/mocked_data/test_get_config*/*config*.txt"]),
    ("cfg_ensp_lab",          "https://codeload.github.com/dashen491/ensp-lab/zip/refs/heads/master",          "MIT",          ["*.cfg"]),
    ("cfg_containerlab",      "https://codeload.github.com/srl-labs/containerlab/zip/refs/heads/main",         "BSD-3-Clause", ["*/lab-examples/*.cfg", "*/lab-examples/*.conf", "*/lab-examples/*.partial", "*/lab-examples/*.txt"]),
]

ZENODO = [
    ("zenodo_issue_reports_54k", "17430335", "CC BY 4.0"),   # Secret Leak Detection in Software Issue Reports (54.148 mẫu)
    ("zenodo_esem2025_secretbench_llm", "15273217", "CC BY 4.0"),  # code fine-tune LLM trên SecretBench
]


# ---------------------------------------------------------------- tiện ích
def get(url, timeout=600):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()


def size_of(p: Path):
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def tai_hf(repo_id, dest, allow, kind, revision=None):
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=repo_id, repo_type=kind, local_dir=str(dest), revision=revision,
                      allow_patterns=allow, ignore_patterns=BO_QUA, max_workers=4)
    if kind == "model" and not list(Path(dest).glob("*.safetensors")):
        raise RuntimeError("không có file .safetensors (repo chỉ có pickle?) — xem HF_REVISION")


def tai_zip(url, dest, chi_lay=None):
    """Giải nén zip GitHub vào dest. chi_lay: danh sách mẫu fnmatch; có thì chỉ giữ file khớp mẫu (cùng LICENSE*)."""
    from fnmatch import fnmatch
    data = get(url)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for m in z.infolist():
            name = m.filename
            # chống path traversal
            if name.startswith("/") or ".." in Path(name).parts:
                continue
            if chi_lay is not None and not m.is_dir():
                la_license = len(Path(name).parts) == 2 and Path(name).name.upper().startswith(("LICENSE", "LICENCE", "COPYING"))
                if not la_license and not any(fnmatch(name, p) for p in chi_lay):
                    continue
            if chi_lay is not None and m.is_dir():
                continue
            z.extract(m, dest)


def _la_cfg_batfish(p):
    return "/testconfigs/" in p or (p.startswith("networks/") and "/configs/" in p)


def tai_batfish_git(dest):
    """Dự phòng khi API GitHub hết lượt (60 lần/giờ khi không đăng nhập): sparse clone bằng git, chỉ lấy blob cần,
    rồi chép đúng các file cấu hình sang dest (không để thư mục .git lẫn vào dữ liệu)."""
    import os
    import shutil
    import stat
    import subprocess

    def xoa(p):   # file pack của .git là chỉ-đọc trên Windows -> bỏ cờ chỉ-đọc rồi xoá
        shutil.rmtree(p, onerror=lambda fn, path, _e: (os.chmod(path, stat.S_IWRITE), fn(path)))
    tmp = dest.parent / "_tam_batfish_git"
    if tmp.exists():
        xoa(tmp)
    run = lambda *c: subprocess.run(["git", *c], check=True, capture_output=True, text=True)  # noqa: E731
    run("clone", "--filter=blob:none", "--no-checkout", "--depth", "1", "https://github.com/batfish/batfish.git", str(tmp))
    run("-C", str(tmp), "sparse-checkout", "set", "--no-cone", "**/testconfigs/**", "/networks/**/configs/**")
    run("-C", str(tmp), "checkout")
    n = 0
    for f in tmp.rglob("*"):
        rel = f.relative_to(tmp).as_posix()
        if f.is_file() and not rel.startswith(".git/") and _la_cfg_batfish(rel):
            out = dest / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, out)
            n += 1
    xoa(tmp)
    log(f"   batfish (git): {n} file cấu hình")


def tai_batfish(dest):
    """Chỉ lấy các file cấu hình (testconfigs của parser + networks/*/configs), không clone cả repo 322 MB."""
    try:
        tree = json.loads(get("https://api.github.com/repos/batfish/batfish/git/trees/master?recursive=1"))
    except Exception as e:   # thường là HTTP 403 hết lượt API -> dùng git
        log(f"   batfish: API GitHub lỗi ({e}) -> chuyển sang git sparse clone")
        return tai_batfish_git(dest)
    paths = [t["path"] for t in tree["tree"] if t["type"] == "blob" and _la_cfg_batfish(t["path"])]
    log(f"   batfish: {len(paths)} file cấu hình")

    def one(p):
        out = dest / p
        if out.exists():
            return
        out.parent.mkdir(parents=True, exist_ok=True)
        for k in range(3):
            try:
                out.write_bytes(get("https://raw.githubusercontent.com/batfish/batfish/master/" + p, 120))
                return
            except Exception:
                time.sleep(2 * (k + 1))
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(one, paths))


def tai_zenodo(rec, dest):
    meta = json.loads(get(f"https://zenodo.org/api/records/{rec}"))
    for f in meta.get("files", []):
        out = dest / f["key"]
        if out.exists() and out.stat().st_size == f["size"]:
            continue
        out.write_bytes(get(f["links"]["self"], 3600))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chi", choices=["datasets", "models", "mo_rong"], default=None,
                    help="mo_rong = các nguồn mở rộng lớn (B3), không nằm trong lần tải mặc định")
    ap.add_argument("--ten", default=None, help="chỉ tải một mục theo tên")
    a = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    mf_path = ROOT / "data" / "MANIFEST_TAI_VE.json"
    manifest = json.loads(mf_path.read_text(encoding="utf-8")) if mf_path.exists() else {}

    jobs = []
    if a.chi in (None, "datasets"):
        for ten, rid, allow, lic in HF_DATASETS:
            jobs.append((ten, RAW / ten, f"https://huggingface.co/datasets/{rid}", lic,
                         lambda d, rid=rid, allow=allow: tai_hf(rid, d, allow, "dataset")))
        jobs.append(("batfish_configs", RAW / "batfish_configs", "https://github.com/batfish/batfish", "Apache-2.0",
                     tai_batfish))
        for ten, url, lic in GITHUB_ZIPS:
            jobs.append((ten, RAW / ten, url, lic, lambda d, url=url: tai_zip(url, d)))
        for ten, url, lic, mau in GITHUB_ZIPS_CFG:
            jobs.append((ten, RAW / ten, url, lic, lambda d, url=url, mau=mau: tai_zip(url, d, mau)))
        for ten, rec, lic in ZENODO:
            jobs.append((ten, RAW / ten, f"https://doi.org/10.5281/zenodo.{rec}", lic,
                         lambda d, rec=rec: tai_zenodo(rec, d)))
    if a.chi == "mo_rong" or a.ten:
        for ten, rid, allow, lic in HF_DATASETS_MO_RONG:
            jobs.append((ten, RAW / ten, f"https://huggingface.co/datasets/{rid}", lic,
                         lambda d, rid=rid, allow=allow: tai_hf(rid, d, allow, "dataset")))
    if a.chi in (None, "models"):
        for ten, rid, lic in HF_MODELS:
            jobs.append((ten, MODELS / ten, f"https://huggingface.co/{rid}", lic,
                         lambda d, rid=rid, ten=ten: tai_hf(rid, d, MODEL_FILES, "model", HF_REVISION.get(ten))))

    for ten, dest, src, lic, fn in jobs:
        if a.ten and a.ten != ten:
            continue
        dest.mkdir(parents=True, exist_ok=True)
        log(f"[*] {ten}  <-  {src}")
        t0 = time.time()
        try:
            fn(dest)
            sz = size_of(dest)
            manifest[ten] = {"nguon": src, "license": lic, "thu_muc": str(dest.relative_to(ROOT)),
                             "kich_thuoc_MB": round(sz / 1e6, 1), "tai_luc": time.strftime("%Y-%m-%d %H:%M"),
                             "trang_thai": "OK"}
            log(f"    OK  {sz/1e6:.1f} MB  ({time.time()-t0:.0f}s)")
        except Exception as e:
            manifest[ten] = {"nguon": src, "license": lic, "trang_thai": f"LỖI: {e}"}
            log(f"    LỖI {e}")
        mf_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    tong = sum(v.get("kich_thuoc_MB", 0) for v in manifest.values())
    log(f"Xong. Tổng {tong/1000:.2f} GB. Manifest: {mf_path}")


if __name__ == "__main__":
    sys.exit(main())
