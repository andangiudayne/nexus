# -*- coding: utf-8 -*-
"""
(H10) Baseline B4: LLM mã nguồn mở chạy cục bộ, zero-shot (Qwen2.5-7B-Instruct, Apache-2.0).

- Model nạp từ thư mục chỉ có .safetensors (không nạp pickle). Mặc định lượng tử hoá 4-bit NF4 (bitsandbytes) vì GPU
  16 GB đang chạy song song các thí nghiệm khác; tính toán bf16.
- Đầu vào giống HybridMIL: các cửa sổ (≤ 8, ±256 ký tự quanh chuỗi khớp luật, chuỗi khớp đánh dấu ⟦ ⟧) + kênh gửi +
  host đích + tên luật khớp. Prompt tiếng Anh, zero-shot, yêu cầu trả lời một từ LEAK hoặc BENIGN.
- Điểm = P(LEAK) = softmax trên logit của token đầu tiên của " LEAK" và " BENIGN" ở vị trí sinh đầu tiên. Nhờ vậy chọn
  được ngưỡng recall 100% trên val như các phương pháp khác.
- Đo: PR-AUC, TP sót và giảm FP (ngưỡng recall 100% / 99% trên val), thời gian mỗi incident trên GPU.
- RQ2 (một phần): Cohen's κ giữa nhãn LLM (ngưỡng 0,5) và nhãn QUY TẮC v4 trên test; ghi 20 ca bất đồng (ngẫu nhiên,
  seed cố định) ra file để xem bằng mắt.

  .venv\\Scripts\\python.exe -X utf8 code\\baseline_llm.py --bench data\\processed\\pub_v4_cs2_n12000 --model models\\Qwen2.5-7B-Instruct --out runs\\h10_llm
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

# Không cho transformers tự tải và chạy "hub kernel" (mã tải từ Hugging Face) khi nạp model; giống code/model.py.
os.environ["USE_HUB_KERNELS"] = "NO"
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as M   # noqa: E402

SYSTEM = ("You are a security analyst reviewing alerts from a Data Loss Prevention (DLP) system. "
          "The DLP system uses regular expressions for network-device configuration and credential formats, "
          "so it raises many false alarms.")

HUONG_DAN = """An outgoing request was flagged by the DLP system. Below are the text windows around each regex match (the matched string is marked with ⟦ ⟧), plus the destination of the request.

Decide whether this request actually LEAKS sensitive data from a real infrastructure, or is BENIGN.

LEAK means the content contains real sensitive data, for example:
- a real network device configuration with real secrets (password hashes, SNMP communities, pre-shared keys, TACACS/RADIUS keys);
- a long real device configuration with real internal identifiers (private IP addresses, real hostnames or neighbors), even without secrets;
- an inventory of devices with internal IP addresses and credentials.

BENIGN means there is no real sensitive data, for example:
- documentation or tutorials with example commands and placeholder values (<password>, COMMUNITY, xxx, example values);
- templates (Jinja/Ansible variables), source code containing regexes or parsers, unit-test fixtures with sample values;
- SQL seed data or sample data, web noise, short configuration snippets without secrets or real identifiers.

Channel: {kenh}
Destination host: {host}
Matched rules: {luat}

{cua_so}

Answer with exactly one word: LEAK or BENIGN."""


def doc(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def prompt_cua(r, k=8):
    ws = (r.get("windows") or [])[:k]
    cs = "\n\n".join(f"--- Window {i + 1} (rule {w.get('rule', '')}) ---\n{w['window']}" for i, w in enumerate(ws))
    luat = ", ".join(sorted(x for x, v in (r.get("rules") or {}).items() if v)) or "-"
    return HUONG_DAN.format(kenh=r.get("channel", "-"), host=r.get("dest_host", "-"), luat=luat, cua_so=cs)


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = float((a == b).mean())
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--bf16", action="store_true", help="nạp bf16 thay vì 4-bit (cần ~16 GB VRAM trống)")
    ap.add_argument("--gioi-han", type=int, default=None, help="chỉ chấm N incident đầu mỗi split (chạy thử)")
    ap.add_argument("--n-xem", type=int, default=20)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    assert not list(Path(a.model).glob("*.bin")) and not list(Path(a.model).glob("*.pt")), "chỉ nạp .safetensors"
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    kw = {"dtype": torch.bfloat16, "device_map": "cuda:0", "use_safetensors": True}
    if not a.bf16:
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.bfloat16)
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(a.model, **kw).eval()
    print(f"[i] nạp model {time.time() - t0:.0f} giây; VRAM {torch.cuda.memory_allocated() / 2**30:.1f} GB", flush=True)
    id_leak = tok.encode("LEAK", add_special_tokens=False)[0]
    id_ben = tok.encode("BENIGN", add_special_tokens=False)[0]
    print(f"[i] token đầu: LEAK -> {tok.decode([id_leak])!r}, BENIGN -> {tok.decode([id_ben])!r}", flush=True)

    cache_p = out / "diem_cache.jsonl"
    cache = {x["id"]: x for x in doc(cache_p)} if cache_p.exists() else {}
    ket = {}
    for sp in ("val", "test"):
        rows = doc(Path(a.bench) / f"{sp}.jsonl")
        if a.gioi_han:
            rows = rows[:a.gioi_han]
        can = [r for r in rows if r["id"] not in cache]
        can.sort(key=lambda r: len(prompt_cua(r)))   # gom độ dài gần nhau để đỡ padding
        print(f"[i] {sp}: {len(rows)} incident, cần chấm {len(can)}", flush=True)
        t_sp = time.time()
        with open(cache_p, "a", encoding="utf-8") as f:
            for i in range(0, len(can), a.bs):
                lo = can[i:i + a.bs]
                texts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM},
                                                  {"role": "user", "content": prompt_cua(r)}],
                                                 tokenize=False, add_generation_prompt=True) for r in lo]
                enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=6144).to("cuda:0")
                torch.cuda.synchronize()
                tb = time.time()
                with torch.no_grad():
                    lg = model(**enc).logits[:, -1, :].float()
                torch.cuda.synchronize()
                dt = (time.time() - tb) / len(lo)
                p2 = torch.softmax(lg[:, [id_leak, id_ben]], dim=-1)[:, 0].cpu().numpy()
                top = lg.argmax(-1).cpu().tolist()
                for r, p, tp_, n in zip(lo, p2, top, enc["attention_mask"].sum(1).tolist()):
                    cache[r["id"]] = {"id": r["id"], "p_leak": float(p), "token_top": tok.decode([tp_]), "so_token": int(n),
                                      "giay_gpu": dt}
                    f.write(json.dumps(cache[r["id"]], ensure_ascii=False) + "\n")
                if (i // a.bs) % 50 == 0:
                    print(f"    {sp} {i + len(lo)}/{len(can)} ({time.time() - t_sp:.0f} giây)", flush=True)
        ket[sp] = rows

    va, te = ket["val"], ket["test"]
    s_va = np.array([cache[r["id"]]["p_leak"] for r in va])
    s_te = np.array([cache[r["id"]]["p_leak"] for r in te])
    y_va = np.array([int(r["label"]) for r in va])
    y_te = np.array([int(r["label"]) for r in te])
    res = {}
    for tgt in (1.0, 0.99):
        t = M.thr_for_recall(s_va, y_va, tgt)
        res[f"recall_val{int(tgt * 100)}"] = M.summary(s_te, y_te, t, 0.10, 1000 if tgt == 1.0 else 0)
    res["nguong_0.5"] = M.at_threshold(s_te, y_te, 0.5)
    g = np.array([cache[r["id"]]["giay_gpu"] for r in te])
    ntok = np.array([cache[r["id"]]["so_token"] for r in te])
    nhan_llm = (s_te >= 0.5).astype(int)
    k = kappa(nhan_llm, y_te)
    res["thoi_gian_GPU_ms_moi_incident"] = {"TB": 1000 * float(g.mean()), "trung_vi": 1000 * float(np.median(g)),
                                            "p95": 1000 * float(np.percentile(g, 95)), "batch": a.bs,
                                            "luong_tu_hoa": "bf16" if a.bf16 else "4-bit NF4"}
    res["so_token_prompt"] = {"TB": float(ntok.mean()), "trung_vi": float(np.median(ntok)), "max": int(ntok.max())}
    res["kappa_LLM_vs_nhan_quy_tac_test"] = k
    res["bang_nham_lan_0.5"] = {"LLM1_nhan1": int(((nhan_llm == 1) & (y_te == 1)).sum()),
                                "LLM1_nhan0": int(((nhan_llm == 1) & (y_te == 0)).sum()),
                                "LLM0_nhan1": int(((nhan_llm == 0) & (y_te == 1)).sum()),
                                "LLM0_nhan0": int(((nhan_llm == 0) & (y_te == 0)).sum())}
    (out / "ket_qua.json").write_text(json.dumps({"phuong_phap": "B4 LLM zero-shot (Qwen2.5-7B-Instruct)", **res,
                                                  "system_prompt": SYSTEM, "user_prompt_mau": HUONG_DAN},
                                                 ensure_ascii=False, indent=2), encoding="utf-8")
    with open(out / "diem_test_LLM.csv", "w", encoding="utf-8-sig") as f:
        f.write("id,diem,nhan\n")
        for r, s, y in zip(te, s_te, y_te):
            f.write(f"{r['id']},{s:.6f},{y}\n")
    # 20 ca bất đồng để xem bằng mắt (ngẫu nhiên, seed 11), chia đều hai chiều nếu đủ
    bd1 = [(r, s) for r, s, y in zip(te, s_te, y_te) if s >= 0.5 and y == 0]
    bd0 = [(r, s) for r, s, y in zip(te, s_te, y_te) if s < 0.5 and y == 1]
    rng = random.Random(11)
    n1 = min(len(bd1), max(a.n_xem // 2, a.n_xem - len(bd0)))
    mau = rng.sample(bd1, n1) + rng.sample(bd0, min(len(bd0), a.n_xem - n1))
    with open(out / "bat_dong_xem_bang_mat.txt", "w", encoding="utf-8") as f:
        for r, s in mau:
            f.write(f"=== {r['id']} | nhãn quy tắc v4 = {r['label']} | P(LEAK) = {s:.3f} | loại = {r['meta'].get('kind')} | "
                    f"nguồn = {r.get('source')} | v4_doi_nhan = {r['meta'].get('v4_doi_nhan', '-')}\n")
            for w in r["windows"][:8]:
                f.write(f"--- [{w.get('rule')}]\n{w['window']}\n")
            f.write("\n")
    m = res["recall_val100"]
    print(f"[test] PR-AUC {m['PR_AUC']:.4f} | TP sót {m['TP_sot']}/{m['so_TP']} | giảm FP {m['giam_FP_%']:.1f}% | "
          f"κ(0,5) = {k:.3f} | {res['thoi_gian_GPU_ms_moi_incident']['TB']:.0f} ms/incident GPU", flush=True)
    print(json.dumps(res["bang_nham_lan_0.5"]))


if __name__ == "__main__":
    main()
