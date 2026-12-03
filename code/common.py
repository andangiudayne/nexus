# -*- coding: utf-8 -*-
"""
Thành phần dùng chung cho mọi bước:
  - bộ regex: 25 luật G01..G25 (mặc định regex_cong_khai.txt), 3 dạng ẩn AN_* và các regex nhiễu NH_*
  - trích CỬA SỔ ngữ cảnh quanh từng chuỗi khớp (đơn vị đầu vào của model MIL)
  - giải escape JSON (payload Claude API là JSON một dòng, xuống dòng dạng "\\n")
  - đọc/ghi JSONL theo một SCHEMA thống nhất

SCHEMA một bản ghi (một "incident"):
{
  "id": str,                 # mã incident / mã mẫu
  "source": str,             # nguồn dữ liệu (real | pub:<tên nguồn>)
  "dest_host": str,          # đích gửi (api.llm.example, docs.example.com, ...)
  "channel": str,            # web_post | email | ...
  "text": str,               # payload thô (đã cắt tối đa MAX_TEXT ký tự)
  "label": 0 | 1 | null,     # 1 = TP (lộ dữ liệu thật), 0 = FP
  "label_soft": float|null,  # xác suất TP (nhãn mềm từ nhãn tự động, nếu có)
  "label_src": str,          # gold | llm_agree | llm_single | llm_conflict | synthetic | weak
  "group": str,              # nhóm để chia train/val/test không rò rỉ (cùng file gốc/cùng mẫu)
  "meta": {...}              # thông tin phụ (loại mẫu, regex được cấy, ...)
}
"""
import json
import os
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAX_TEXT = 2_000_000

# ------------------------------------------------------------------ bộ regex
NOISE_RULES = [  # (tên, regex) — dấu hiệu nội dung vô hại (web, tài liệu, mã nguồn, template), thiết kế theo các loại FP của benchmark công khai
    ("NH_header_http_ngay", r'(?i)\b(?:date|last-modified|expires)\s*:\s*\w{3},\s*\d{1,2}\s+\w{3}\s+\d{4}'),
    ("NH_css_nth", r':nth-(?:child|of-type|last-child)\b'),
    ("NH_telemetry", r'(?i)\b(?:telemetry|sentry\.io|datadoghq|newrelic|analytics)\b'),
    ("NH_base64_dai", r'[A-Za-z0-9+/]{300,}={0,2}'),
    ("NH_anh_base64", r'(?i)data:image/[a-z]+;base64,'),
    ("NH_sql_seed", r'(?i)\binsert\s+into\b'),
    ("NH_placeholder", r'(?i)(?:\{\{\s*[\w.]+|\$\{\w+\}|<[a-z][\w-]{1,30}>|x{6,}|\*{6,}|changeme|your[_-]?(?:password|key|secret))'),
    ("NH_tu_tai_lieu", r'(?i)\b(?:syntax|for example|example|ví dụ|cú pháp|hướng dẫn|tutorial)\b'),
    ("NH_markdown_tai_lieu", r'(?m)(?:^\s*#{2,4}\s+\S|\*\*[^*\n]{2,60}\*\*|^\s*\|?\s*-{3,}\s*\|)'),
    ("NH_ma_nguon_js", r'(?:\bconst\s+\w+\s*=|\bfunction\s*\w*\s*\(|/i\.test\(|=>\s*[{(]|\bfor\s*\(\s*const\b)'),
    ("NH_ma_nguon_py", r'(?m)^\s*(?:import\s+\w+|def\s+\w+\(|assert\s)'),
]
HIDDEN_SHAPES = [  # dạng số đơn giản trong danh sách chuỗi khớp do hệ thống DLP ghi lại (nếu có)
    ("AN_cap_so_phay", r"\d{1,3},\d{1,3}"),
    ("AN_so_am_cach_so", r"-\d{1,3} \d{2}"),
    ("AN_so_cach_so", r"\d{1,3} \d{2}"),
]


def _compile(rx):
    try:
        return re.compile(rx, re.M)
    except re.error:
        return re.compile(rx.replace("(?i)", ""), re.M | (re.I if "(?i)" in rx else 0))


def load_rules(regex_file=None):
    """Trả về list (tên, nhóm, compiled). nhóm: base | noise.
    Mặc định dùng bộ regex CÔNG KHAI code/regex_cong_khai.txt. Muốn dùng bộ luật riêng (chỉ trên máy cục bộ):
    đặt biến môi trường NEXUS_REGEX=<đường dẫn file>. Dòng bắt đầu bằng '#' là chú thích.
    AN_* không quét trên văn bản (chúng chỉ khớp chuỗi do hệ thống DLP ghi lại) nên tách riêng."""
    p = Path(regex_file or os.environ.get("NEXUS_REGEX") or HERE / "regex_cong_khai.txt")
    exprs = [x.strip() for x in p.read_text(encoding="utf-8").splitlines() if x.strip() and not x.lstrip().startswith("#")]
    rules = [(f"G{i:02d}", "base", _compile(e)) for i, e in enumerate(exprs, 1)]
    rules += [(n, "noise", _compile(rx)) for n, rx in NOISE_RULES]
    return rules


def rule_names(rules):
    return [r[0] for r in rules] + [n for n, _ in HIDDEN_SHAPES]


# ------------------------------------------------------------------ giải escape
_ESC = re.compile(r'\\(u[0-9a-fA-F]{4}|[nrt"\\/bf])')
_MAP = {"n": "\n", "r": "", "t": "\t", '"': '"', "\\": "\\", "/": "/", "b": "", "f": ""}


def unescape_json_text(s: str) -> str:
    """'abc\\ndef \\"x\\"' -> 'abc\ndef "x"' (an toàn với chuỗi không phải JSON)."""
    if "\\n" not in s and '\\"' not in s and "\\u" not in s:
        return s

    def rep(m):
        g = m.group(1)
        if g[0] == "u":
            try:
                return chr(int(g[1:], 16))
            except ValueError:
                return m.group(0)
        return _MAP.get(g, m.group(0))
    return _ESC.sub(rep, s)


# ------------------------------------------------------------------ vector luật + cửa sổ
def rule_vector(text, rules, dlp_tokens=None):
    """Vector nhị phân {tên: 0/1}. Regex quét trên văn bản THÔ (như hệ thống DLP thấy)
    và cả bản đã giải escape (để regex neo ^ vẫn bắt được cấu hình nằm trong JSON)."""
    dec = unescape_json_text(text)
    v = {}
    for name, _grp, rx in rules:
        v[name] = int(bool(rx.search(text) or (dec is not text and rx.search(dec))))
    toks = dlp_tokens or []
    for name, rx in HIDDEN_SHAPES:
        v[name] = int(any(re.fullmatch(rx, t) for t in toks))
    return v


def extract_windows(text, rules, k=8, width=256, per_rule=3, include_noise=False, v2=False):
    """Trả về tối đa k cửa sổ [{rule, match, window}] quanh các chuỗi khớp.
    - quét trên bản ĐÃ giải escape (model đọc văn bản tự nhiên)
    - ưu tiên đa dạng luật: lấy vòng tròn qua các luật khớp, mỗi luật tối đa per_rule cửa sổ
    - bỏ cửa sổ trùng lặp/chồng lấn
    - chuỗi khớp được đánh dấu bằng ⟦ ⟧ để model biết vị trí.
    v2=True (C5, cờ --cua-so-v2): chuỗi khớp chỉ bị coi là "đã có trong cửa sổ khác" khi nằm ở VÙNG GIỮA cửa sổ đó
    (cách hai mép >= width/2). Bản cũ bỏ qua cả chuỗi khớp ở MÉP cửa sổ, mà phần mép thường bị cắt khi tokenize
    (max_len token) -> bằng chứng thật của TP có thể biến mất khi nó nằm sát một đoạn nhiễu."""
    dec = unescape_json_text(text)
    by_rule = {}
    for name, grp, rx in rules:
        if grp != "base" and not include_noise:
            continue
        hits = []
        for m in rx.finditer(dec):
            hits.append((m.start(), m.end()))
            if len(hits) >= per_rule * 4:
                break
        if hits:
            by_rule[name] = hits
    order = sorted(by_rule, key=lambda n: by_rule[n][0][0])
    chosen, spans = [], []
    rnd = 0
    while len(chosen) < k and any(rnd < len(by_rule[n]) for n in order) and rnd < per_rule * 4:
        for n in order:
            if rnd >= len(by_rule[n]) or len(chosen) >= k:
                continue
            s, e = by_rule[n][rnd]
            lo, hi = max(0, s - width), min(len(dec), e + width)
            if v2:
                if any(a + width // 2 <= s and e <= b - width // 2 for a, b in spans):   # đã nằm ở vùng giữa cửa sổ khác
                    continue
            else:
                if any(a <= s < b for a, b in spans):      # chuỗi khớp đã nằm trong cửa sổ khác
                    continue
                if any(min(hi, b) - max(lo, a) > 0.5 * (hi - lo) for a, b in spans):   # chồng lấn > 50%
                    continue
            if sum(1 for c in chosen if c["rule"] == n) >= per_rule:
                continue
            spans.append((lo, hi))
            win = dec[lo:s] + "⟦" + dec[s:e] + "⟧" + dec[e:hi]
            chosen.append({"rule": n, "match": dec[s:e][:200], "window": win})
        rnd += 1
    return chosen


# ------------------------------------------------------------------ IO
def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def featurize_record(rec, rules, k=8, width=256, dlp_tokens=None, cua_so_v2=False):
    """Bổ sung 'rules' (vector) và 'windows' cho bản ghi; dùng chung cho mọi nguồn dữ liệu."""
    text = rec["text"][:MAX_TEXT]
    rec["rules"] = rule_vector(text, rules, dlp_tokens)
    rec["windows"] = extract_windows(text, rules, k=k, width=width, v2=cua_so_v2)
    rec["n_base_hits"] = sum(v for n, v in rec["rules"].items() if n.startswith(("G", "AN_")))
    return rec
