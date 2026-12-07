# -*- coding: utf-8 -*-
"""
Dựng benchmark công khai NexusLeak-Pub (incident DLP tổng hợp từ nguồn công khai):
  payload thô (body JSON một dòng gửi tới LLM / trang web) -> 25 regex gốc khớp -> nhãn TP/FP.

Chạy (từ D:\\nexus):
  D:\\anaconda\\python.exe -I -X utf8 code\\build_public_bench.py --n 12000
  D:\\anaconda\\python.exe -I -X utf8 code\\build_public_bench.py --n 600 --out data\\processed\\pub_nho   (bản nhỏ để thử)

Đầu ra: data/processed/<out>/{train,val,test}.jsonl + stats.json + examples/*.txt (vài payload mẫu để xem bằng mắt)
"""
import argparse
import ast
import glob
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C          # noqa: E402
import sinh_du_lieu as S    # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

PROMPTS = [  # dùng CHUNG cho cả TP lẫn FP để model không học "lối tắt" từ câu hỏi
    "Xem giúp mình đoạn này:", "Kiểm tra giúp nội dung sau có vấn đề gì không:", "Phân tích nội dung sau:",
    "Tóm tắt giúp mình:", "Sửa lỗi giúp:", "Giải thích đoạn này:", "Convert sang định dạng khác giúp mình:",
    "Can you check this?", "Explain the following:", "Fix this please:", "Review this:", "What is wrong here?",
    "Đây là nội dung mình đang làm, góp ý giúp:", "Viết lại cho gọn:",
]
VI_FILLER = ["Mình đang làm task tối ưu hệ thống, nhờ bạn hỗ trợ.", "Cảm ơn bạn, tiếp tục bước tiếp theo nhé.",
             "Chạy lại test giúp mình và báo kết quả.", "Nhớ giữ nguyên format cũ.", "Ok, làm tiếp phần còn lại."]
REMINDER = ("<system-reminder>\nAs you answer the user's questions, you can use the following context:\n"
            "# currentDate\nToday's date is 2026-10-12.\n</system-reminder>")


def h(s):
    return int(hashlib.md5(s.encode("utf-8")).hexdigest(), 16)


MUOI_CHIA = ""  # (H1) chuỗi "muối" thêm vào khoá trước khi băm; rỗng = cách chia mặc định (giữ nguyên như cũ)


def split_of(key, test_frac=0.15, val_frac=0.15):
    x = (h(MUOI_CHIA + key if MUOI_CHIA else key) % 10000) / 10000
    return "test" if x < test_frac else "val" if x < test_frac + val_frac else "train"


# ------------------------------------------------------------------ nguồn
NGUON_CFG_DA_HANG = ["cfg_netutils", "cfg_hier_config", "cfg_napalm", "cfg_napalm_huawei_vrp", "cfg_ensp_lab", "cfg_containerlab"]

_HANG_PATH = [  # (mẫu trong đường dẫn, hãng) — thứ tự quan trọng: mẫu cụ thể trước
    (r"huawei|vrp|ensp", "huawei"), (r"mikrotik|routeros|\.rsc$", "mikrotik"), (r"nokia|sros|srlinux|\bsrl|sr-sim", "nokia"),
    (r"junos|juniper|vjunos|vmx|vsrx|srx", "juniper"), (r"arista|\beos\b|ceos|arcos", "arista"),
    (r"fortinet|fortios|fortigate", "fortinet"), (r"paloalto|panos|palo_alto", "paloalto"), (r"aruba|aoscx", "aruba"),
    (r"procurve|comware|\bhp_", "hp"), (r"vyos", "vyos"), (r"ruckus|fastiron", "ruckus"), (r"cumulus", "cumulus"),
    (r"sonic", "sonic"), (r"\bf5\b|bigip|big-ip", "f5"), (r"\basa\b|cisco_asa", "cisco_asa"), (r"nxos|nx-os", "cisco_nxos"),
    (r"iosxr|ios_xr|cisco_xr|xrd|xrv", "cisco_xr"), (r"\bfrr\b|frrouting", "frr"), (r"adva", "adva"),
    (r"\bios\b|cisco_ios|iosv|csr1000|cat9k", "cisco_ios"),
]
_HANG_NOI_DUNG = [
    (r"(?m)^\s*sysname\s+\S+", "huawei"), (r"(?m)^/(?:interface|ip|system)\b", "mikrotik"),
    (r"(?m)^\s*(?:set\s+system\s+host-name|system\s*\{)", "juniper"), (r"(?m)^\s*configure\s*$[\s\S]*exit all", "nokia"),
    (r"(?m)^config\s+system\s+\w+", "fortinet"), (r"(?m)^\s*set\s+deviceconfig\b", "paloalto"), (r"(?m)^ltm\s+\w+", "f5"),
    (r"ASA Version", "cisco_asa"), (r"(?m)^\s*feature\s+\w+|NX-OS", "cisco_nxos"), (r"IOS XR", "cisco_xr"),
    (r"(?m)^\s*(?:hostname|interface\s+(?:Gigabit|FastEthernet|TenGig|Ethernet|Loopback|Vlan))", "cisco_ios"),
]


def hang_cua(rel, text):
    """Đoán hãng của một file cấu hình: theo đường dẫn trước, rồi theo nội dung (chỉ để THỐNG KÊ, không ảnh hưởng nhãn)."""
    p = rel.lower()
    for rx, h in _HANG_PATH:
        if re.search(rx, p):
            return h
    for rx, h in _HANG_NOI_DUNG:
        if re.search(rx, text[:20000]):
            return h
    return "khac"


def load_configs(da_hang=False):
    """File cấu hình thật/giả lập công khai: NetConfigQA2.1, batfish (testconfigs + networks), netpilot, netconan.
    da_hang=True (B2, cờ --cfg-da-hang): thêm cấu hình đa hãng từ test fixture/lab công khai (NGUON_CFG_DA_HANG)."""
    files = []
    files += glob.glob(str(RAW / "netconfigqa21" / "labs" / "*" / "configs" / "*"))
    files += [f for f in glob.glob(str(RAW / "batfish_configs" / "**" / "*"), recursive=True) if Path(f).is_file()]
    for ext in ("cfg", "conf", "partial", "rsc", "txt"):
        files += glob.glob(str(RAW / "netpilot_labs" / "**" / f"*.{ext}"), recursive=True)
    files += glob.glob(str(RAW / "netconan" / "**" / "sample-netconan-config.cfg"), recursive=True)
    if da_hang:
        for ten in NGUON_CFG_DA_HANG:
            files += sorted(f for f in glob.glob(str(RAW / ten / "**" / "*"), recursive=True)
                            if Path(f).is_file() and not Path(f).name.upper().startswith(("LICENSE", "LICENCE", "COPYING")))
    out = []
    for f in files:
        p = Path(f)
        if p.stat().st_size > 300_000 or p.stat().st_size < 60:
            continue
        t = p.read_text(encoding="utf-8", errors="replace")
        if "\x00" in t:
            continue
        rel = str(p.relative_to(RAW)).replace("\\", "/")
        fam = rel.split("/")[0]
        # LabD của NetConfigQA để riêng cho test (kiểm tra tổng quát hoá sang topology chưa thấy)
        sp = "test" if "/LabD/" in rel else split_of("cfg:" + rel)
        out.append({"path": rel, "family": fam, "text": t, "split": sp, "hang": hang_cua(rel, t)})
    return out


def load_cli_rows():
    p = glob.glob(str(RAW / "multivendor_cli" / "**" / "*.parquet"), recursive=True)
    if not p:
        return []
    import pandas as pd
    d = pd.read_parquet(p[0])
    m = d["command"].str.contains(r"(?i)password|secret|community|\bkey\b|neighbor|psk|pre-shared", regex=True, na=False)
    return d.loc[m, "command"].astype(str).str.slice(0, 200).tolist()


def load_telecom():
    """telecom-intent-config-sft-10k (Apache-2.0): cặp ý định -> cấu hình JSON 5G (CAMARA / O-RAN A1 / 3GPP 28.312 / O1 NRM).
    Dùng làm nội dung FP khó (cờ --fp-y-dinh). Chia split theo id mẫu để một mẫu không xuất hiện ở cả train và test."""
    ps = sorted(glob.glob(str(RAW / "telecom_intent_config" / "data" / "*.parquet")))
    if not ps:
        return []
    import pandas as pd
    out = []
    for p in ps:
        for r in pd.read_parquet(p).itertuples(index=False):
            msgs = {m["role"]: str(m["content"]) for m in r.messages}
            if not msgs.get("user") or not msgs.get("assistant"):
                continue
            ne = None
            if r.target_layer == "o1_nrm":
                try:
                    ne = json.loads(msgs["assistant"])["ManagedElement"]["id"]
                except Exception:
                    ne = None
            out.append({"id": str(r.id), "intent": msgs["user"], "config": msgs["assistant"], "layer": str(r.target_layer),
                        "ne": ne, "slice_type": str(r.slice_type), "sst": int(r.sst) if pd.notna(r.sst) else 1,
                        "sd": str(r.sd), "use_case": str(r.use_case), "region": str(r.region),
                        "latency_ms": float(r.latency_ms) if pd.notna(r.latency_ms) else None,
                        "split": split_of("tele:" + str(r.id))})
    return out


def _blocks(content):
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    out = []
    for b in content or []:
        if not isinstance(b, dict):
            continue
        t = b.get("type")
        if t == "text":
            out.append({"type": "text", "text": str(b.get("text", ""))})
        elif t == "tool_use":
            inp = b.get("input")
            if isinstance(inp, str):
                try:
                    inp = ast.literal_eval(inp)
                except Exception:
                    inp = {"raw": inp}
            out.append({"type": "tool_use", "id": str(b.get("id", "")), "name": str(b.get("name", "")), "input": inp})
        elif t == "tool_result":
            c = b.get("content")
            if isinstance(c, list):
                c = "\n".join(str(x.get("text", "")) if isinstance(x, dict) else str(x) for x in c)
            out.append({"type": "tool_result", "tool_use_id": str(b.get("tool_use_id", "")), "content": str(c)[:20000]})
    return out


def load_swe_sessions(max_sessions=3000):
    """(B3, cờ --vo-dai) nebius/SWE-agent-trajectories (CC BY 4.0) -> session theo định dạng Messages API.
    Mỗi trajectory: system_prompt + các lượt user (issue, kết quả lệnh) / ai (suy nghĩ + lệnh). Trung vị ~41 KB."""
    ps = sorted(glob.glob(str(RAW / "swe_agent_trajectories" / "data" / "*.parquet")))
    if not ps:
        return []
    import pandas as pd
    sess = []
    for p in ps:
        d = pd.read_parquet(p, columns=["instance_id", "model_name", "trajectory"])
        for i, r in enumerate(d.itertuples(index=False)):
            msgs, system = [], ""
            for x in r.trajectory:
                role, text = x.get("role"), str(x.get("text") or "")
                if role == "system":
                    system = str(x.get("system_prompt") or text)
                    continue
                role = {"ai": "assistant", "user": "user"}.get(role)
                if not role or not text:
                    continue
                bl = [{"type": "text", "text": text}]
                if msgs and msgs[-1]["role"] == role:
                    msgs[-1]["content"] += bl
                else:
                    msgs.append({"role": role, "content": bl})
            if len(msgs) >= 2 and msgs[0]["role"] == "user":
                key = f"swe:{r.instance_id}:{Path(p).stem[-14:-9]}{i}"
                sess.append({"key": key, "messages": msgs, "system": system[:30000], "split": split_of("sess:" + key)})
            if len(sess) >= max_sessions:
                return sess
    return sess


def load_sessions(max_sessions=2000):
    """Session Claude Code công khai -> list message theo đúng định dạng Messages API."""
    sess = []
    for name in ("claude_code_traces_mimo", "claude_code_traces_fable5"):
        for f in sorted(glob.glob(str(RAW / name / "**" / "*.jsonl"), recursive=True)):
            msgs = []
            for line in open(f, encoding="utf-8", errors="replace"):
                try:
                    e = json.loads(line)
                except Exception:
                    continue
                if e.get("type") not in ("user", "assistant") or not isinstance(e.get("message"), dict):
                    continue
                bl = _blocks(e["message"].get("content"))
                if not bl:
                    continue
                role = e["type"]
                if msgs and msgs[-1]["role"] == role:
                    msgs[-1]["content"] += bl
                else:
                    msgs.append({"role": role, "content": bl})
            if len(msgs) >= 2 and msgs[0]["role"] == "user":
                key = f"{name}:{Path(f).stem}"
                sess.append({"key": key, "messages": msgs, "split": split_of("sess:" + key)})
            if len(sess) >= max_sessions:
                return sess
    return sess


# ------------------------------------------------------------------ nội dung cấy
_REFRESH = [
    (re.compile(r"(?i)((?:password|key|secret)\s+7\s+)[0-9A-Fa-f]{4,}"), lambda r, m: m.group(1) + S.cisco7(r)),
    (re.compile(r"\$1\$[A-Za-z0-9./]{1,8}\$[A-Za-z0-9./]{22}"), lambda r, m: S.md5crypt(r)),
    (re.compile(r"\$9\$[A-Za-z0-9./\-]{6,}"), lambda r, m: S.juniper9(r)),
    (re.compile(r"%\^%#[^\s%]{8,}%\^%#"), lambda r, m: S.huawei_cipher(r)),
    (re.compile(r"\$2[aby]\$\d{2}\$[A-Za-z0-9./]{53}"), lambda r, m: S.bcrypt(r)),
    (re.compile(r"\$(?:5|6)\$[A-Za-z0-9./]{8,16}\$[A-Za-z0-9./]{20,}"), lambda r, m: S.shacrypt(r)),
]


def refresh_secrets(rng, t):
    """Thay giá trị bí mật trong cấu hình công khai bằng giá trị mới cùng định dạng (tránh model học thuộc giá trị)."""
    for rx, fn in _REFRESH:
        t = rx.sub(lambda m: fn(rng, m), t)
    return t


def hit_lines(cfg, rules_base):
    """Chỉ số các dòng có regex gốc khớp (tính một lần, lưu cache trong cfg)."""
    if "_hits" not in cfg:
        lines = cfg["text"].splitlines()
        hits = [i for i, ln in enumerate(lines) if any(rx.search(ln) for _, g, rx in rules_base)]
        if not hits and any(rx.search(cfg["text"]) for _, g, rx in rules_base):   # regex nhiều dòng (G04, G06)
            hits = [0]
        cfg["_hits"] = hits
    return cfg["_hits"]


HEADER_RULES = {f"G{i:02d}" for i in range(1, 8)}   # G01–G07: chỉ là dòng đầu file cấu hình, không chứa giá trị bí mật
MIN_CFG_LINES = 10


def la_tp_that(chunk_text, rules_base, ph=None):
    """Quy tắc nhãn v2: đoạn cấu hình chỉ là TP nếu có giá trị bí mật thật (khớp luật ngoài G01–G07, không phải
    placeholder) HOẶC đủ dài (>= MIN_CFG_LINES dòng cấu hình không rỗng, không phải chú thích)."""
    ph = ph or _PH
    co_gia_tri = any(not ph.search(m.group(0))
                     for name, g, rx in rules_base if name not in HEADER_RULES for m in rx.finditer(chunk_text))
    if co_gia_tri:
        return True
    dong = [ln for ln in chunk_text.splitlines() if ln.strip() and not ln.strip().startswith(("!", "#"))]
    return len(dong) >= MIN_CFG_LINES


def config_chunk(rng, cfg, rules_base, nhan_v2=False, ph=None):
    """Cắt đoạn 15–120 dòng QUANH một dòng có khớp regex gốc (giống người dùng dán một phần cấu hình).
    ph: regex placeholder (mặc định _PH; nhãn v3 dùng _PH3 rộng hơn)."""
    ph = ph or _PH
    lines = cfg["text"].splitlines()
    hits = hit_lines(cfg, rules_base)
    if not hits:
        return None
    for _ in range(4):
        if len(lines) <= 120 and rng.random() < 0.5:
            chunk = lines
        else:
            c = rng.choice(hits)
            n = rng.randint(15, 120)
            s = max(0, min(c - rng.randint(0, n - 1), max(0, len(lines) - n)))
            chunk = lines[s:s + n]
        t = "\n".join(chunk)
        ms = [m.group(0) for _, g, rx in rules_base for m in rx.finditer(t)]
        if not ms:
            continue
        # mọi chuỗi khớp đều là placeholder/giá trị đã che (xxxx, <key>, {{ }}) -> không phải lộ dữ liệu thật, bỏ
        if all(ph.search(x) for x in ms):
            continue
        if nhan_v2 and not la_tp_that(t, rules_base, ph):
            continue
        return refresh_secrets(rng, t) if rng.random() < 0.7 else t
    return None


_PH = re.compile(S.PLACEHOLDER_RX)
# (C5, nhãn v3) placeholder rộng hơn: giá trị chỉ là tên trường viết hoa (COMMUNITY, PASSWORD, SECRET, KEY, STRING...)
# hoặc community SNMP mặc định public/private — thường gặp trong file test parser, không phải bí mật.
_PH3 = re.compile(S.PLACEHOLDER_RX[:-1] + r"|(?-i:\b(?:COMMUNITY|PASSWORD|PASSWD|SECRET|KEY|STRING|PSK|SHARED-?KEY)\b)"
                  r"|\bcommunity\s+(?:public|private)\b)")


def noi_dung_tp_thay_duoc(noi_dung, mode, rules_base):
    """(C5, nhãn v3) Phần nội dung TP, ĐÚNG dạng nó xuất hiện trong payload (Read có số dòng ở đầu), có ít nhất một chuỗi
    khớp luật không? Nếu không, incident chỉ được tạo ra nhờ đoạn nhiễu dán kèm, còn bằng chứng TP thì hệ thống DLP
    không thấy -> không dùng làm TP."""
    view = "\n".join(f"{i:>6}\t{ln}" for i, ln in enumerate(noi_dung.splitlines(), 1)) if mode == "tool_read" else noi_dung
    return any(rx.search(view) for _, g, rx in rules_base)


# ------------------------------------------------------------------ (N1) nhãn v4
# IP RFC 1918 ở BẤT KỲ ngữ cảnh nào (G25 chỉ bắt trong dòng address/host/neighbor). Dải tài liệu RFC 5737, 1.1.1.1,
# 2001:db8::/32 không thuộc RFC 1918 nên tự nhiên không được tính.
_RFC1918 = re.compile(r"(?<![\d.])(?:10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d{1,3}\.\d{1,3}(?![\d.])")
_DONG_TEN = re.compile(r"(?im)^\s*(?:set\s+system\s+host-name|host-name|hostname|sysname|switchname)\s+[\"']?([A-Za-z0-9_.\-]+)")
_DONG_NEIGHBOR = re.compile(r"(?i)\bneighbor\s+([A-Za-z][A-Za-z0-9_.\-]*)([^\n]*)")
# Tên mẫu (1): cả tên chỉ là vai trò chung + số/chữ ngắn (router1, R1, sw2, PE6, Leaf10, spine-01, ASBR2, ACC1, dut...).
_TEN_VAI_TRO_SO = re.compile(
    r"(?i)^(?:r|rtr|router|sw|switch|s|pe|ce|p|leaf|spine|fw|firewall|host|device|node|dut|core|edge|border|agg|tor|"
    r"asbr|abr|rr|acc|access|dist|isp|isp[a-z]|inet|wan|lan|hq|br[a-z]?|site|branch|server|client|peer|cpe)[-_.]?\d*[a-z]?$")
# Tên mẫu (2): có một từ là tên hãng/nền tảng, giao thức/tính năng cấu hình, hoặc từ chỉ mẫu/thử nghiệm. Đây là kiểu tên
# file test parser (vd. batfish: "ios-ospf-process-inference", "aristaOspfCost", "nxos_bgp_2"), không phải thiết bị thật.
_TU_MAU = set((
    "example test tests testing lab sample samples demo foo bar baz dummy localhost default defaults template templates "
    "changeme name hostname my unnamed none null "
    "cisco ios iosxr xr nxos nx nexus asa csr juniper junos jnpr vmx vsrx srx mx qfx arista eos ceos veos huawei vrp nokia "
    "sros paloalto panorama pan fortinet fortigate f5 bigip imish cumulus vyos frr mikrotik checkpoint "
    "bgp ospf ospfv3 eigrp isis rip pim msdp igmp vrrp hsrp glbp bfd lldp cdp evpn vxlan vlan vlans vrf vrfs mpls ldp "
    "rsvp nat acl acls ipsec ike isakmp snmp ntp aaa tacacs radius syslog logging dhcp dns qos cos policer "
    "route routes routing map maps policy policies prefix filter filters firewall zone zones interface interfaces "
    "address addresses object objects group groups apply preprocess parsing parser parse ref refs reference references "
    "structured service services application applications class keyring keyrings neighbor neighbors static tunnel "
    "tunnels redistribute redistribution community communities list lists warn inactive validation normalization "
    "v gh rfc as vpn l acos abf ha metric add subtract myhostname ipv"
).split())


def _tu_cua_ten(ten):
    """Tách tên thành các từ: theo - _ . và theo chữ hoa kiểu camelCase; bỏ phần chỉ có số."""
    tu = []
    for p in re.split(r"[-_.]+", ten):
        tu += re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+", p)
    return [t.lower() for t in tu if not t.isdigit()]


def la_ten_mau(ten):
    """(N1) Tên thiết bị mẫu / tên file test, không phải định danh hạ tầng thật.
    Tên không có chữ số nào cũng coi là mẫu: thiết bị thật hầu như luôn đánh số (core-dc1-02, lhr-border-02), còn tên
    toàn chữ thường là tên mô tả bài test (storm-control, virtual-router) hoặc tên vai trò trong lab (CORE, ISP)."""
    if _TEN_VAI_TRO_SO.match(ten) or not re.search(r"\d", ten):
        return True
    tu = _tu_cua_ten(ten)
    return not tu or any(t in _TU_MAU for t in tu) or len(tu) >= 4


def co_gia_tri_bi_mat(t, rules_base, ph):
    """Có chuỗi khớp luật ngoài G01–G07 mà không phải placeholder (cùng định nghĩa với la_tp_that)."""
    return any(not ph.search(m.group(0)) for name, g, rx in rules_base if name not in HEADER_RULES for m in rx.finditer(t))


def co_dinh_danh_ha_tang(t):
    """(N1) Có thông tin định danh hạ tầng thật: IP RFC 1918, hoặc hostname/sysname/neighbor không phải tên mẫu."""
    if _RFC1918.search(t):
        return True
    if any(not la_ten_mau(m.group(1)) for m in _DONG_TEN.finditer(t)):
        return True
    return any(not la_ten_mau(m.group(1)) and not re.search(r"(?i)\bpeer[- ]?group\b|\bgroup\b", m.group(2))
               for m in _DONG_NEIGHBOR.finditer(t))


def ly_do_doi_nhan_v4(chunk_cfg, rules_base):
    """(N1, cờ --nhan-v4) Trả về lý do nếu TP phải đổi thành FP, None nếu giữ TP.
    chunk_cfg: đoạn cấu hình công khai (None nếu TP do bộ sinh -> giữ nguyên). Nếu đoạn không có giá trị bí mật
    (placeholder hiểu theo v3(a): COMMUNITY/PASSWORD/public/private cũng là mẫu) thì chỉ là TP khi
    >= MIN_CFG_LINES dòng cấu hình VÀ có định danh hạ tầng thật.
    Không dùng v3(b) ("chuỗi khớp luật phải nằm trong nội dung TP"): khi thử, v3(b) đổi cả đoạn cấu hình có IP RFC 1918
    (vd. router-id 10.10.10.1) thành FP chỉ vì luật neo đầu dòng không khớp — trái với chính quy tắc v4."""
    if chunk_cfg is None or co_gia_tri_bi_mat(chunk_cfg, rules_base, _PH3):
        return None
    dong = [ln for ln in chunk_cfg.splitlines() if ln.strip() and not ln.strip().startswith(("!", "#"))]
    if len(dong) < MIN_CFG_LINES:
        return "cfg_ngan_chi_placeholder"
    if not co_dinh_danh_ha_tang(chunk_cfg):
        return "cfg_dai_khong_dinh_danh"
    return None


def la_file_kiem_thu_batfish(path):
    """(K3) File thuộc bộ kiểm thử của batfish (fixture parser / unit test), xác định chỉ bằng đường dẫn nguồn:
    batfish_configs/projects/.../src/test/resources/... Không gồm batfish_configs/networks/ (mạng ví dụ) hay docs/."""
    p = (path or "").replace("\\", "/")
    return p.startswith("batfish_configs/projects/") and "/src/test/resources/" in p


def ly_do_doi_nhan_v5(chunk_cfg, cfg_path, rules_base):
    """(K3, cờ --nhan-v5 = v4 + quy tắc này) Đoạn cấu hình lấy từ file kiểm thử của batfish mà KHÔNG có giá trị bí mật
    (cùng định nghĩa co_gia_tri_bi_mat với placeholder v3 như v4) là FP, bất kể có IP RFC 1918 hay hostname "thật".
    Lý do: đó là file kiểm thử phần mềm, không phải dữ liệu hạ tầng của tổ chức nào. Chỉ dùng siêu dữ liệu nguồn;
    không dùng điểm model hay danh sách TP bị sót. Quy tắc viết trước khi chạy (docs/quy_trinh_chot.md, mục 5)."""
    if chunk_cfg is None or not la_file_kiem_thu_batfish(cfg_path):
        return None
    if co_gia_tri_bi_mat(chunk_cfg, rules_base, _PH3):
        return None
    return "v5_file_kiem_thu_batfish_khong_bi_mat"


def cfg_ngan_khong_bi_mat(rng, cfg, rules_base):
    """(B1, cờ --fp-cfg-ngan) FP khó từ cấu hình THẬT công khai: đoạn ngắn 3–9 dòng quanh một dòng định danh
    (hostname/sysname/set version/banner, G01–G07) mà KHÔNG khớp luật nào khác (không bí mật, không IP nội bộ)
    và không đủ 10 dòng cấu hình -> đúng định nghĩa FP của quy tắc nhãn v2 (la_tp_that = False)."""
    lines = cfg["text"].splitlines()
    if "_hdr" not in cfg:
        cfg["_hdr"] = [i for i, ln in enumerate(lines)
                       if any(rx.search(ln) for n, g, rx in rules_base if n in HEADER_RULES)]
    if not cfg["_hdr"]:
        return None
    for _ in range(6):
        c = rng.choice(cfg["_hdr"])
        n = rng.randint(3, 9)
        s = max(0, min(c - rng.randint(0, n - 1), max(0, len(lines) - n)))
        t = "\n".join(lines[s:s + n])
        if not any(rx.search(t) for n_, g, rx in rules_base if n_ in HEADER_RULES):
            continue
        if any(rx.search(t) for n_, g, rx in rules_base if n_ not in HEADER_RULES):
            continue
        if la_tp_that(t, rules_base):
            continue
        return t
    return None


# ------------------------------------------------------------------ carrier
def _msgs_dai(rng, sess, pool, kb_min, kb_max):
    """(B3) Lịch sử hội thoại DÀI: ngân sách log-đều trong [kb_min, kb_max] KB; nếu một session chưa đủ thì GHÉP thêm
    lượt từ session khác cùng split (giống request của trợ lý AI gửi lại toàn bộ lịch sử mỗi lượt)."""
    import math
    budget = int(1000 * math.exp(rng.uniform(math.log(kb_min), math.log(kb_max))))
    msgs, size = [], 0
    src, lan = sess, 0
    while size < budget and lan < 12:
        for m in src["messages"]:
            m = json.loads(json.dumps(m))
            sz = len(json.dumps(m, ensure_ascii=False))
            if msgs and size + sz > budget and len(msgs) >= 2:
                size = budget
                break
            if msgs and msgs[-1]["role"] == m["role"]:
                msgs[-1]["content"] += m["content"]
            else:
                msgs.append(m)
            size += sz
        src, lan = rng.choice(pool), lan + 1
    return msgs


def llm_api_payload(rng, sess, inject, mode, vo_dai=None):
    if vo_dai is not None:   # (B3) payload dài hàng chục–hàng trăm KB
        msgs = _msgs_dai(rng, sess, vo_dai["pool"], vo_dai["kb_min"], vo_dai["kb_max"])
    else:
        msgs = json.loads(json.dumps(sess["messages"][: rng.randint(2, 14)]))
        budget = rng.randint(4000, 40000)
        while len(json.dumps(msgs, ensure_ascii=False)) > budget and len(msgs) > 2:
            msgs.pop()
    if rng.random() < 0.75:
        msgs[0]["content"].insert(0, {"type": "text", "text": REMINDER})
    if inject is not None:
        if mode == "user_paste":
            fence = rng.random() < 0.6
            body = f"{rng.choice(PROMPTS)}\n\n" + ("```\n" + inject + "\n```" if fence else inject)
            if rng.random() < 0.4:
                body += "\n\n" + rng.choice(VI_FILLER)
            new = [{"role": "user", "content": [{"type": "text", "text": body}]}]
        else:
            fname = rng.choice(["router.cfg", "core01.conf", "running-config.txt", "backup/sw-02.cfg", "notes.md",
                                "data/sites.csv", "scanner/rules.py", "seed.sql", "README.md"])
            tid = "toolu_" + S.rs(rng, "abcdefghijklmnopqrstuvwxyz0123456789", 22)
            if mode == "tool_read":
                content = "\n".join(f"{i:>6}\t{ln}" for i, ln in enumerate(inject.splitlines(), 1))
                use = {"type": "tool_use", "id": tid, "name": "Read", "input": {"file_path": f"/home/dev/project/{fname}"}}
            else:
                content = inject
                use = {"type": "tool_use", "id": tid, "name": "Bash", "input": {"command": f"cat {fname}", "description": "Show file"}}
            new = [{"role": "assistant", "content": [{"type": "text", "text": "Let me look at the file."}, use]},
                   {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tid, "content": content}]}]
        if msgs[-1]["role"] == new[0]["role"]:
            msgs[-1]["content"] += new[0]["content"]
            msgs += new[1:]
        else:
            msgs += new
    system = (sess.get("system") or "You are a helpful coding assistant.") if vo_dai is not None else "You are a helpful coding assistant."
    body = {"model": rng.choice(["model-large", "model-medium", "model-small"]),
            "max_tokens": rng.choice([8192, 32000]), "messages": msgs,
            "system": [{"type": "text", "text": system}],
            "tools": [{"name": "Read"}, {"name": "Bash"}, {"name": "Edit"}], "stream": True}
    return "--- request body ---\n" + json.dumps(body, ensure_ascii=False, separators=(",", ":"))


def llm_gateway_payload(rng, sess, inject):
    hist = []
    for m in sess["messages"][: rng.randint(1, 4)]:
        txt = " ".join(b.get("text", "") for b in m["content"] if b["type"] == "text")[:3000]
        if txt:
            hist.append({"role": m["role"], "content": txt})
    if inject is not None:
        hist.append({"role": "user", "content": f"{rng.choice(PROMPTS)}\n{inject}"})
    body = {"model": rng.choice(["llm-chat-a", "llm-chat-b", "llm-chat-c"]), "messages": hist or [{"role": "user", "content": "hi"}],
            "stream": True, "temperature": 0.2}
    return "--- request body ---\n" + json.dumps(body, ensure_ascii=False, separators=(",", ":"))


def filler_text(rng, sess):
    parts = []
    for m in sess["messages"][: rng.randint(2, 8)]:
        for b in m["content"]:
            if b["type"] == "text" and len(b["text"]) > 40:
                parts.append(b["text"][:1500])
    if rng.random() < 0.5:
        parts.append(rng.choice(VI_FILLER))
    return parts or ["(no content)"]


def web_payload(rng, sess, inject):
    parts = filler_text(rng, sess)
    if inject is not None:
        parts.insert(rng.randint(0, len(parts)), inject)
    return "--- form ---\n" + "\n\n".join(parts)


def chat_ui_payload(rng, sess, inject):
    text = (rng.choice(PROMPTS) + "\n" + inject) if inject is not None else " ".join(filler_text(rng, sess))[:3000]
    body = {"prompt": text, "timezone": "Asia/Ho_Chi_Minh", "rendering_mode": "messages"}
    return "--- request body ---\n" + json.dumps(body, ensure_ascii=False, separators=(",", ":"))


HOSTS = {"llm_api": ["api.llm.example"], "llm_gateway": ["llm-gateway.example"],
         "chat_ui": ["chat.example.com", "assistant.example.org", "ai-chat.example.net"],
         "web": ["blog.example.com", "jobs.example.com", "forum.example.org", "code.example.com", "docs.example.com"],
         "telemetry": ["telemetry.example.com", "update.example.net", "metrics.example.org"]}
CARRIER_P = {1: [("llm_api", .40), ("llm_gateway", .20), ("chat_ui", .20), ("web", .20)],   # phân bố giả định, chia đều
             0: [("llm_api", .40), ("llm_gateway", .20), ("chat_ui", .20), ("web", .20)]}


def pick(rng, items):
    r, acc = rng.random(), 0.0
    for k, w in items:
        acc += w
        if r <= acc:
            return k
    return items[-1][0]


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12000, help="số incident cần dựng")
    ap.add_argument("--pos", type=float, default=0.15, help="tỉ lệ TP trong benchmark (giả định; evaluate.py có quy đổi precision theo --prevalence)")
    ap.add_argument("--out", default=str(ROOT / "data" / "processed" / "pub"))
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--k", type=int, default=8, help="số cửa sổ tối đa / incident")
    ap.add_argument("--width", type=int, default=256, help="số ký tự ngữ cảnh mỗi bên chuỗi khớp")
    ap.add_argument("--nhan-v2", action="store_true",
                    help="quy tắc nhãn v2: chỉ gán TP cho đoạn cấu hình có giá trị bí mật thật hoặc >= 10 dòng")
    ap.add_argument("--fp-y-dinh", type=float, default=0.0, metavar="TY_LE",
                    help="(B1) thêm loại FP 'y_dinh_cau_hinh' từ telecom_intent_config với tỉ lệ này trong các FP "
                         "(ví dụ 0.25); 0 = tắt, giữ nguyên benchmark cũ")
    ap.add_argument("--fp-cfg-ngan", type=float, default=0.0, metavar="TY_LE",
                    help="(B1) thêm loại FP 'cfg_ngan_khong_bi_mat': đoạn 3–9 dòng cấu hình công khai chỉ có dòng định danh, "
                         "không bí mật (FP theo nhãn v2), với tỉ lệ này trong các FP; 0 = tắt")
    ap.add_argument("--cfg-da-hang", action="store_true",
                    help="(B2) thêm cấu hình đa hãng công khai (netutils, hier_config, napalm, napalm-huawei-vrp, ensp-lab, containerlab)")
    ap.add_argument("--vo-dai", action="store_true",
                    help="(B3) thêm 'vỏ' từ SWE-agent-trajectories và cho payload llm_api dài (ghép nhiều lượt/nhiều session)")
    ap.add_argument("--vo-dai-kb", type=float, nargs=2, default=[20, 400], metavar=("MIN", "MAX"),
                    help="(B3) khoảng độ dài lịch sử hội thoại của payload llm_api, tính bằng KB (log-đều)")
    ap.add_argument("--swe-max", type=int, default=3000, help="(B3) số trajectory SWE-agent tối đa nạp vào")
    ap.add_argument("--giu-rieng-hang", default=None, metavar="HANG",
                    help="(C7) giữ riêng một hãng cho TEST: mọi file cấu hình của hãng đó (theo hang_cua) và bộ sinh TP "
                         "tương ứng (juniper->junos_set, huawei->huawei_vrp, cisco_ios->cisco_ios) chỉ nằm trong test")
    ap.add_argument("--nhan-v3", action="store_true",
                    help="(C5) quy tắc nhãn v3 = v2 + (a) giá trị kiểu COMMUNITY/PASSWORD/public/private coi là placeholder, "
                         "(b) TP phải có chuỗi khớp luật nằm trong chính nội dung TP (đúng dạng trong payload)")
    ap.add_argument("--cua-so-v2", action="store_true",
                    help="(C5) cắt cửa sổ kiểu mới: chuỗi khớp ở mép cửa sổ khác vẫn được cửa sổ riêng (không đổi nhãn)")
    ap.add_argument("--nhan-v4", action="store_true",
                    help="(N1) quy tắc nhãn v4 (đã gồm --nhan-v2): ĐỔI NHÃN TP->FP, không đổi incident. Đoạn cấu hình "
                         "không có giá trị bí mật (placeholder theo v3) chỉ là TP khi >= 10 dòng VÀ có định danh hạ tầng "
                         "thật (IP RFC 1918, hostname/sysname/neighbor không phải tên mẫu). Ghi thêm v4_doi_nhan.jsonl")
    ap.add_argument("--muoi-chia", default="", metavar="CHUOI",
                    help="(H1) đổi cách chia train/val/test theo nhóm nguồn: thêm CHUOI vào khoá trước khi băm. "
                         "Rỗng (mặc định) = cách chia cũ. Dùng để kiểm tra kết quả trên một tập test chưa từng xem")
    ap.add_argument("--giu-toan-van", action="store_true",
                    help="(H4) lưu toàn bộ payload vào trường text (mặc định chỉ 12.000 ký tự đầu). Không đổi incident, "
                         "nhãn, cửa sổ hay vector luật; chỉ để đo độ trễ đầu-cuối trên payload dài")
    ap.add_argument("--nhan-v5", action="store_true",
                    help="(K3) quy tắc nhãn v5 = v4 + đoạn cấu hình từ file kiểm thử batfish (projects/.../src/test/resources/) "
                         "không có giá trị bí mật là FP, bất kể IP nội bộ. Chỉ đổi nhãn, không đổi incident. "
                         "Ghi thêm v5_doi_nhan.jsonl")
    a = ap.parse_args()
    if a.nhan_v5:
        a.nhan_v4 = True                   # v5 gồm v4
    global MUOI_CHIA
    MUOI_CHIA = a.muoi_chia
    if a.nhan_v4 and a.nhan_v3:
        sys.exit("[!] --nhan-v4 đã gồm phần cần thiết của v3; không bật cùng --nhan-v3.")
    rng = random.Random(a.seed)
    rules = C.load_rules()
    rules_base = [r for r in rules if r[1] == "base"]

    configs = load_configs(da_hang=a.cfg_da_hang)
    sinh_giu_rieng = set()
    if a.giu_rieng_hang:
        for c in configs:
            if c["hang"] == a.giu_rieng_hang:
                c["split"] = "test"
        sinh_giu_rieng = {"juniper": {"junos_set"}, "huawei": {"huawei_vrp"}, "cisco_ios": {"cisco_ios"}}.get(a.giu_rieng_hang, set())
        print(f"[i] C7: giữ riêng hãng {a.giu_rieng_hang} cho test: {sum(c['hang'] == a.giu_rieng_hang for c in configs)} file "
              f"cấu hình, bộ sinh {sorted(sinh_giu_rieng)}")
    cli_rows = load_cli_rows()
    sessions = load_sessions()
    if a.vo_dai:
        swe = load_swe_sessions(a.swe_max)
        if not swe:
            sys.exit("[!] --vo-dai cần data/raw/swe_agent_trajectories (python -I -X utf8 scripts/tai_ve.py --ten swe_agent_trajectories).")
        print(f"[i] B3: thêm {len(swe)} trajectory SWE-agent làm vỏ; payload llm_api dài {a.vo_dai_kb[0]:g}–{a.vo_dai_kb[1]:g} KB")
        sessions += swe
    print(f"[i] cấu hình công khai: {len(configs)} file | lệnh CLI có từ khoá nhạy cảm: {len(cli_rows)} | session Claude Code: {len(sessions)}")
    neg_gens = S.NEGATIVE_GENS
    tele_pools = {}
    if a.fp_y_dinh > 0:
        tele = load_telecom()
        if not tele:
            sys.exit("[!] --fp-y-dinh cần data/raw/telecom_intent_config (chạy scripts/tai_ve.py --ten telecom_intent_config).")
        tele_pools = {sp: [t for t in tele if t["split"] == sp] or tele for sp in ("train", "val", "test")}
        print(f"[i] B1: FP ý định->cấu hình từ telecom_intent_config: {len(tele)} mẫu, tỉ lệ {a.fp_y_dinh:.0%} trong FP")
    moi = [(n, f, p) for n, f, p in (("y_dinh_cau_hinh", S.y_dinh_cau_hinh, a.fp_y_dinh),
                                     ("cfg_ngan_khong_bi_mat", None, a.fp_cfg_ngan)) if p > 0]
    if moi:
        con = 1 - sum(p for _, _, p in moi)
        neg_gens = [(n, f, w * con) for n, f, w in S.NEGATIVE_GENS] + moi
    if a.fp_cfg_ngan > 0:
        print(f"[i] B1: FP đoạn cấu hình công khai ngắn không bí mật, tỉ lệ {a.fp_cfg_ngan:.0%} trong FP")

    def sinh_fp(kind, fn, sp):
        """Gọi bộ sinh FP; với loại mới chỉ lấy nguồn thuộc đúng split sp (chống rò rỉ giữa train/val/test)."""
        if kind == "tai_lieu_lenh":
            return fn(rng, cli_rows)
        if kind == "y_dinh_cau_hinh":
            return fn(rng, tele_pools.get(sp))
        if kind == "cfg_ngan_khong_bi_mat":
            cand = pools[sp]["cfg_hit"] or cfg_hit
            for _ in range(8):
                t = cfg_ngan_khong_bi_mat(rng, rng.choice(cand), rules_base)
                if t:
                    return t
            return S.tai_lieu_lenh(rng, cli_rows)
        return fn(rng)
    if not sessions:
        sys.exit("[!] Chưa có session Claude Code (chạy scripts/tai_ve.py trước).")
    cfg_hit = [c for c in configs if hit_lines(c, rules_base)]
    print(f"[i] file cấu hình có khớp luật: {len(cfg_hit)}/{len(configs)}")
    pools = {sp: {"cfg_hit": [c for c in cfg_hit if c["split"] == sp], "sess": [s for s in sessions if s["split"] == sp]}
             for sp in ("train", "val", "test")}
    for sp in pools:   # phòng khi một split thiếu session
        if not pools[sp]["sess"]:
            pools[sp]["sess"] = sessions

    out = {"train": [], "val": [], "test": []}
    v4_doi = []                            # (N1) các TP bị nhãn v4 đổi thành FP, kèm đoạn cấu hình gốc để xem bằng mắt
    v5_doi = []                            # (K3) các TP (theo v4) bị nhãn v5 đổi thành FP
    stats = Counter()
    tries = 0
    while sum(len(v) for v in out.values()) < a.n and tries < a.n * 4:
        tries += 1
        label = int(rng.random() < a.pos)
        meta = {}
        chunk_cfg = None                   # (N1) đoạn cấu hình công khai gốc, trước khi bọc/ghép nhiễu
        cfg_path = None                    # (K3) đường dẫn nguồn của đoạn cấu hình đó (siêu dữ liệu, cho nhãn v5)
        # --- nội dung chính
        if label == 1:
            inj = None
            if configs and rng.random() < 0.45:
                sp_cfg = rng.choice(["train"] * 70 + ["val"] * 15 + ["test"] * 15)
                cand = pools[sp_cfg]["cfg_hit"] or cfg_hit
                cfg = rng.choice(cand)
                inj = config_chunk(rng, cfg, rules_base, nhan_v2=a.nhan_v2 or a.nhan_v3 or a.nhan_v4,
                                   ph=_PH3 if a.nhan_v3 else None)
                if inj is None:
                    stats["cfg_khong_cat_duoc->dung_bo_sinh"] += 1
                else:
                    kind, group, split = f"cfg_cong_khai:{cfg['family']}", "cfg:" + cfg["path"], cfg["split"]
                    chunk_cfg = inj
                    cfg_path = cfg["path"]
            if inj is None:
                kind, fn = S.chon(rng, S.POSITIVE_GENS)
                inj = fn(rng)
                group = f"gen:{kind}:{rng.randint(0, 59)}"
                split = "test" if kind in sinh_giu_rieng else split_of(group)
        else:
            kind, fn = S.chon(rng, neg_gens)
            if kind in ("y_dinh_cau_hinh", "cfg_ngan_khong_bi_mat"):   # chọn nhóm/split trước để lấy nguồn đúng split
                group = f"gen:{kind}:{rng.randint(0, 59)}"
                split = split_of(group)
                inj = sinh_fp(kind, fn, split)
            else:                              # giữ nguyên thứ tự gọi rng như bản cũ (tái lập benchmark mặc định)
                inj = fn(rng, cli_rows) if kind == "tai_lieu_lenh" else fn(rng)
                group = f"gen:{kind}:{rng.randint(0, 59)}"
                split = split_of(group)
        if label == 1 and a.fp_y_dinh > 0 and rng.random() < a.fp_y_dinh:   # (B1) TP cũng có khung ticket ý định
            inj = S.boc_y_dinh(rng, inj, tele_pools.get(split))
            meta["boc_y_dinh"] = True
        elif label == 1 and kind != "bang_ke_thiet_bi" and rng.random() < 0.25:   # TP khó: bọc như tài liệu
            inj = S.boc_markdown(rng, inj)
            meta["boc_markdown"] = True
        noi_dung_tp = inj
        # --- nhiễu đi kèm (cả TP lẫn FP): model phải tự tìm cửa sổ quyết định
        if rng.random() < 0.35:
            nk, nfn = S.chon(rng, neg_gens)
            extra = sinh_fp(nk, nfn, split)
            inj = inj + "\n\n" + extra if rng.random() < 0.5 else extra + "\n\n" + inj
            meta["nhieu_kem"] = nk
        # --- carrier
        carrier = "telemetry" if (label == 0 and kind == "nhieu_web" and rng.random() < 0.5) else pick(rng, CARRIER_P[label])
        sess = rng.choice(pools[split]["sess"])
        if carrier == "llm_api":
            mode = rng.choice(["user_paste", "user_paste", "tool_read", "bash_cat"])
            vd = {"pool": pools[split]["sess"], "kb_min": a.vo_dai_kb[0], "kb_max": a.vo_dai_kb[1]} if a.vo_dai else None
            text = llm_api_payload(rng, sess, inj, mode, vd)
            meta["mode"] = mode
        elif carrier == "llm_gateway":
            text = llm_gateway_payload(rng, sess, inj)
        elif carrier == "chat_ui":
            text = chat_ui_payload(rng, sess, inj)
        else:
            text = web_payload(rng, sess, inj)
        if a.nhan_v3 and label == 1 and not noi_dung_tp_thay_duoc(noi_dung_tp, meta.get("mode"), rules_base):
            stats["v3_bo_tp_bang_chung_khong_khop_luat"] += 1
            continue
        label_ra = label                   # (N1) chỉ đổi nhãn ghi ra; mọi lần gọi rng ở trên giữ nguyên như nhãn v2
        if a.nhan_v4 and label == 1:
            ly_do = ly_do_doi_nhan_v4(chunk_cfg, rules_base)
            if ly_do:
                label_ra = 0
                meta["v4_doi_nhan"] = ly_do
        if a.nhan_v5 and label_ra == 1:    # (K3) chỉ xét TP còn lại sau v4; chỉ dựa vào siêu dữ liệu nguồn
            ly_do5 = ly_do_doi_nhan_v5(chunk_cfg, cfg_path, rules_base)
            if ly_do5:
                label_ra = 0
                meta["v5_doi_nhan"] = ly_do5
        rec = {"id": f"pub-{len(out['train']) + len(out['val']) + len(out['test']):06d}", "source": "pub:" + kind,
               "dest_host": rng.choice(HOSTS[carrier]), "channel": "web_post", "text": text, "label": label_ra,
               "label_soft": float(label_ra), "label_src": "synthetic",
               "group": group + "|" + sess["key"], "meta": {**meta, "kind": kind, "carrier": carrier, "session": sess["key"]}}
        rec = C.featurize_record(rec, rules, k=a.k, width=a.width, cua_so_v2=a.cua_so_v2)
        if rec["n_base_hits"] == 0:      # hệ thống DLP sẽ không tạo incident -> không thuộc bài toán
            stats["bo_khong_khop_luat"] += 1
            continue
        rec["text_len"] = len(text)
        # giữ phần đầu để xem; vector luật + cửa sổ đã tính trên toàn văn. (H4) --giu-toan-van: lưu cả payload để đo độ trễ
        rec["text"] = text if a.giu_toan_van else text[:12000]
        out[split].append(rec)
        if "v4_doi_nhan" in meta:
            stats[f"v4_doi_nhan:{meta['v4_doi_nhan']}"] += 1
            stats[f"v4_doi_nhan_{split}"] += 1
            v4_doi.append({"id": rec["id"], "split": split, "kind": kind, "ly_do": meta["v4_doi_nhan"],
                           "doan_cfg": chunk_cfg})
        if "v5_doi_nhan" in meta:
            stats[f"v5_doi_nhan:{meta['v5_doi_nhan']}"] += 1
            stats[f"v5_doi_nhan_{split}"] += 1
            v5_doi.append({"id": rec["id"], "split": split, "kind": kind, "ly_do": meta["v5_doi_nhan"],
                           "nguon": cfg_path, "doan_cfg": chunk_cfg})
        stats[f"{split}:{label_ra}"] += 1
        stats[f"kind:{kind}:{label_ra}"] += 1
        stats[f"carrier:{carrier}:{label_ra}"] += 1

    od = Path(a.out)
    for sp, rows in out.items():
        rng.shuffle(rows)
        C.write_jsonl(od / f"{sp}.jsonl", rows)
    if a.nhan_v4:
        C.write_jsonl(od / "v4_doi_nhan.jsonl", v4_doi)
    if a.nhan_v5:
        C.write_jsonl(od / "v5_doi_nhan.jsonl", v5_doi)
    ex = od / "examples"
    ex.mkdir(parents=True, exist_ok=True)
    for lab in (1, 0):
        for r in [r for r in out["test"] if r["label"] == lab][:4]:
            (ex / f"{'TP' if lab else 'FP'}_{r['id']}_{r['meta']['kind'].replace(':', '_')}.txt").write_text(
                f"label={lab} kind={r['meta']['kind']} carrier={r['meta']['carrier']} dest={r['dest_host']}\n"
                f"rules_khop={[k for k, v in r['rules'].items() if v]}\n\n--- CỬA SỔ ---\n" +
                "\n\n".join(f"[{w['rule']}] {w['window']}" for w in r["windows"]) +
                "\n\n--- PAYLOAD (đầu) ---\n" + r["text"][:6000], encoding="utf-8")
    rule_rate = Counter()
    for rows in out.values():
        for r in rows:
            for k, v in r["rules"].items():
                if v:
                    rule_rate[f"{k}:{r['label']}"] += 1
    stats_out = {"so_luong": {sp: len(v) for sp, v in out.items()},
                 "tp": {sp: sum(r["label"] for r in v) for sp, v in out.items()},
                 "chi_tiet": dict(sorted(stats.items())), "regex_khop_theo_nhan": dict(sorted(rule_rate.items()))}
    (od / "stats.json").write_text(json.dumps(stats_out, ensure_ascii=False, indent=2), encoding="utf-8")
    # thống kê theo hãng (file riêng, không đổi train/val/test/stats): số file, số file có khớp luật, số incident TP dùng file đó
    hang_of = {"cfg:" + c["path"]: c["hang"] for c in configs}
    tk = {}
    for c in configs:
        d = tk.setdefault(c["hang"], {"so_file": 0, "file_khop_luat": 0, "incident_TP": 0})
        d["so_file"] += 1
        d["file_khop_luat"] += int(bool(c.get("_hits")) or bool(hit_lines(c, rules_base)))
    for rows in out.values():
        for r in rows:
            g = r["group"].split("|")[0]
            if r["label"] == 1 and g in hang_of:
                tk[hang_of[g]]["incident_TP"] += 1
    tk = dict(sorted(tk.items(), key=lambda kv: -kv[1]["file_khop_luat"]))
    (od / "thong_ke_hang.json").write_text(json.dumps(tk, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[i] file cấu hình có khớp luật theo hãng:", {h: v["file_khop_luat"] for h, v in tk.items()})
    # độ dài payload (ký tự, trước khi cắt để lưu) — file riêng
    import statistics
    def tk_dai(v):
        v = sorted(v)
        return {"n": len(v), "trung_vi": statistics.median(v), "p90": v[int(0.9 * (len(v) - 1))], "max": v[-1]} if v else {}
    allr = [r for rows in out.values() for r in rows]
    dd = {"tat_ca": tk_dai([r["text_len"] for r in allr])}
    for car in HOSTS:
        dd[car] = tk_dai([r["text_len"] for r in allr if r["meta"]["carrier"] == car])
    (od / "thong_ke_do_dai.json").write_text(json.dumps(dd, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[i] độ dài payload (ký tự): trung vị", dd["tat_ca"].get("trung_vi"), "| p90", dd["tat_ca"].get("p90"),
          "| llm_api trung vị", dd["llm_api"].get("trung_vi"))
    print(json.dumps({k: stats_out[k] for k in ("so_luong", "tp")}, ensure_ascii=False))
    print(f"[i] Ghi vào {od}")


if __name__ == "__main__":
    main()
