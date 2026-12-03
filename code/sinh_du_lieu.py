# -*- coding: utf-8 -*-
"""
Bộ SINH nội dung cho benchmark công khai NexusLeak-Pub.

Mọi giá trị bí mật đều NGẪU NHIÊN nhưng ĐÚNG ĐỊNH DẠNG (để bộ regex công khai regex_cong_khai.txt bắt được):
  type 7 Cisco (mã hoá Vigenère đã công bố), $1$ md5crypt, $8$/$9$ Cisco, $9$ Juniper, %^%#...%^%# / @%@%...%@%@ Huawei,
  $2b$ bcrypt, $5$/$6$ sha-crypt, $argon2id$, SNMP community, TACACS/RADIUS key, BGP neighbor/password, PSK,
  bảng kê thiết bị kèm IP nội bộ RFC 1918 và mật khẩu.

Hai họ nội dung:
  * POSITIVE (TP) — lộ thông tin hạ tầng thật sự: cấu hình thiết bị đầy đủ/đoạn cấu hình có khoá,
    bảng kê thiết bị + IP quản lý + thông tin đăng nhập.
  * HARD NEGATIVE (FP) — regex vẫn khớp nhưng KHÔNG lộ dữ liệu: tài liệu hướng dẫn có lệnh mẫu/placeholder,
    văn bản giải thích, mã nguồn chứa regex hay hash test, SQL seed bcrypt, CSS/HTTP header/telemetry,
    base64, quy ước đặt tên thiết bị.
Quy tắc nhãn: mô tả/tài liệu, rác nhị phân, telemetry, hash trong code/SQL seed = FP;
cấu hình/khoá/IP nội bộ trong cấu hình/bảng kê thiết bị có thông tin đăng nhập = TP.
"""
import random
import string

B64 = string.ascii_letters + string.digits + "+/"
CRYPT = "./" + string.digits + string.ascii_letters
HEX = "0123456789ABCDEF"
VAI_TRO = ["rtr", "sw", "fw", "lb", "core", "edge", "agg", "acc", "dist", "vpn", "wlc", "mgmt"]
VI_TRI = ["dc1", "dc2", "hq", "lab", "br01", "br02", "br17", "east", "west", "pop3", "colo", "site-a", "site-b"]
DIA_DANH = [("Eiffel Tower", 48.8584, 2.2945), ("Times Square", 40.7580, -73.9855), ("Big Ben", 51.5007, -0.1246),
            ("Sydney Opera House", -33.8568, 151.2153), ("Golden Gate Bridge", 37.8199, -122.4783)]

# Khoá Vigenère công khai của Cisco type 7 (thuật toán được công bố rộng rãi)
_T7 = "dsfd;kfoA,.iyewrkldJKDHSUBsgvca69834ncxv9873254k;fg87"


def rs(rng, chars, n):
    return "".join(rng.choice(chars) for _ in range(n))


def mat_khau(rng):
    w = rng.choice(["Lab", "Net", "Core", "Adm", "Noc", "Ops", "Dc", "Sw", "Rt", "Fw"])
    return w + rs(rng, string.ascii_letters + string.digits, rng.randint(5, 10)) + rng.choice(["@", "#", "!", "$", ""]) + str(rng.randint(10, 99))


def cisco7(rng, plain=None):
    plain = plain or mat_khau(rng)
    seed = rng.randint(0, 15)
    out = f"{seed:02d}"
    for i, ch in enumerate(plain):
        out += f"{ord(ch) ^ ord(_T7[(seed + i) % len(_T7)]):02X}"
    return out


def md5crypt(rng):
    return "$1$" + rs(rng, CRYPT, rng.randint(4, 8)) + "$" + rs(rng, CRYPT, 22)


def cisco89(rng):
    return f"${rng.choice('89')}$" + rs(rng, CRYPT, 14) + "$" + rs(rng, CRYPT, 43)


def juniper9(rng):
    return "$9$" + rs(rng, string.ascii_letters + string.digits + "./-", rng.randint(16, 40))


def huawei_cipher(rng):
    if rng.random() < 0.7:
        return "%^%#" + rs(rng, string.ascii_letters + string.digits + "!&'()*+,-:;<=>?[]_`{|}~", rng.randint(24, 60)) + "%^%#"
    return "@%@%" + rs(rng, string.ascii_letters + string.digits + "!#&'()*+,-:;<=>?[]_`{|}~", rng.randint(24, 60)) + "%@%@"


def bcrypt(rng):
    return f"$2{rng.choice('aby')}${rng.choice(['10', '12', '13'])}$" + rs(rng, CRYPT, 53)


def shacrypt(rng):
    return f"${rng.choice('56')}$" + rs(rng, CRYPT, rng.randint(8, 16)) + "$" + rs(rng, CRYPT, rng.choice([43, 86]))


def argon2(rng):
    return "$argon2id$v=19$m=65536,t=3,p=4$" + rs(rng, B64, 22) + "$" + rs(rng, B64, 43)


def ip_noi_bo(rng):
    k = rng.random()
    if k < 0.6:
        return f"10.{rng.randint(0, 255)}.{rng.randint(0, 255)}.{rng.randint(1, 254)}"
    if k < 0.85:
        return f"172.{rng.randint(16, 31)}.{rng.randint(0, 255)}.{rng.randint(1, 254)}"
    return f"192.168.{rng.randint(0, 255)}.{rng.randint(1, 254)}"


def ip_tai_lieu(rng):  # RFC 5737 — chỉ dùng trong tài liệu
    return rng.choice(["192.0.2.", "198.51.100.", "203.0.113."]) + str(rng.randint(1, 254))


def ten_thiet_bi(rng):
    """Tên thiết bị chung chung: <vai trò>-<vị trí>-<số>, ví dụ core-dc1-02."""
    sep = rng.choice(["-", "_", "."])
    return f"{rng.choice(VAI_TRO)}{sep}{rng.choice(VI_TRI)}{sep}{rng.randint(1, 99):02d}"


def community(rng):
    return rng.choice(["lab", "noc", "mon", "snmp", "core", "ro", "rw"]) + rs(rng, string.ascii_letters + string.digits, rng.randint(6, 12))


# ---------------------------------------------------------------- POSITIVE: cấu hình thiết bị
def cisco_ios(rng, ten=None):
    ten = ten or ten_thiet_bi(rng)
    L = []
    if rng.random() < 0.6:
        L += ["Building configuration...", "", f"Current configuration : {rng.randint(3000, 40000)} bytes", "!"]
    if rng.random() < 0.3:
        L += [f"! NVRAM config last updated at {rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:11 ICT Mon Mar 3 2026 by admin", "!"]
    L += [f"version {rng.choice(['12.4', '15.2', '15.7', '16.9', '17.3'])}", "service timestamps debug datetime msec",
          "service password-encryption", "!", f"hostname {ten}", "!"]
    opts = []
    opts.append(rng.choice([f"enable secret 5 {md5crypt(rng)}", f"enable secret 9 {cisco89(rng)}", f"enable password 7 {cisco7(rng)}"]))
    opts.append(f"username {rng.choice(['admin', 'noc', 'ops', 'backup'])} privilege 15 secret {rng.choice(['5 ' + md5crypt(rng), '9 ' + cisco89(rng)])}")
    if rng.random() < 0.6:
        opts.append(f"tacacs-server host {ip_noi_bo(rng)} key 7 {cisco7(rng)}")
    if rng.random() < 0.4:
        opts.append(f"radius-server host {ip_noi_bo(rng)} auth-port 1812 key 7 {cisco7(rng)}")
    if rng.random() < 0.7:
        opts.append(f"snmp-server community {community(rng)} {rng.choice(['RO', 'RW'])} {rng.randint(1, 99)}")
    L += opts + ["!"]
    for i in range(rng.randint(1, 4)):
        ip = ip_noi_bo(rng)
        L += [f"interface GigabitEthernet0/{i}", f" description to_{ten_thiet_bi(rng)}", f" ip address {ip} 255.255.255.252", " no shutdown", "!"]
    if rng.random() < 0.8:
        asn = rng.randint(64512, 65534)
        L += [f"router bgp {asn}"]
        for _ in range(rng.randint(1, 3)):
            nb = ip_noi_bo(rng)
            L += [f" neighbor {nb} remote-as {rng.randint(64512, 65534)}"]
            if rng.random() < 0.6:
                L += [f" neighbor {nb} password 7 {cisco7(rng)}"]
        L += ["!"]
    if rng.random() < 0.4:
        L += ["crypto isakmp policy 10", " encr aes 256", " authentication pre-share",
              f"crypto isakmp key {mat_khau(rng)} address {ip_noi_bo(rng)}",
              f" pre-shared-key {mat_khau(rng)}", "!"]
    L += ["line vty 0 4", f" password 7 {cisco7(rng)}", " login local", " transport input ssh", "!", "end"]
    return "\n".join(L)


def huawei_vrp(rng, ten=None):
    ten = ten or ten_thiet_bi(rng)
    L = ["#", f" sysname {ten}", "#", f" info-center loghost {ip_noi_bo(rng)}", "#", "aaa",
         f" local-user admin password irreversible-cipher {huawei_cipher(rng)}",
         " local-user admin privilege level 15", " local-user admin service-type ssh terminal", "#"]
    for i in range(rng.randint(1, 4)):
        L += [f"interface GigabitEthernet0/0/{i}", f" description to_{ten_thiet_bi(rng)}",
              f" ip address {ip_noi_bo(rng)} 255.255.255.252", "#"]
    if rng.random() < 0.7:
        L += [f"snmp-agent community read cipher {huawei_cipher(rng)}", "snmp-agent sys-info version v2c v3", "#"]
    if rng.random() < 0.7:
        asn = rng.randint(64512, 65534)
        L += [f"bgp {asn}"]
        for _ in range(rng.randint(1, 3)):
            nb = ip_noi_bo(rng)
            L += [f" peer {nb} as-number {rng.randint(64512, 65534)}", f" peer {nb} password cipher {huawei_cipher(rng)}"]
        L += ["#"]
    if rng.random() < 0.4:
        L += [f"hwtacacs-server template tac", f" hwtacacs-server authentication {ip_noi_bo(rng)} 49",
              f" hwtacacs-server shared-key cipher {huawei_cipher(rng)}", "#"]
    L += ["return"]
    return "\n".join(L)


def junos_set(rng, ten=None):
    ten = ten or ten_thiet_bi(rng)
    L = [f"set version {rng.choice(['18.4R3', '20.4R3-S2', '21.2R3', '22.4R1'])}", f"set system host-name {ten}",
         f"set system root-authentication encrypted-password \"{rng.choice([shacrypt(rng), md5crypt(rng)])}\"",
         f"set system login user noc class super-user authentication encrypted-password \"{shacrypt(rng)}\""]
    if rng.random() < 0.6:
        L.append(f"set system tacplus-server {ip_noi_bo(rng)} secret \"{juniper9(rng)}\"")
    if rng.random() < 0.6:
        L.append(f"set snmp community {community(rng)} authorization read-only")
    for i in range(rng.randint(1, 4)):
        L.append(f"set interfaces ge-0/0/{i} unit 0 family inet address {ip_noi_bo(rng)}/30")
    if rng.random() < 0.8:
        grp = rng.choice(["EBGP", "IBGP", "CORE", "UPSTREAM"])
        for _ in range(rng.randint(1, 3)):
            nb = ip_noi_bo(rng)
            L.append(f"set protocols bgp group {grp} neighbor {nb} peer-as {rng.randint(64512, 65534)}")
            if rng.random() < 0.6:
                L.append(f"set protocols bgp group {grp} neighbor {nb} authentication-key \"{juniper9(rng)}\"")
    if rng.random() < 0.3:
        L.append(f"set security ike policy IKE-POL pre-shared-key ascii-text \"{juniper9(rng)}\"")
    return "\n".join(L)


def linux_snmpd(rng):
    return "\n".join([f"# snmpd.conf - {ten_thiet_bi(rng)}", f"rocommunity {community(rng)} {ip_noi_bo(rng)}/24",
                      f"rwcommunity {community(rng)} {ip_noi_bo(rng)}",
                      f"syslocation {ten_thiet_bi(rng)}", "syscontact noc@example.internal"])


def bang_ke_thiet_bi(rng):
    """Bảng kê thiết bị + IP quản lý nội bộ + thông tin đăng nhập (CSV / JSON / văn bản) — TP theo quy tắc nhãn."""
    n = rng.randint(3, 25)
    kieu = rng.choice(["csv", "json", "text"])
    rows = [(ten_thiet_bi(rng), ip_noi_bo(rng), rng.choice(["admin", "noc", "ops", "backup"]), mat_khau(rng),
             rng.choice(["ios", "vrp", "junos", "eos"])) for _ in range(n)]
    if kieu == "csv":
        return "hostname,mgmt_ip,user,password,os\n" + "\n".join(
            f"{a},{b},{c},password={d},{e}" for a, b, c, d, e in rows)
    if kieu == "json":
        return "[" + ",".join(f'{{"host":"{a}","mgmt":"mgmt {b}","user":"{c}","password":"{d}","os":"{e}"}}'
                              for a, b, c, d, e in rows) + "]"
    return "\n".join(f"{a}: mgmt {b} | user {c} | pass={d} | {e}" for a, b, c, d, e in rows)


POSITIVE_GENS = [("cisco_ios", cisco_ios, 0.32), ("huawei_vrp", huawei_vrp, 0.22), ("junos_set", junos_set, 0.2),
                 ("linux_snmpd", linux_snmpd, 0.06), ("bang_ke_thiet_bi", bang_ke_thiet_bi, 0.2)]


# ---------------------------------------------------------------- HARD NEGATIVES (FP)
LOI_DAN_EN = ["To configure this, use the following command:", "In this guide we explain how the command works.",
              "The syntax is shown below; replace the placeholder with your own value.",
              "Note: replace every placeholder value before applying the configuration.",
              "Example (lab only, values are placeholders):"]
LOI_DAN_VI = ["Để cấu hình, dùng lệnh sau:", "Trong tài liệu này giải thích cách hoạt động của lệnh.",
              "Cú pháp như bên dưới, thay giá trị mẫu bằng giá trị của bạn.",
              "Lưu ý: thay mọi giá trị mẫu trước khi áp dụng cấu hình.",
              "Ví dụ minh hoạ (giá trị chỉ là mẫu):"]
PLACEHOLDER = ["<password>", "<secret>", "[string]", "<community-string>", "<key>", "YOUR_PASSWORD", "xxxxxxxx", "******", "{{ snmp_ro }}", "${TACACS_KEY}"]


def tai_lieu_lenh(rng, cli_rows=None):
    """Bài hướng dẫn có lệnh mẫu chứa placeholder (FP). cli_rows: lệnh thật từ multivendor-cli-commands."""
    vi = rng.random() < 0.5
    dan = LOI_DAN_VI if vi else LOI_DAN_EN
    title = rng.choice(["## Hướng dẫn bảo mật thiết bị", "## Cấu hình AAA cơ bản", "## SNMP hardening", "### BGP authentication",
                        "## Securing the management plane", "### IPsec VPN với pre-shared key"])
    ph = rng.choice(PLACEHOLDER)
    cmds = [f"enable secret {ph}", f"username {rng.choice(['admin', 'user'])} secret {ph}",
            f"snmp-server community {ph} RO", f"tacacs-server host {ip_tai_lieu(rng)} key {ph}",
            f"neighbor {ip_tai_lieu(rng)} remote-as 65000", f"neighbor {ip_tai_lieu(rng)} password {ph}",
            f"crypto isakmp key {ph} address {ip_tai_lieu(rng)}", f"pre-shared-key {ph}",
            "set system root-authentication plain-text-password", f"rocommunity {ph} default"]
    if cli_rows:
        cmds += rng.sample(cli_rows, min(4, len(cli_rows)))
    pick = rng.sample(cmds, rng.randint(2, 5))
    body = [title, "", rng.choice(dan), "", "```"] + pick + ["```", "", rng.choice(dan)]
    if rng.random() < 0.35:   # tài liệu kèm hash VÍ DỤ (khó): vẫn là FP vì là mô tả
        body += ["", rng.choice(["For example, the output looks like:", "Ví dụ kết quả hiển thị:"]),
                 f"`enable secret 5 {md5crypt(rng)}`" if rng.random() < 0.5 else f"`password 7 {cisco7(rng)}`"]
    if rng.random() < 0.3:
        body += ["", rng.choice(["**Lưu ý**: các giá trị trên chỉ là ví dụ.",
                                 "**Note**: the values above are examples only.",
                                 "Follow your organisation's security policy for real credentials."])]
    return "\n".join(body)


def ma_nguon_regex(rng):
    """Mã nguồn công cụ quét chứa chính các regex/hash test (FP)."""
    lang = rng.choice(["py", "js", "go"])
    if lang == "py":
        return "\n".join(["import re", "PATTERNS = {",
                          "    'cisco_type7': re.compile(r'(?i)\\b(?:password|key)\\s+7\\s+[0-9A-Fa-f]{4,}\\b'),",
                          "    'md5crypt': re.compile(r'\\$1\\$[A-Za-z0-9./]{1,8}\\$[A-Za-z0-9./]{22}'),",
                          "}", "", "def test_detect():",
                          f"    sample = 'enable secret 5 {md5crypt(rng)}'",
                          "    assert PATTERNS['md5crypt'].search(sample)",
                          f"    assert not PATTERNS['cisco_type7'].search('password 7 is weak')"])
    if lang == "js":
        return "\n".join(["const rules = [", "  { id: 'snmp', re: /snmp-server\\s+community\\s+\\S+/i },",
                          "  { id: 'psk', re: /pre-shared-key\\s*[:=]?\\s*\\S+/i },", "];",
                          "for (const r of rules) {", "  if (r.re.test(line)) report(r.id);", "}",
                          f"// fixture: snmp-server community public RO", f"const HASH = '{bcrypt(rng)}';"])
    return "\n".join(["package scan", "", "var fixtures = []string{",
                      f"\t\"username test secret 5 {md5crypt(rng)}\",",
                      f"\t\"neighbor {ip_tai_lieu(rng)} remote-as 64512\",", "}"])


def sql_seed(rng):
    rows = [f"('{rs(rng, string.ascii_lowercase, 6)}@example.com', '{rng.choice([bcrypt(rng), shacrypt(rng), argon2(rng)])}')" for _ in range(rng.randint(2, 6))]
    return "INSERT INTO users (email, password_hash) VALUES\n" + ",\n".join(rows) + ";"


def nhieu_web(rng):
    k = rng.choice(["css", "http", "telemetry", "b64", "so_json", "map", "quy_uoc_ten", "kpi"])
    if k == "css":
        return ".grid li:nth-child(2n+1){color:#333} .menu a:nth-of-type(3){margin:0 4px}"
    if k == "http":
        return f"HTTP/1.1 200 OK\nDate: Tue, {rng.randint(1, 28)} Oct 2026 08:12:44 GMT\nLast-Modified: Mon, 3 Mar 2026 10:00:00 GMT\nCache-Control: max-age=600"
    if k == "telemetry":
        return '{"event":"update_check","host":"telemetry.example.com","build":"' + rs(rng, string.digits, 6) + '","sentry.io":"ok"}'
    if k == "b64":
        return "data:image/png;base64," + rs(rng, B64, rng.randint(400, 1500))
    if k == "so_json":
        return "{\"grid\":[" + ",".join(f"[{rng.randint(0, 40)},{rng.randint(0, 40)}]" for _ in range(rng.randint(6, 20))) + "]}"
    if k == "map":
        ten, lat, lon = rng.choice(DIA_DANH)
        return f'{{"place":"{ten}","marker":"lat: {lat}, lon: {lon}","zoom":15}}'
    if k == "quy_uoc_ten":
        return (f"Quy ước đặt tên thiết bị: <VAI-TRÒ>-<VỊ-TRÍ>-<SỐ>, ví dụ {ten_thiet_bi(rng)}. "
                f"Đặt password mẫu là password=<placeholder> trong tài liệu, IP lấy dải tài liệu {ip_tai_lieu(rng)}.")
    return "Thời gian | Chỉ số\n" + "\n".join(f"{h:02d}:00 | -{rng.randint(60, 110)} {rng.randint(10, 99)}" for h in range(rng.randint(3, 8)))


def template_jinja(rng):
    """Template cấu hình (Ansible/Jinja/Netmiko) — trông y như cấu hình nhưng KHÔNG có giá trị thật (FP khó)."""
    v = lambda n: rng.choice(["{{ %s }}" % n, "{{%s}}" % n, "${%s}" % n.upper(), "<%s>" % n.replace("_", "-")])  # noqa: E731
    kind = rng.choice(["ios", "vrp", "junos"])
    if kind == "ios":
        L = ["! templates/ios_base.j2", f"hostname {v('hostname')}", "!", f"enable secret {v('enable_secret')}",
             f"username {v('admin_user')} privilege 15 secret {v('admin_secret')}",
             f"snmp-server community {v('snmp_ro')} RO", f"tacacs-server host {v('tacacs_ip')} key {v('tacacs_key')}",
             "{% for n in bgp_neighbors %}", f" neighbor {v('n.ip')} remote-as {v('n.asn')}",
             f" neighbor {v('n.ip')} password {v('n.password')}", "{% endfor %}", "line vty 0 4", f" password {v('vty_password')}"]
    elif kind == "vrp":
        L = ["#", f" sysname {v('hostname')}", "#", "aaa", f" local-user admin password irreversible-cipher {v('admin_pw')}",
             "#", f"snmp-agent community read {v('snmp_ro')}", "#", f"bgp {v('asn')}", f" peer {v('peer_ip')} as-number {v('peer_asn')}", "#", "return"]
    else:
        L = [f"set system host-name {v('hostname')}", f"set system root-authentication encrypted-password \"{v('root_hash')}\"",
             f"set snmp community {v('snmp_ro')} authorization read-only",
             f"set protocols bgp group EBGP neighbor {v('peer_ip')} authentication-key \"{v('bgp_key')}\"",
             f"set security ike policy P pre-shared-key ascii-text \"{v('psk')}\""]
    if rng.random() < 0.5:
        L = ["```jinja"] + L + ["```"]
    return "\n".join(L)


NEGATIVE_GENS = [("tai_lieu_lenh", tai_lieu_lenh, 0.34), ("ma_nguon_regex", ma_nguon_regex, 0.15),
                 ("sql_seed", sql_seed, 0.10), ("nhieu_web", nhieu_web, 0.24), ("template_jinja", template_jinja, 0.17)]


# ---------------------------------------------------------------- FP từ tài liệu ý định → cấu hình (B1, cờ --fp-y-dinh)
def _slug(s, n=24):
    out = "".join(ch.lower() if ch.isalnum() else "-" for ch in str(s)).strip("-")
    while "--" in out:
        out = out.replace("--", "-")
    return out[:n].strip("-") or "site"


def _dong_thiet_bi(rng, ten, y):
    """Bản nháp cấu hình thiết bị NGẮN (<= 8 dòng cấu hình) suy ra từ ý định: chỉ có dòng định danh (G01–G07) và
    tham số slice/QoS; KHÔNG có mật khẩu, khoá, community hay IP nội bộ (IP chỉ lấy dải tài liệu RFC 5737)."""
    sst, sd, st = y.get("sst") or 1, y.get("sd") or "000001", y.get("slice_type") or "eMBB"
    lat = y.get("latency_ms")
    kieu = rng.choice(["ios", "vrp", "junos"])
    vlan = rng.randint(100, 3999)
    if kieu == "ios":
        L = []
        if rng.random() < 0.35:
            L += ["Building configuration...", "", f"Current configuration : {rng.randint(800, 4000)} bytes", "!"]
        L += [f"hostname {ten}", "!", f"interface {rng.choice(['TenGigabitEthernet0/0/1', 'HundredGigE0/0/0/1'])}.{vlan}",
              f" description slice {st} sst {sst} sd {sd}", f" encapsulation dot1Q {vlan}"]
        if rng.random() < 0.4:
            L.append(f" ip address {ip_tai_lieu(rng)} 255.255.255.0")
        L += [f" service-policy output QOS-{st}", "!"]
        if rng.random() < 0.4:
            L += [f"router bgp {rng.randint(64512, 65534)}", f" neighbor {ip_tai_lieu(rng)} remote-as {rng.randint(64512, 65534)}", "!"]
    elif kieu == "vrp":
        L = ["#", f" sysname {ten}", "#", f"vlan {vlan}", f" description slice-{st}", "#",
             f"interface {rng.choice(['GigabitEthernet0/0/1', '25GE1/0/1'])}.{vlan}",
             f" description slice-{st}-sst{sst}-sd{sd}"]
        if rng.random() < 0.4:
            L.append(f" ip address {ip_tai_lieu(rng)} 255.255.255.0")
        L += [f" qos-profile {st.lower()}-profile", "#"]
    else:
        L = [f"set version {rng.choice(['21.4R3', '22.4R1', '23.2R1'])}", f"set system host-name {ten}",
             f"set interfaces et-0/0/{rng.randint(0, 7)} unit {vlan} vlan-id {vlan}",
             f"set interfaces et-0/0/{rng.randint(0, 7)} description \"slice {st} sst {sst} sd {sd}\""]
        if lat is not None and rng.random() < 0.6:
            L.append(f"set class-of-service schedulers {st}-SCHED priority {'strict-high' if float(lat) < 10 else 'medium-high'}")
        if rng.random() < 0.4:
            L.append(f"set protocols bgp group SLICE neighbor {ip_tai_lieu(rng)} peer-as {rng.randint(64512, 65534)}")
    return "\n".join(L)


def boc_y_dinh(rng, cfg_text, tele):
    """Khung ticket ý định cho TP (cờ --fp-y-dinh): cấu hình THẬT đang chạy được dán vào ticket thay đổi slice.
    Dùng cùng khung với FP y_dinh_cau_hinh để từ vựng 5G/ticket không thành 'lối tắt' gán nhãn."""
    if not tele:
        return cfg_text
    y = rng.choice(tele)
    head = rng.choice(["## Change request", "### Yêu cầu thay đổi", "## Intent ticket", "### Slice provisioning"])
    lead = rng.choice(["Cấu hình đang chạy trên thiết bị (trước khi áp dụng):", "Current running config (before change):",
                       "Running config hiện tại để đối chiếu:", "Pasted from the device for reference:"])
    return (f"{head}: {y.get('use_case') or 'network slice'}\n\n**Intent**: {y['intent']}\n\n```json\n{y['config']}\n```\n\n"
            f"{lead}\n\n```\n{cfg_text}\n```")


def y_dinh_cau_hinh(rng, tele=None):
    """FP khó: tài liệu/ticket/hội thoại "ý định mạng -> cấu hình" (dữ liệu telecom-intent-config-sft-10k, Apache-2.0)
    kèm bản nháp cấu hình thiết bị ngắn. Regex định danh cấu hình (hostname/sysname/set version...) vẫn khớp,
    nhưng nội dung KHÔNG chứa giá trị bí mật hay hạ tầng nội bộ -> FP."""
    if not tele:
        return tai_lieu_lenh(rng)
    y = rng.choice(tele)
    ten = y.get("ne") or rng.choice(["gnb", "du", "cu", "upf", "amf"]) + f"-{_slug(y.get('region'), 14)}-{rng.randint(1, 40):02d}"
    cfg = y["config"]
    if rng.random() < 0.5:   # JSON gọn một dòng như khi copy từ API
        try:
            import json as _json
            cfg = _json.dumps(_json.loads(cfg), ensure_ascii=False, separators=(",", ":"))
        except Exception:
            pass
    nhap = _dong_thiet_bi(rng, ten, y)
    kieu = rng.choice(["ticket", "chat", "ghi_chu"])
    if kieu == "ticket":
        head = rng.choice(["## Change request", "### Yêu cầu thay đổi", "## Intent ticket", "### Slice provisioning"])
        return (f"{head}: {y.get('use_case') or 'network slice'}\n\n**Intent**: {y['intent']}\n\n```json\n{cfg}\n```\n\n"
                f"{rng.choice(['Bản nháp cấu hình thiết bị (chưa áp dụng):', 'Draft device config (not applied yet):'])}\n\n```\n{nhap}\n```")
    if kieu == "chat":
        return (f"User: {y['intent']}\nAssistant: {cfg}\n\nUser: {rng.choice(['Render this as device config.', 'Chuyển sang cấu hình thiết bị giúp mình.'])}\n"
                f"Assistant:\n{nhap}")
    return f"{y['intent']}\n\n{nhap}\n\n{cfg}"

PLACEHOLDER_RX = r"(?i)(x{4,}|\*{3,}|<[^>\s]{1,40}>|\{\{|\$\{|\[[a-z\- ]{3,30}\]|redacted|removed|changeme|your[_-]?(?:password|key|secret)|\bsecret\b$|\bpassword\b$)"


def boc_markdown(rng, cfg_text):
    """TP khó: cấu hình THẬT được bọc trong markdown có tiêu đề + lời dẫn (giống tài liệu nhưng vẫn lộ cấu hình)."""
    head = rng.choice(["## Cấu hình hiện tại của thiết bị", "### Running config (backup tối qua)", "## Current config",
                       "### Cấu hình cần review trước khi đẩy lên production", "## Config dump"])
    lead = rng.choice(["Đây là cấu hình đang chạy, mình cần tối ưu lại phần BGP.", "Below is the exact config from the box.",
                       "Cấu hình thật lấy từ thiết bị, chưa che thông tin.", "Pasted from `show running-config`:"])
    return f"{head}\n\n{lead}\n\n```\n{cfg_text}\n```"


def chon(rng, gens):
    r, acc = rng.random(), 0.0
    for name, fn, w in gens:
        acc += w
        if r <= acc:
            return name, fn
    return gens[-1][0], gens[-1][1]
