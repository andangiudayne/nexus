# -*- coding: utf-8 -*-
"""
Model deep learning cho bài toán phân loại TP/FP incident DLP:

    HybridMIL = Transformer encoder (đọc từng CỬA SỔ ngữ cảnh quanh chuỗi khớp regex)
              + Multiple-Instance Learning (gated attention + max) gộp các cửa sổ thành 1 incident
              + nhánh vector luật (G01..G25, AN_*, NH_*) + nhánh đích gửi (dest_host)
              -> 1 logit P(TP) cho incident  + điểm từng cửa sổ (giải thích: cửa sổ nào khiến báo động)

Vì sao MIL: nhãn có ở mức incident, nhưng bằng chứng chỉ nằm ở 1-2 chỗ khớp trong payload hàng trăm KB.
Incident là TP nếu ÍT NHẤT MỘT cửa sổ là lộ dữ liệu thật -> đúng giả định MIL chuẩn (Ilse et al., 2018).

Backbone gợi ý (chạy được trên CPU): jhu-clsp/ettin-encoder-32m (nhanh), jhu-clsp/mmBERT-small (đa ngữ, có tiếng Việt),
Podric/prowl-secret-encoder (đã học phát hiện secret). Có GPU: mmBERT-base, cisco-ai/SecureBERT2.0-base.
"""
import hashlib
import os

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
# transformers >= 5 (kèm gói `kernels`) mặc định tải "hub kernel" (mã đã biên dịch từ Hugging Face Hub) mỗi lần gọi
# model.train()/eval(): vừa là chạy mã tải về (trái quy tắc an toàn của đề tài), vừa gọi API Hub liên tục và làm hỏng
# huấn luyện khi bị giới hạn lượt (HTTP 429). Tắt hẳn; model vẫn chạy bằng cài đặt PyTorch thường.
os.environ["USE_HUB_KERNELS"] = "NO"

import torch                      # noqa: E402
import torch.nn as nn             # noqa: E402
from transformers import AutoModel  # noqa: E402

try:
    from transformers.utils import logging as _hf_logging
    _hf_logging.disable_progress_bar()
except Exception:
    pass

N_HOST_BUCKETS = 64


def host_bucket(host: str) -> int:
    if not host:
        return 0
    return 1 + int(hashlib.md5(host.lower().encode()).hexdigest(), 16) % (N_HOST_BUCKETS - 1)


def load_encoder(encoder_name):
    """AutoModel + VÁ trọng số bị thiếu.
    Bản .safetensors của ettin/mmBERT (do SFconvertbot chuyển) chỉ lưu embedding dưới tên 'decoder.weight'
    (embedding đầu vào dùng chung với đầu ra MLM) -> AutoModel báo MISSING 'embeddings.tok_embeddings.weight'
    và khởi tạo NGẪU NHIÊN. Hàm này chép lại từ file gốc; còn thiếu thì dừng hẳn để không huấn luyện trên embedding rác."""
    from pathlib import Path
    enc, info = AutoModel.from_pretrained(encoder_name, output_loading_info=True)
    missing = list(info.get("missing_keys", []))
    st = Path(encoder_name) / "model.safetensors"
    if missing and st.exists():
        from safetensors import safe_open
        own = enc.state_dict()
        fixed = []
        with safe_open(str(st), "pt") as f:
            keys = set(f.keys())
            for k in missing:
                cands = [k] + [p + k for p in ("model.", "backbone.", "encoder.", "bert.", "roberta.", "distilbert.")]
                if k.endswith(("tok_embeddings.weight", "word_embeddings.weight")):
                    cands.append("decoder.weight")
                src = next((c for c in cands if c in keys), None)
                if src is not None and tuple(f.get_slice(src).get_shape()) == tuple(own[k].shape):
                    own[k] = f.get_tensor(src)
                    fixed.append(f"{k} <- {src}")
        enc.load_state_dict(own)
        missing = [k for k in missing if not any(x.startswith(k + " ") for x in fixed)]
        if fixed:
            print("[i] vá trọng số encoder:", "; ".join(fixed))
    if missing:
        raise RuntimeError(f"Encoder {encoder_name} còn thiếu trọng số (sẽ bị khởi tạo ngẫu nhiên): {missing[:5]}")
    return enc


class HybridMIL(nn.Module):
    def __init__(self, encoder_name, rule_names, hidden=256, dropout=0.1, use_rules=True, use_host=True,
                 pooling="attn+max", freeze_layers=0):
        super().__init__()
        self.enc = load_encoder(encoder_name)
        d = self.enc.config.hidden_size
        self.rule_names = list(rule_names)
        n_rules = len(self.rule_names)
        self.use_rules, self.use_host, self.pooling = use_rules, use_host, pooling
        # luật đã sinh ra cửa sổ (0 = không rõ / cửa sổ dự phòng / dữ liệu phụ)
        self.win_rule_emb = nn.Embedding(n_rules + 1, d)
        nn.init.zeros_(self.win_rule_emb.weight)
        self.proj = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout))
        self.att_v = nn.Linear(hidden, 128)
        self.att_u = nn.Linear(hidden, 128)
        self.att_w = nn.Linear(128, 1)
        self.inst_head = nn.Linear(hidden, 1)
        extra = 0
        if use_rules:
            self.rule_mlp = nn.Sequential(nn.Linear(n_rules, 64), nn.GELU(), nn.Dropout(dropout))
            extra += 64
        if use_host:
            self.host_emb = nn.Embedding(N_HOST_BUCKETS, 16)
            extra += 16
        n_pool = 2 if pooling == "attn+max" else 1
        self.head = nn.Sequential(nn.Linear(hidden * n_pool + extra, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))
        if freeze_layers > 0:
            self._freeze(freeze_layers)

    def _freeze(self, n):
        """Đóng băng embedding + n lớp đầu của encoder (tăng tốc trên CPU, chống overfit khi ít nhãn)."""
        for name, p in self.enc.named_parameters():
            if "embed" in name:
                p.requires_grad = False
            for i in range(n):
                if f"layers.{i}." in name or f"layer.{i}." in name:
                    p.requires_grad = False

    def encode(self, ids, mask):
        out = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state
        m = mask.unsqueeze(-1).to(out.dtype)
        return (out * m).sum(1) / m.sum(1).clamp(min=1.0)       # mean pooling

    def forward(self, input_ids, attention_mask, win_mask, win_rule, rule_vec, host_id):
        B, K, L = input_ids.shape
        flat_ok = win_mask.reshape(-1)
        d = self.enc.config.hidden_size
        h = torch.zeros(B * K, d, device=input_ids.device)
        if flat_ok.any():
            idx = flat_ok.nonzero(as_tuple=True)[0]
            h[idx] = self.encode(input_ids.reshape(B * K, L)[idx], attention_mask.reshape(B * K, L)[idx]).to(h.dtype)
        h = h.view(B, K, d) + self.win_rule_emb(win_rule)
        z = self.proj(h)                                          # B,K,H
        neg_inf = torch.finfo(z.dtype).min
        inst = self.inst_head(z).squeeze(-1).masked_fill(~win_mask, neg_inf)      # điểm từng cửa sổ
        a = self.att_w(torch.tanh(self.att_v(z)) * torch.sigmoid(self.att_u(z))).squeeze(-1)
        a = torch.softmax(a.masked_fill(~win_mask, neg_inf), dim=1)
        parts = [(a.unsqueeze(-1) * z).sum(1)]
        if self.pooling == "attn+max":
            parts.append(z.masked_fill(~win_mask.unsqueeze(-1), neg_inf).max(1).values.clamp(min=-1e4))
        if self.use_rules:
            parts.append(self.rule_mlp(rule_vec))
        if self.use_host:
            parts.append(self.host_emb(host_id))
        logit = self.head(torch.cat(parts, -1)).squeeze(-1)
        return {"logit": logit, "inst": inst, "attn": a, "inst_max": inst.max(1).values}


def focal_bce(logits, targets, weight=None, gamma=2.0, pos_weight=1.0):
    """BCE có trọng số lớp + focal (giảm ảnh hưởng mẫu dễ). targets có thể là nhãn MỀM trong [0,1]."""
    p = torch.sigmoid(logits)
    bce = nn.functional.binary_cross_entropy_with_logits(
        logits, targets, reduction="none", pos_weight=torch.tensor(pos_weight, device=logits.device))
    pt = p * targets + (1 - p) * (1 - targets)
    loss = bce * (1 - pt).clamp(min=0).pow(gamma) if gamma > 0 else bce
    if weight is not None:
        loss = loss * weight
    return loss.mean()
