# Nguồn tham khảo (đã kiểm chứng khi tìm kiếm ngày 20/11/2026)

## Bài báo cùng dạng bài toán "regex bắt ứng viên → phân loại thật/giả"
1. S. K. Basak, L. Neil, B. Reaves, L. Williams, "SecretBench: A Dataset of Software Secrets," MSR 2023. https://arxiv.org/abs/2303.06729
2. M. N. Rahman, S. Ahmed, Z. Wahab, S M Sohan, R. Shahriyar, "Secret Breach Detection in Source Code with Large Language Models," ESEM 2025, pp. 207–217, doi:10.1109/ESEM64174.2025.00021. https://arxiv.org/abs/2504.18784 — code: https://doi.org/10.5281/zenodo.15273217 (fine-tune LLaMA-3.1-8B: F1 0,985)
3. Z. Wahab, S. Ahmed et al., "Secret Leak Detection in Software Issue Reports using LLMs: A Comprehensive Evaluation," arXiv 2410.23657 — dữ liệu + code: https://doi.org/10.5281/zenodo.17430335 (CodeBERT F1 92,7%)
4. Saha et al., "Secrets in Source Code: Reducing False Positives using Machine Learning," COMSNETS 2020, doi:10.1109/COMSNETS48256.2020.9027350 (nền tảng của CredSweeper: BiLSTM + đặc trưng thủ công)
5. Samsung CredSweeper — kiến trúc ML: https://credsweeper.readthedocs.io/en/latest/overall_architecture.html
6. SAP Credential Digger + password model: https://huggingface.co/SAP/password-model

## Phương pháp deep learning dùng trong HybridMIL
7. M. Ilse, J. Tomczak, M. Welling, "Attention-based Deep Multiple Instance Learning," ICML 2018. (gated attention MIL)
8. S. Gururangan et al., "Don't Stop Pretraining: Adapt Language Models to Domains and Tasks," ACL 2020. (DAPT)
9. T.-Y. Lin et al., "Focal Loss for Dense Object Detection," ICCV 2017. (focal loss cho dữ liệu lệch lớp)
10. B. Warner et al., "Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder…" (ModernBERT), arXiv 2412.13663, 2024.
11. "mmBERT: A Modern Multilingual Encoder with Annealed Language Learning," arXiv 2509.06888, 2025. https://huggingface.co/jhu-clsp/mmBERT-small
12. Ettin encoders (cặp encoder/decoder công thức ModernBERT, JHU CLSP), 2025. https://huggingface.co/jhu-clsp/ettin-encoder-32m
13. Cisco AI, "SecureBERT 2.0: Advanced Language Model for Cybersecurity Intelligence," arXiv 2510.00240. https://github.com/cisco-ai-defense/securebert2
14. C. Northcutt, L. Jiang, I. Chuang, "Confident Learning: Estimating Uncertainty in Dataset Labels," JAIR 2021. (xử lý nhãn nhiễu từ LLM)
15. LaFiCMIL (arXiv 2308.01413) — MIL cho văn bản dài; SlimDoc (Springer 2025) — nhãn LLM → fine-tune → chưng cất model nhỏ.

## DLP / SOC (bối cảnh)
16. B. A. Alahmadi, L. Axon, I. Martinovic, "99% false positives: A qualitative study of SOC analysts' perspectives on security alarms," USENIX Security 2022.
17. Microsoft, "AI-Driven Guided Response for Security Operation Centers with Microsoft Copilot for Security" (GUIDE dataset), arXiv 2407.09017.
18. M. Hart, P. Manadhata, R. Johnson, "Text Classification for Data Loss Prevention," PETS 2011.
19. Tài liệu vendor về giảm FP DLP bằng ML: Palo Alto Enterprise DLP ("Reduce False Positive Detections"), Skyhigh "ML-driven Potential False Positives", Cloudflare "AI context analysis".
20. A. Maatouk et al., "Tele-LLMs: A Series of Specialized Large Language Models for Telecommunications," arXiv 2409.05314.

## Dataset / model (link trực tiếp) — xem `02_DANH_MUC_DATASET.md`, `03_DANH_MUC_MODEL.md`, và `data/MANIFEST_TAI_VE.json` (nguồn, license, kích thước từng mục đã tải)
