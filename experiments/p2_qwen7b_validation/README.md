# P2 Qwen2.5-7B Validation Scaffolding

This directory contains only public validation scaffolding for the Qwen2.5-7B L1 proof-of-concept:

- `pure_inference.py`: minimal clean inference/restart verification script.
- `eval_gsm8k.py`: GSM8K evaluation scaffold.
- `docs/experiment_summary.md`: aggregated results and known limitations.

It does NOT include:
- gradient-free local writing implementation;
- direction construction from output-layer embeddings;
- autocalibration / closed-loop correction;
- multi-path merge / hardest-path calibration;
- exact thresholds, calibration ratios, or raw experiment logs.

Those remain withheld pending patent prosecution and NDA.

Patent application: 2026111114738  
TSA timestamp: 2026-06-20 18:27:27 (UTC+8)  
License: PolyForm Noncommercial 1.0.0  
Commercial licensing contact: 327999898@qq.com
