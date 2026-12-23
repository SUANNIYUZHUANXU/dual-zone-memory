# P0 Early Proof-of-Concept (GPT-2 124M)

This directory contains an early P0 experiment on GPT-2 (124M).

- Model: GPT-2 124M
- Target: layer 6 `mlp.c_fc` weight
- Method: scalar Hebbian-style local update, Top-K=10, eta=1e-5
- Evidence: sparse column-wise weight modification, weight-diff distribution figure

This is NOT the final Qwen2.5-7B L1/L2 mechanism. It does not include direction construction, autocalibration, closed-loop correction, multi-path merge, or triple-lock safety implementation.

Patent application: 2026111114738  
TSA timestamp: 2026-06-20 18:27:27 (UTC+8)  
License: PolyForm Noncommercial 1.0.0  
Commercial licensing contact: 327999898@qq.com
