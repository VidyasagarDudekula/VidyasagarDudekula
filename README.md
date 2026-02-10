<!--
Profile README for: VidyasagarDudekula
Tip: Create a repo named exactly "VidyasagarDudekula" and put this as README.md
-->

<h1 align="center">Vidya Sagar Dudekula</h1>

<p align="center">
  <b>LLM Inference & Systems Optimization • CUDA/Triton • vLLM • Distributed Serving</b><br/>
  Tempe, AZ • he/him
</p>

<p align="center">
  <a href="mailto:vdudekul@asu.edu">Email</a> •
  <a href="https://www.linkedin.com/in/dvs-2000/">LinkedIn</a> •
  <a href="https://github.com/VidyasagarDudekula">GitHub</a> •
  <a href="https://leetcode.com/u/dvsagar2000/">LeetCode (Top 4%)</a>
</p>

---

## What I do
I build **fast, cost-efficient LLM inference systems** — from **kernel-level optimizations** (CUDA/Triton) to **serving stacks** (vLLM-style KV-cache, batching, distributed inference) and **decoding algorithms** (speculative decoding, value-guided decoding).

**Target roles:** LLM Inference Engineer / Performance Engineer / Systems ML Engineer  
**What I enjoy:** profiling → bottleneck hunting → kernel fusion → throughput/latency wins

---

## Inference Engineering Focus
- **Attention & KV-cache**: paged KV-cache, memory bandwidth reduction, throughput scaling
- **Quantization**: INT8 / FP8 / 4-bit (LoRA-friendly), accuracy-aware compression
- **Decoding**: speculative decoding, guided decoding, efficient candidate scoring
- **Serving**: batching, multi-GPU parallelism, production-minded latency SLOs
- **Profiling**: Nsight Systems, GPU traces, end-to-end latency breakdowns

---

## Experience Highlights
**Member of Technical Staff – ML Engineer @ Alphastream.ai (Nov 2022 – Jul 2024)**  
- Built **distributed inference** across multi-GPU clusters (PyTorch DDP), with **custom CUDA kernels** for fused ops  
- Wrote **Triton kernels** for **4-bit LoRA / FP8 quantization** to reduce memory bandwidth pressure in Llama-family inference  
- Improved generation speed via **speculative decoding** and **paged KV-cache** optimizations; profiled with **Nsight Systems**

**Data Scientist @ Newsweek (Jul 2024 – Aug 2025)**  
- Architected a **RAG-powered search** system (Vertex AI + Vespa) and improved ranking relevance with recency-aware logic  
- Performed **LLM weight quantization** (FP16 → INT8) to reduce bandwidth bottlenecks while maintaining quality

**MS CS @ Arizona State University (Aug 2025 – Jun 2027)** 

---

## Featured Projects (LLM / Inference / Optimization)
- **🔹 Value-Guided Token-Level Decoding**  
  Critic-guided decoding that mixes actor logits with token-level value estimates + efficient KV-cache tiling for candidate scoring  
  Repo: https://github.com/VidyasagarDudekula/Value-Guided-Token-Level-Decoding

- **🔹 Generative Decoding Dynamics**  
  Framework to analyze LLM behavior + decoding dynamics (GQA, RoPE, deterministic comparisons)  
  Repo: https://github.com/VidyasagarDudekula/Generative-Decoding-Dynamics

- **🔹 nanoViT**  
  Minimal ViT from scratch with modern components (e.g., GQA, SwiGLU) + clean training pipeline  
  Repo: https://github.com/VidyasagarDudekula/nanoViT

- **🔹 Char-LLM**  
  Decoder-only Transformer built from scratch to deeply understand core architecture + training loop details  
  Repo: https://github.com/VidyasagarDudekula/Char-LLM

---

## Tech I use
**Systems/Perf:** C++/CUDA, Triton, profiling (Nsight), kernel fusion, memory optimization  
**ML/LLM:** PyTorch, vLLM, Transformers/HF, LoRA, quantization, RAG  
**Infra:** Docker, Kubernetes, CI/CD, GCP (Vertex AI, GKE, Cloud Run), FastAPI

---

## What I’m looking for
I’m interested in teams shipping **high-throughput LLM inference** (serving, kernels, quantization, decoding) — especially where latency/cost matters at scale.

If you’re working on:
- **KV-cache + attention efficiency**
- **quantization toolchains**
- **Triton/CUDA kernels**
- **vLLM / paged attention / batching**
- **speculative decoding & next-token latency**

…let’s talk: **vdudekul@asu.edu**

---


<p align="center">
  <img src="https://github-readme-stats.vercel.app/api?username=VidyasagarDudekula&show_icons=true" />
</p>

