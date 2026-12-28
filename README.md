<h1 align="center">Vidya Sagar Dudekula</h1>

<p align="center">
  <b>LLM inference · GPU performance · CUDA / Triton kernels · vLLM</b><br/>
  MS CS @ Arizona State University · Platform Architect Graduate Intern @ Intel · Tempe, AZ · he/him
</p>

<p align="center">
  <a href="https://vidyasagardudekula.github.io/"><b>Website</b></a> •
  <a href="mailto:dvsagar2000@gmail.com">Email</a> •
  <a href="https://www.linkedin.com/in/dvs-2000/">LinkedIn</a> •
  <a href="https://github.com/vllm-project/vllm/pulls/VidyasagarDudekula">vLLM PRs</a> •
  <a href="https://leetcode.com/u/dvsagar2000/">LeetCode (Top 4%)</a>
</p>

---

## About me

I make LLMs run fast. I like to reason about a model from the transformer math down to memory bandwidth, then write the kernel that closes the gap.

My [website](https://vidyasagardudekula.github.io/) runs a small language model live in the page: type a few words and watch it think.

- **4 years** of industry work: LLM serving and quantization kernels at Alphastream.ai, AI search and agents at Newsweek, and now platform performance at Intel.
- **Now:** a year-long internship at Intel (May 2026 – 2027) and an MS in Computer Science at ASU (graduating June 2027).
- **Looking for:** full-time roles in LLM inference, GPU kernels and ML systems performance, starting mid-2027.
- **My machine:** an NVIDIA DGX Spark (GB10 Grace Blackwell, sm_121). I rent H100s when I need datacenter numbers.

---

## What I've built lately

### [Noona](https://github.com/VidyasagarDudekula/noona) · one GPU, many jobs

A job queue for a single Linux machine with one NVIDIA GPU. Each program says how much memory it needs and starts when there is room. Because all the work passes through one place, Noona can also answer questions about it:

- **What exactly did my vLLM server answer?** It computes a served answer again, bit for bit: 598 of 598 on an RTX 3060, an RTX 3090 and an L40 (vLLM 0.9.2).
- **Which part of the prompt caused that wrong answer?** It reruns the question with parts left out. In tests with one planted false fact, it named the right paragraph 151 of 151 times.
- **Is B really faster than A?** It runs both in pairs, in random order. A planted 10% difference came out as 10.0%.

Python, open source (MIT).

### [BotBunk](https://github.com/BotBunk/botbunk) · a bunkhouse for coding agents

A free Mac app that puts Claude, Codex and Gemini to work on your own Linux server. One agent writes, another reviews, and each task runs in its own closed sandbox (namespaces, seccomp, cgroups v2) under a Rust service. [Download for Mac](https://github.com/botbunk/botbunk/releases/latest/download/BotBunk.zip).

---

## Open source: vLLM and FlashInfer

Bugs I found and root-caused in vLLM's **b12x attention backend** (tuned for NVIDIA Blackwell), all on my DGX Spark:

| | What it does | Status |
|---|---|---|
| [vLLM #62265](https://github.com/vllm-project/vllm/pull/62265) | The documented `vllm serve --attention-backend b12x` command crashed at startup: the KV-cache block size was checked before the platform had set its preferred size. | Merged, in v0.34.0 |
| [vLLM #63012](https://github.com/vllm-project/vllm/pull/63012) | Models with a head size of 64 loaded fully, then crashed at the first step. vLLM now says so before it loads them. I traced the cause to two FlashInfer rules that contradict each other ([#6977](https://github.com/flashinfer-ai/flashinfer/issues/6977)). | Merged, in v0.34.0 |
| [vLLM #62376](https://github.com/vllm-project/vllm/pull/62376) | Lets hybrid attention + Mamba/GDN models (Qwen3.5-MoE, Qwen3-Next) run on b12x. Two users confirmed it on 35B models. | Open |
| [FlashInfer #7030](https://github.com/flashinfer-ai/flashinfer/issues/7030) | vLLM took 17 min 39 s to start because one Triton kernel was compiled again for every batch size. A one-line change cut that to 53 s. | Reported with the tested fix; the same change is now merged |

Each vLLM fix comes with a regression test that fails without it.

---

## Experience

**Platform Architect Graduate Intern · Intel Corporation** · Chandler, AZ · May 2026 – Present
- Platform latency analysis for data-center servers: breaking host latency into DMA, memory and MMIO costs using PCIe protocol traces, NUMA placement experiments and uncore counters (EMON, PCM).
- Built a trace analyzer that matches end-to-end measurements to within 0.7%, and turned a 7–8 hour manual measurement sweep into one unattended command across Intel Xeon and AMD EPYC servers.

**Data Scientist · Newsweek** · Bangalore, IN · Jul 2024 – Dec 2025
- Designed and built [Newsweek's AI search](https://search.newsweek.com/): RAG retrieval on Vertex AI + Vespa with a custom recency/relevance decay and Wikidata enrichment. Search engagement rose 63%.
- Built an LLM Text-to-SQL API that led to a 37% revenue uplift for partner doctors, a multi-agent "Insight Agent" (MCP tools, Vespa RAG) with sub-second responses on Cloud Run, and an agentic ingestion pipeline that maps 80% of new data feeds automatically.

**Member of Technical Staff (ML Engineer) · Alphastream.ai** · Bangalore, IN · Nov 2022 – Jul 2024
- Wrote custom fused CUDA attention kernels for a multi-GPU Llama-3 serving engine: 2× faster than PyTorch eager, 1.3× higher end-to-end serving throughput.
- Wrote Triton FP8/INT4 weight quantization kernels behind an automated perplexity + latency gate: weights up to 3.6× smaller, within 0.4 perplexity points of FP16.
- Made generation 23% faster with speculative decoding and paged KV-cache tuning in vLLM-based serving, profiled with Nsight Systems. Ran Llama-3 70B tensor-parallel across 4 GPUs with NCCL.

**DSA Instructor (part-time) · Coding Ninjas** · Remote · Aug 2022 – Nov 2022

---

## Projects

**LLM inference and GPU kernels**

| Project | What it is |
|---|---|
| LLM serving on a 35B MoE | Found why speculative decoding slowed vLLM down at batch 64 (extra state per request left room for only 28 of 64). Porting a published fix brought it from 226 to 406 tokens/s. |
| Models larger than memory in llama.cpp | A C++ patch that splits 8-bit weights into two 4-bit planes, drafts with one and verifies with both: 3× faster on a 3B model under a 3 GiB memory cap. |
| LLM Inference Engine (from scratch) | Paged KV cache, continuous batching and speculative decoding: 2.5× the tokens/s of static batching. Capturing the decode step in CUDA Graphs makes batch-1 decode 1.5× faster, and it reaches 77% of the DGX Spark's 273 GB/s bandwidth roofline (Nsight Compute). |
| CUDA Kernel Library + GPT-2 pretraining | Reductions, SGEMM, WMMA tensor-core GEMM and online softmax written from scratch, tuned in Nsight Compute. Fused LayerNorm+residual and softmax ops raised GPT-2 (124M) pretraining throughput by 12% at matched loss. |
| On-Device Memory Engine for LLM Agents | Long-term memory for local agents: hybrid retrieval with a custom CUDA similarity kernel for Blackwell. |
| [Value-Guided Token-Level Decoding](https://github.com/VidyasagarDudekula/Value-Guided-Token-Level-Decoding) | Critic-guided decoding: mixes the model's logits with token-level value estimates, gated by normalized entropy. Scores candidates in parallel with batched KV-cache tiling. |
| [Generative Decoding Dynamics](https://github.com/VidyasagarDudekula/Generative-Decoding-Dynamics) | A Llama-style model (GQA, RoPE) with a suite comparing deterministic and stochastic sampling. |

**Models from scratch**

| Project | What it is |
|---|---|
| PEFT for Vision Transformers | Hand-written LoRA (on the fused QKV) and bottleneck adapters on ViT-S/16. Adapters beat full fine-tuning (93.3% vs 92.4%) while training 36× fewer parameters; with 10% of the labels LoRA wins by 10 points. |
| [nanoViT](https://github.com/VidyasagarDudekula/nanoViT) | A Vision Transformer with GQA and SwiGLU, trained on Tiny ImageNet. |
| [Char-LLM](https://github.com/VidyasagarDudekula/Char-LLM) | A GPT-2-style decoder-only Transformer, built from raw tensor ops. |
| [NMT Transformer](https://github.com/VidyasagarDudekula/neural-machine-translation-transformer) | English → German encoder-decoder with a custom BPE tokenizer. |
| [NN without autograd](https://github.com/VidyasagarDudekula/nn-class-scratch) | An MLP in pure NumPy with hand-derived backprop and BatchNorm (98.2% on MNIST). |

---

## Tech

**Performance:** C/C++, CUDA, Triton, Nsight Systems / Compute, perf, Intel PCM / EMON, roofline analysis  
**ML / LLM:** PyTorch, vLLM, Hugging Face, LoRA / PEFT, quantization (FP8, INT4), speculative decoding, RAG, agents  
**Infra:** Docker, Kubernetes, FastAPI, Kafka, CI/CD, GCP (Vertex AI, GKE, Cloud Run, BigQuery)  
**Also:** Go, Java, SQL · LeetCode Top 4% (global rank 295 of 21,961 in Biweekly Contest 115)

---

<p align="center">
  Working on inference, kernels or serving? I'd like to hear about it: <a href="mailto:dvsagar2000@gmail.com">dvsagar2000@gmail.com</a>
</p>
