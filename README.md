<h1 align="center">Vidya Sagar Dudekula</h1>

<p align="center">
  <b>LLM inference · GPU performance · CUDA / Triton kernels · vLLM</b><br/>
  MS CS @ Arizona State University · Platform Architect Graduate Intern @ Intel · Tempe, AZ · he/him
</p>

<p align="center">
  <a href="mailto:dvsagar2000@gmail.com">Email</a> •
  <a href="https://www.linkedin.com/in/dvs-2000/">LinkedIn</a> •
  <a href="https://github.com/vllm-project/vllm/pulls/VidyasagarDudekula">vLLM PRs</a> •
  <a href="https://leetcode.com/u/dvsagar2000/">LeetCode (Top 4%)</a>
</p>

---

## About me

I make LLMs run fast. I like to reason about a model from the transformer math down to memory bandwidth, then write the kernel that closes the gap.

- **4 years** of industry work: LLM serving and quantization kernels at Alphastream.ai, AI search and agents at Newsweek, and now platform performance at Intel.
- **Now:** a year-long internship at Intel (May 2026 – 2027) and an MS in Computer Science at ASU (graduating June 2027).
- **Looking for:** full-time roles in LLM inference, GPU kernels and ML systems performance, starting mid-2027.
- **My machine:** an NVIDIA DGX Spark (GB10 Grace Blackwell, sm_121). I rent H100s when I need datacenter numbers.

---

## Open source: vLLM

I found and fixed two startup bugs in vLLM's **b12x attention backend** (tuned for NVIDIA Blackwell), and validated both on my DGX Spark:

| PR | What it fixes |
|---|---|
| [#62265](https://github.com/vllm-project/vllm/pull/62265) | The documented `vllm serve --attention-backend b12x` command crashed at startup. The KV-cache block size was checked before the platform had set its preferred size (an init-order bug across the executor, platform and backend layers). |
| [#62376](https://github.com/vllm-project/vllm/pull/62376) | Hybrid attention + Mamba/GDN models (Qwen3.5-MoE, Qwen3-Next) could not run on b12x. Another user hit this in production; I fixed it the same day by letting vLLM's existing KV-block split apply, with no kernel changes. |

Each fix has a regression test that fails on `main` and passes with the fix. Greedy outputs match the FLASH_ATTN backend token for token, including on a 13k-token prompt.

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
