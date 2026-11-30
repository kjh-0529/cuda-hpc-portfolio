# CUDA & HPC Portfolio

Hands-on GPU performance engineering: CUDA kernel optimization measured against vendor libraries, LLM-relevant kernels exposed to PyTorch, and multi-GPU distributed training.

Each project starts from a simple, correct baseline and improves it one step at a time. Every step is verified against a reference, timed, and profiled with Nsight Compute or Nsight Systems, and the README for each project explains what changed and why it got faster.

## Projects

| # | Project | What it shows | Baseline | Status |
|---|---|---|---|---|
| 1 | [SGEMM optimization](01-sgemm/) | Memory hierarchy, tiling, register blocking, profiling | cuBLAS | Done (profiling pending) |
| 2 | [LLM kernels: Softmax & LayerNorm](02-llm-kernels/) | Warp-level reductions, kernel fusion, PyTorch C++/CUDA extension | Memory copy, PyTorch | Done |
| 3 | [Distributed training with PyTorch DDP](03-ddp-training/) | Multi-GPU training, NCCL communication, mixed precision, scaling analysis | 1 GPU | Done |
| 4 | [Memory bandwidth benchmarking](04-memory-bandwidth/) | STREAM-style kernels on GPU (and CPU): block size, device / managed / host memory, % of theoretical peak | Theoretical peak, cudaMemcpy | Done |
| 5 | [RAG with citations](05-rag-citations/) | Retrieval-augmented QA that cites its sources and abstains when unsure, scored against SQuAD v2 gold paragraphs: recall@k, citation precision, abstention; CPU vs GPU embedding | Plain RAG prompt | Code ready, GPU runs pending |

## Results summary

Filled in as each project is benchmarked. All numbers list the GPU, CUDA version and problem size so they can be reproduced.

| Project | Best result | GPU |
|---|---|---|
| SGEMM (2048³, FP32) | ~90% of cuBLAS (6 steps; 59x over naive) | Tesla T4, CUDA 13.0 |
| Softmax (FP32) | 98–102% of copy bandwidth for rows up to 8192 columns; 64% for 32768 (6–8x over naive) | Tesla T4, CUDA 13.0 |
| LayerNorm (FP32) | 97–101% of copy bandwidth for rows up to 8192 columns; 63% for 32768 | Tesla T4, CUDA 13.0 |
| As PyTorch ops | LayerNorm 1.4–1.5x faster than `F.layer_norm` (256 / 4096 / 8192 cols); softmax 0.95–1.18x of `torch.softmax` | Tesla T4, PyTorch 2.11 |
| Memory bandwidth (GPU) | Hand-written kernels reach 76–85% of the 320 GB/s peak (copy 244, triad 255, read-only dot 271 GB/s), above `cudaMemcpy` (232); managed memory first touch 60x slower; PCIe about 12 GB/s per direction | Tesla T4 |
| Memory bandwidth (CPU) | 2-core VM: 13 GB/s per core, 25 GB/s on 2 cores; compiler flags beyond `-O2` and hyper-threads add almost nothing; 3 threads on 2 cores are slower than 2 | Kaggle VM (Xeon, 2 cores / 4 vCPUs) |
| DDP training (small GPT) | FP16 4.0x faster than FP32; 2 GPUs at 93% scaling efficiency, ~100% with `no_sync()` accumulation; same convergence as 1 GPU | 2x Tesla T4, PyTorch 2.11 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="01-sgemm/results/sgemm_steps_dark.png">
  <img alt="Percent of cuBLAS reached by each SGEMM optimization step on a Tesla T4: 1.5%, 14%, 22%, 81%, 90%, 89%" src="01-sgemm/results/sgemm_steps.png">
</picture>

<p>
  <a href="02-llm-kernels/"><img width="49%" alt="Softmax bandwidth per optimization step at 4096×4096 on a Tesla T4: 16%, 72%, 73%, 78%, 100% of copy" src="02-llm-kernels/results/softmax_steps.png"></a>
  <a href="03-ddp-training/"><img width="49%" alt="Training throughput on Tesla T4: 27k tokens/s FP32, 108k FP16, 201k on 2 GPUs, 216k on 2 GPUs with no_sync()" src="03-ddp-training/results/ddp_throughput.png"></a>
  <a href="04-memory-bandwidth/"><img width="49%" alt="GPU bandwidth on a Tesla T4 against the 320 GB/s peak: cudaMemcpy 232, copy 244, scale 244, add 254, triad 255, dot 271 GB/s" src="04-memory-bandwidth/results/gpu_bandwidth.png"></a>
</p>

## Build

Requires the CUDA Toolkit (12.x or newer), CMake 3.24+, and an NVIDIA GPU.

```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build -j
./build/01-sgemm/sgemm_bench
./build/02-llm-kernels/softmax/softmax_bench
./build/02-llm-kernels/layernorm/layernorm_bench
./build/04-memory-bandwidth/gpu_stream
```

Without `-DCMAKE_CUDA_ARCHITECTURES`, the build targets T4, A100, RTX 30xx and RTX 40xx (sm_75, 80, 86, 89).

## Repository layout

```text
common/          error checks, GPU timer, result verification
01-sgemm/        SGEMM kernels, benchmark, results
02-llm-kernels/  Softmax / LayerNorm kernels and PyTorch extension
03-ddp-training/ small GPT trained on 1 and 2 GPUs with PyTorch DDP
05-rag-citations/ RAG pipeline with citations, scored against SQuAD v2
```

## How this was built

This portfolio was developed with [Claude Code](https://claude.com/claude-code), an AI coding assistant, used as a pair programmer. Claude wrote most of the code and first drafts of the documentation; commits show it as author or co-author.

My part:

- **Direction.** I chose what to build and made the calls along the way, for example which projects to keep or replace, which dataset and model size to use, and when a result was good enough to merge.
- **Every measurement.** I ran all GPU benchmarks, training runs and evaluations myself on Kaggle (Tesla T4) and reported the raw output. No number in these READMEs was estimated or filled in; each one comes from a run I executed, and the measured values are committed next to the results as CSV or JSON summaries.
- **Review and domain knowledge.** I read the analyses, questioned results that looked wrong, and bring three years of HPC user support on a national supercomputer to what the projects measure and why.

Before measuring, each step wrote down a prediction; when a result disagreed, the README says so and explains why.

## About me

HPC and GPU computing engineer. For the past three years I have supported researchers on a national supercomputer in South Korea, parallelizing and optimizing their codes with CUDA, MPI and OpenMP. All code here was written for this portfolio; none of it comes from my employer's projects.
