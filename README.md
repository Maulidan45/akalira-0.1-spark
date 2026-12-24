# Akalira-0.1-Spark 8B

Akalira AI is an experimental Indonesian-first assistant for general questions, programming, arithmetic, and computer networking. The Spark 8B model uses **open-weight LoRA adapters**, not a full merged model. This GitHub repository contains the source, configuration, synthetic training data and evaluation results. Adapter weights are publicly available from the [Akalira Spark 8B model on Hugging Face](https://huggingface.co/akalira/akalira-0.1-spark); this repository does not include binary weights. Both 3-bit and 4-bit GGUF configurations use the same trained adapter. The exact base dependencies and SHA-256 digests are in model-info.json.

## Model specification
- 8,191,767,552 parameters including 1,032,192 trainable LoRA parameters.
- 64 CPU NF4 fine-tuning optimizer updates; rank 8, final six attention layers.
- 64 sampled synthetic training examples from 172 available. Synthetic data, small experiment; not a general-purpose benchmark.
- Inference: recommended Q4_K_M, 2 CPU threads, 8,192 context, q8 KV cache, no repacking. No artificial generation-token cap; EOS and available context terminate generation.
- Native base context 32,768; upstream evaluated YaRN extension to 131,072. GPU/long-context profile is provided but unverified on this hardware. 8K slot allocation and short answers tested, not full-length 8K recall.
- Training time 40.3 min; peak process RSS 5.62 GiB.

## Evaluation: actual GGUF runtime
Independent selected-runtime multiple-choice benchmark (generated answer letter, no guarantee of broad capabilities):

| Test set | Base | Adapter |
|---|---:|---:|
| new-holdout | 10/12 | 9/12 |
| coding-benchmark | 11/12 | 11/12 |
| final-benchmark | 8/12 | 9/12 |
| spark8-holdout | 5/12 | 5/12 |

Previous release Spark 4B scored 8/12 on the new Spark8 holdout, compared with 5/12 for 8B (same generated-letter protocol). Across all 48 held-out questions, both the 8B base and trained adapter scored 34/48. The 8B model is slower than 4B on these CPU prompts and is not uniformly better. NF4 validation was intentionally stopped after training because the CPU baseline evaluation was too slow; no NF4 score is claimed. Selection used the separate validation set, not these held-out results.

### CPU speed and memory (same two fixed-length prompts)
| Configuration | Generation tok/s | Peak RSS GiB | Context | Threads |
|---|---:|---:|---:|---:|
| 8b-Q4_K_M-t2 | 1.41–1.59 | 5.08 | 4,096 | 2 |
| 8b-Q3_K_M-t2 | 1.31–1.66 | 4.24 | 4,096 | 2 |
| 8b-Q4-context8k | 1.48–2.16 | 5.38 | 8,192 | 2 |
| 8b-Q4-draft | 1.11–1.44 | 5.97 | 4,096 | 2 |
| 8b-Q4-ngram | 1.39–1.56 | 5.08 | 4,096 | 2 |
| 4b-baseline | 2.81–3.21 | 2.72 | 4,096 | 2 |

The uncapped VLSM response terminated naturally after 1,029 generated tokens and passed the 10 checked network/prefix/address facts. Generated is_prime code passed 14 small-integer functional cases; floating-point square root limits extreme-size integers. Fixed-length prompts were used only for speed tests. The final 8K test peaked at 6.06 GiB RSS across the full test suite. Arithmetic returned Rp279,500 correctly. The final test has uncapped VLSM, code and arithmetic samples in benchmarks/bench-8b-final.json. Throughput depends on hardware, input and output length; a larger model is not intrinsically faster.

## Usage
Obtain the Spark 8B PEFT or GGUF adapter from [the Hugging Face model repository](https://huggingface.co/akalira/akalira-0.1-spark). For GGUF place the actual adapter under `optimized/spark-adapter.gguf` (as specified in the release). The GitHub repository does not provide those binary weights. Install requests and llama.cpp b13683 for your operating system. Run `python fetch_weights.py`, then `python spark_chat.py --server /path/to/llama-server`. See DEPLOY.md for API, Windows, GPU, and Vercel integration. For training reproduction use the supplied prepared train/eval JSONL files; prepare8.py records how they were derived from the previous-version dataset. From the extracted folder run download.py train and train8.py --steps 64 in a compatible environment. For PEFT load the pinned NF4 base and this adapter; do not load the adapter alone.

## Base model & license
Derived from Qwen3-8B (Qwen / Alibaba Cloud), via the Unsloth NF4 training base and pinned GGUF runtime quantizations. See LICENSE, LICENSE-BASE, NOTICE and model-info.json; Apache-2.0. Not trained from random initialization.

## Limitations
May provide inaccurate or incomplete answers. Small synthetic evaluation is not proof of broad intelligence or safety; verify important answers and code. GPU profiles are untested here.
