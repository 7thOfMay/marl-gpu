"""Survey of AI models as GPU jobs: what one training or inference task needs from an A16 pGPU.

The advisor's feedback asks what the jobs of a GPU data center look like:
training tasks of different sizes, and trained models hosted for inference,
where each query needs compute and run time. This module turns published model
sizes and the A16 datasheet into the two numbers the simulator needs per job:
the share of a pGPU (SMs and memory) and the run time, plus, for inference,
the tokens served per second.

    python -m cloudsim_gym.traces.models          # prints the survey tables

Hardware (NVIDIA A16 datasheet, Feb 2022, per GPU = per pGPU of the board):
16 GB GDDR6, 200 GB/s, 17.9 TFLOPS FP16 dense, 35.9 TOPS INT8 dense, 250 W per
board of 4 GPUs, no MIG. The simulator gives a pGPU 10 SMs; a job on s SMs is
assumed to get s/10 of the bandwidth and compute and s x 1.6 GB of memory,
like a MIG slice. The A16 cannot do this in hardware (it time-slices vGPUs),
so this is the GPU-sharing model of newer cards (A100/H100 MIG), applied to
the A16 numbers.

Inference, per model (a roofline estimate, not a measurement):
    weights   = params x bytes per parameter (FP16 2, INT8 1, INT4 0.5)
    KV/token  = 2 (K and V) x layers x KV heads x head_dim x 2 bytes (FP16 cache)
    memory    = weights + batch x context x KV/token + 1 GB (runtime, activations)
    decode    = one step reads the weights and the batch's KV cache once and does
                2 x params FLOPs per sequence:
                step = max((weights + batch x avg_context x KV/token) / bandwidth,
                           2 x params x batch / compute)
                tokens/s = batch / step
    prefill   = compute-bound, 2 x params FLOPs per prompt token at 50% of peak
The precision is the widest of FP16, INT8, INT4 that fits one pGPU with a
batch of 8 sequences of 2,048 tokens.

Training, per task: 6 x params x tokens FLOPs (Kaplan et al. 2020) at 40% of
the FP16 peak; memory with Adam in mixed precision is about 16 bytes per
parameter (full fine-tuning) or 2 bytes per parameter plus the adapters (LoRA).

Architectures are from each model's config.json on Hugging Face (fetched
2026-11-24; gated Meta/Google repos read through the unsloth mirrors, whose
configs are copies). Parameter counts: Qwen and Phi-3 from their model cards;
the Llama 3.2 / 3.1, Gemma 2 and Mistral counts are the vendors' published
sizes, not re-checked here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

GB = 1e9
A16_MEM = 16 * GB
A16_BW = 200 * GB
A16_FP16 = 17.9e12
A16_INT8 = 35.9e12
A16_SMS = 10
OVERHEAD = 1 * GB
BATCH, CONTEXT = 8, 2048
PREFILL_MFU, TRAIN_MFU = 0.5, 0.4
PRECISIONS = (("FP16", 2.0), ("INT8", 1.0), ("INT4", 0.5))


@dataclass(frozen=True)
class LLM:
    name: str
    params: float      # parameters
    layers: int
    kv_heads: int
    head_dim: int
    source: str

    @property
    def kv_per_token(self) -> float:
        return 2 * self.layers * self.kv_heads * self.head_dim * 2

    def weights(self, bytes_per_param: float) -> float:
        return self.params * bytes_per_param

    def memory(self, bytes_per_param: float, batch=BATCH, context=CONTEXT) -> float:
        return self.weights(bytes_per_param) + batch * context * self.kv_per_token + OVERHEAD

    def precision(self):
        """(name, bytes) of the widest precision that fits one pGPU with the default batch, or None."""
        for name, b in PRECISIONS:
            if self.memory(b) <= A16_MEM:
                return name, b
        return None

    def decode_tokens_per_s(self, bytes_per_param: float, share: float = 1.0, batch=BATCH, context=CONTEXT):
        """Decode throughput on `share` of a pGPU (bandwidth and compute scale with the share)."""
        compute = (A16_INT8 if bytes_per_param <= 1 else A16_FP16) * share
        read = self.weights(bytes_per_param) + batch * (context / 2) * self.kv_per_token
        step = max(read / (A16_BW * share), 2 * self.params * batch / compute)
        return batch / step

    def prefill_tokens_per_s(self, share: float = 1.0):
        return A16_FP16 * share * PREFILL_MFU / (2 * self.params)


# Architectures: config.json (num_hidden_layers, num_key_value_heads, head_dim or hidden/heads)
MODELS = (
    LLM("Qwen2.5-0.5B", 0.49e9, 24, 2, 64, "hf.co/Qwen/Qwen2.5-0.5B-Instruct"),
    LLM("Llama-3.2-1B", 1.23e9, 16, 8, 64, "hf.co/unsloth/Llama-3.2-1B-Instruct (mirror of meta-llama)"),
    LLM("Qwen2.5-1.5B", 1.54e9, 28, 2, 128, "hf.co/Qwen/Qwen2.5-1.5B-Instruct"),
    LLM("Gemma-2-2B", 2.61e9, 26, 4, 256, "hf.co/unsloth/gemma-2-2b-it (mirror of google)"),
    LLM("Llama-3.2-3B", 3.21e9, 28, 8, 128, "hf.co/unsloth/Llama-3.2-3B-Instruct (mirror of meta-llama)"),
    LLM("Phi-3-mini", 3.8e9, 32, 32, 96, "hf.co/microsoft/Phi-3-mini-4k-instruct"),
    LLM("Mistral-7B-v0.3", 7.25e9, 32, 8, 128, "hf.co/mistralai/Mistral-7B-Instruct-v0.3"),
    LLM("Qwen2.5-7B", 7.61e9, 28, 4, 128, "hf.co/Qwen/Qwen2.5-7B-Instruct"),
    LLM("Llama-3.1-8B", 8.03e9, 32, 8, 128, "hf.co/unsloth/Meta-Llama-3.1-8B-Instruct (mirror of meta-llama)"),
    LLM("Qwen2.5-14B", 14.7e9, 48, 8, 128, "hf.co/Qwen/Qwen2.5-14B-Instruct"),
)


@dataclass(frozen=True)
class Profile:
    """One inference service as a simulator job: SMs and memory of its vGPU, tokens it serves per second."""
    model: str
    precision: str
    sms: int
    mem_mb: int
    tokens_per_s: float


def serving_profile(model: LLM, demand_tokens_per_s: float, utilization: float = 0.7) -> Profile:
    """The smallest slice (in SMs) that holds the model and serves `demand` tokens/s at `utilization`
    of its decode throughput. Raises if even a whole pGPU is too small."""
    prec = model.precision()
    if prec is None:
        raise ValueError(f"{model.name} does not fit one A16 pGPU")
    name, b = prec
    # memory: the weights and the KV cache of the batch; the KV cache could shrink with the slice,
    # but a slice must at least hold the weights, the overhead and one full sequence
    mem_min = model.weights(b) + OVERHEAD + CONTEXT * model.kv_per_token
    for sms in range(1, A16_SMS + 1):
        share = sms / A16_SMS
        if A16_MEM * share < mem_min:
            continue
        batch = max(1, min(BATCH, int((A16_MEM * share - model.weights(b) - OVERHEAD)
                                      // (CONTEXT * model.kv_per_token))))
        if model.decode_tokens_per_s(b, share, batch) * utilization >= demand_tokens_per_s or sms == A16_SMS:
            served = min(demand_tokens_per_s, model.decode_tokens_per_s(b, share, batch) * utilization)
            return Profile(model.name, name, sms, int(math.ceil(A16_MEM * share / 2 ** 20)), served)
    raise AssertionError("unreachable")


@dataclass(frozen=True)
class TrainingTask:
    name: str
    params: float
    tokens: float       # training tokens (or samples x tokens per sample)
    method: str         # "full" (Adam, 16 B/param) or "lora" (frozen FP16 base + adapters)
    note: str

    def memory(self) -> float:
        per_param = 16 if self.method == "full" else 2
        return self.params * per_param + 2 * GB  # + activations and runtime, a rough 2 GB

    def gpus(self) -> int:
        """pGPUs needed to hold the training state (data/ZeRO-style sharding), a power of two."""
        n = max(1, math.ceil(self.memory() / A16_MEM))
        return 1 << (n - 1).bit_length()

    def gpu_hours(self) -> float:
        return 6 * self.params * self.tokens / (A16_FP16 * TRAIN_MFU) / 3600


TRAINING = (
    TrainingTask("BERT-base fine-tune", 0.11e9, 100e6, "full", "GLUE-size task, ~3 epochs of 128-token samples"),
    TrainingTask("GPT-2 small pre-train", 0.124e9, 2e9, "full", "a short pre-training run (nanoGPT-scale)"),
    TrainingTask("Qwen2.5-0.5B full fine-tune", 0.49e9, 200e6, "full", "instruction tuning"),
    TrainingTask("Llama-3.2-1B LoRA", 1.23e9, 100e6, "lora", "adapter tuning, base frozen in FP16"),
    TrainingTask("Llama-3.2-3B LoRA", 3.21e9, 100e6, "lora", "adapter tuning, base frozen in FP16"),
    TrainingTask("Llama-3.1-8B full fine-tune", 8.03e9, 100e6, "full", "needs sharding over many pGPUs"),
)


def print_tables():
    print("Inference on one NVIDIA A16 pGPU (16 GB, 200 GB/s, 17.9 TFLOPS FP16), batch 8 x 2,048 tokens")
    print(f"{'model':16s}{'params':>8s}{'KV/tok':>9s}{'prec':>6s}{'weights':>9s}{'memory':>8s}"
          f"{'decode tok/s':>13s}{'1-seq tok/s':>12s}{'prefill tok/s':>14s}")
    for m in MODELS:
        prec = m.precision()
        if prec is None:
            print(f"{m.name:16s}{m.params / 1e9:7.2f}B  does not fit one pGPU even in INT4")
            continue
        name, b = prec
        print(f"{m.name:16s}{m.params / 1e9:7.2f}B{m.kv_per_token / 1024:7.0f}KB{name:>6s}"
              f"{m.weights(b) / GB:8.1f}G{m.memory(b) / GB:7.1f}G{m.decode_tokens_per_s(b):13.0f}"
              f"{m.decode_tokens_per_s(b, batch=1):12.0f}{m.prefill_tokens_per_s():14.0f}")
    print("\nSmallest slice that serves a given demand at 70% of its decode throughput (SMs of 10)")
    demands = (5, 20, 50, 100, 200)
    print(f"{'model':16s}" + "".join(f"{d:>6d}/s" for d in demands))
    for m in MODELS:
        if m.precision() is None:
            continue
        print(f"{m.name:16s}" + "".join(f"{serving_profile(m, d).sms:>8d}" for d in demands))
    print("\nTraining tasks on A16 pGPUs (6 x params x tokens FLOPs at 40% of FP16 peak)")
    print(f"{'task':30s}{'params':>8s}{'tokens':>8s}{'memory':>8s}{'pGPUs':>6s}{'GPU-h':>8s}{'hours':>7s}  note")
    for t in TRAINING:
        g = t.gpus()
        print(f"{t.name:30s}{t.params / 1e9:7.2f}B{t.tokens / 1e9:7.2f}B{t.memory() / GB:7.0f}G{g:6d}"
              f"{t.gpu_hours():8.1f}{t.gpu_hours() / g:7.1f}  {t.note}")


if __name__ == "__main__":
    print_tables()
