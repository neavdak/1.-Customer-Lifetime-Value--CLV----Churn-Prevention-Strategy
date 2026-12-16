"""Blackwell RTX PRO 4000 Scaled GPT Transformer Trainer.

Designed for 24 GB GDDR7 VRAM (Blackwell sm_120):
  - Flash / Memory-Efficient Scaled Dot-Product Attention (F.scaled_dot_product_attention)
  - Pre-Norm Transformer Blocks with GELU MLP (4x expansion) & Weight Tying
  - Native bfloat16 Tensor Core AMP + TF32 + Fused AdamW + Warmup Cosine LR Schedule
  - Trains on combined AI Systems + CLV domain corpus and logs tok/s, TFLOP/s & peak VRAM
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .hw_profile import OUT_DIR, ROOT_DIR, configure_blackwell_runtime

GPT_BLACKWELL_PRESETS: Dict[str, Dict[str, Any]] = {
    "blackwell_fast": {
        "label": "Blackwell Fast (~19M params, 6L/8H/512D)",
        "n_layer": 6,
        "n_head": 8,
        "n_embd": 512,
        "block_size": 128,
        "batch_size": 64,
        "steps": 180,
        "lr": 6e-4,
    },
    "blackwell_pro": {
        "label": "Blackwell Pro (~45M params, 8L/12H/768D)",
        "n_layer": 8,
        "n_head": 12,
        "n_embd": 768,
        "block_size": 192,
        "batch_size": 48,
        "steps": 220,
        "lr": 4e-4,
    },
    "blackwell_xl": {
        "label": "Blackwell XL GPT-2 Small (~85M params, 12L/12H/768D)",
        "n_layer": 12,
        "n_head": 12,
        "n_embd": 768,
        "block_size": 256,
        "batch_size": 32,
        "steps": 250,
        "lr": 3e-4,
    },
}


def load_domain_corpus() -> str:
    """Combine AI Lab corpus + studio technical documentation into a rich domain training corpus."""
    parts: List[str] = []
    candidates = [
        ROOT_DIR / "data" / "corpus.txt",
        ROOT_DIR / "README.md",
        ROOT_DIR / "RESEARCH.md",
        ROOT_DIR / "ARCHITECTURE.md",
    ]
    for path in candidates:
        if path.exists():
            try:
                parts.append(path.read_text(encoding="utf-8", errors="ignore"))
            except OSError:
                pass
    text = "\n\n".join(p.strip() for p in parts if p.strip())
    if len(text) < 2048:
        text = (text + "\n") * 20
    return text


def train_blackwell_gpt(
    preset: str = "blackwell_fast",
    steps: int = 0,
    prompts: Optional[List[str]] = None,
    max_new_tokens: int = 120,
    seed: int = 42,
    on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Train a Blackwell-scaled causal Transformer using bfloat16 Tensor Cores and Flash/SDPA."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    hw = configure_blackwell_runtime()
    device = torch.device(hw["device"])
    use_amp = hw["cuda_available"]
    amp_dtype = torch.bfloat16 if hw["precision"] == "bfloat16" else torch.float16

    cfg = dict(GPT_BLACKWELL_PRESETS.get(preset, GPT_BLACKWELL_PRESETS["blackwell_fast"]))
    if steps > 0:
        cfg["steps"] = steps

    # If running without CUDA (CPU fallback), scale gracefully so it stays fast
    if not hw["cuda_available"]:
        cfg["n_layer"] = min(cfg["n_layer"], 2)
        cfg["n_embd"] = min(cfg["n_embd"], 128)
        cfg["n_head"] = 4
        cfg["batch_size"] = min(cfg["batch_size"], 16)
        cfg["steps"] = min(cfg["steps"], 40)

    torch.manual_seed(seed)
    if hw["cuda_available"]:
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()

    corpus = load_domain_corpus()
    vocab = sorted(set(corpus))
    vocab_size = len(vocab)
    stoi = {ch: i for i, ch in enumerate(vocab)}
    itos = {i: ch for i, ch in enumerate(vocab)}
    data_ids = torch.tensor([stoi[c] for c in corpus], dtype=torch.long)

    n_split = int(len(data_ids) * 0.90)
    train_data = data_ids[:n_split].to(device)
    val_data = data_ids[n_split:].to(device)
    block_size = int(cfg["block_size"])
    if len(val_data) <= block_size + 2:
        val_data = train_data

    class CausalSelfAttention(nn.Module):
        def __init__(self, n_embd: int, n_head: int, dropout: float = 0.1) -> None:
            super().__init__()
            assert n_embd % n_head == 0
            self.n_head = n_head
            self.head_dim = n_embd // n_head
            self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
            self.proj = nn.Linear(n_embd, n_embd, bias=False)
            self.dropout = dropout

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B, T, C = x.shape
            qkv = self.qkv(x).view(B, T, 3, self.n_head, self.head_dim)
            q, k, v = qkv.unbind(dim=2)
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            out = F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True
            )
            out = out.transpose(1, 2).contiguous().view(B, T, C)
            return self.proj(out)

    class TransformerBlock(nn.Module):
        def __init__(self, n_embd: int, n_head: int, dropout: float = 0.1) -> None:
            super().__init__()
            self.ln1 = nn.LayerNorm(n_embd)
            self.attn = CausalSelfAttention(n_embd, n_head, dropout)
            self.ln2 = nn.LayerNorm(n_embd)
            self.mlp = nn.Sequential(
                nn.Linear(n_embd, 4 * n_embd, bias=False),
                nn.GELU(),
                nn.Linear(4 * n_embd, n_embd, bias=False),
                nn.Dropout(dropout),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.attn(self.ln1(x))
            x = x + self.mlp(self.ln2(x))
            return x

    class BlackwellGPT(nn.Module):
        def __init__(self, vocab_sz: int, n_embd: int, n_head: int, n_layer: int, blk: int) -> None:
            super().__init__()
            self.block_size = blk
            self.tok_emb = nn.Embedding(vocab_sz, n_embd)
            self.pos_emb = nn.Embedding(blk, n_embd)
            self.drop = nn.Dropout(0.1)
            self.blocks = nn.ModuleList([TransformerBlock(n_embd, n_head, 0.1) for _ in range(n_layer)])
            self.ln_f = nn.LayerNorm(n_embd)
            self.lm_head = nn.Linear(n_embd, vocab_sz, bias=False)
            self.lm_head.weight = self.tok_emb.weight  # weight tying

            self.apply(self._init_weights)

        def _init_weights(self, m: nn.Module) -> None:
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

        def forward(
            self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None
        ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
            B, T = idx.shape
            pos = torch.arange(0, T, device=idx.device, dtype=torch.long)
            x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
            for blk in self.blocks:
                x = blk(x)
            logits = self.lm_head(self.ln_f(x))
            loss = None
            if targets is not None:
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            return logits, loss

    model = BlackwellGPT(
        vocab_size, int(cfg["n_embd"]), int(cfg["n_head"]), int(cfg["n_layer"]), block_size
    ).to(device)
    param_count = sum(p.numel() for p in model.parameters())

    batch_size = int(cfg["batch_size"])
    total_steps = int(cfg["steps"])
    base_lr = float(cfg["lr"])
    warmup_steps = max(5, total_steps // 10)

    def get_batch(src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hi = len(src) - block_size - 1
        ix = torch.randint(0, max(1, hi), (batch_size,), device=device)
        offsets = torch.arange(block_size, device=device)
        idx = ix[:, None] + offsets[None, :]
        return src[idx], src[idx + 1]

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=base_lr, betas=(0.9, 0.95), weight_decay=0.05, fused=hw["cuda_available"]
    )

    def lr_for_step(step: int) -> float:
        if step <= warmup_steps:
            return base_lr * (step / warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    # Warmup 2 GPU steps so CUDA kernel launch doesn't distort throughput
    model.train()
    for _ in range(2):
        xb, yb = get_batch(train_data)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=hw["device"], dtype=amp_dtype, enabled=use_amp):
            _, loss = model(xb, yb)
        assert loss is not None
        loss.backward()
        optimizer.step()
    if hw["cuda_available"]:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    history: List[Dict[str, Any]] = []
    report_every = max(1, total_steps // 15)
    t0 = time.perf_counter()

    for step in range(1, total_steps + 1):
        lr_now = lr_for_step(step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        xb, yb = get_batch(train_data)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=hw["device"], dtype=amp_dtype, enabled=use_amp):
            _, loss = model(xb, yb)
        assert loss is not None
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % report_every == 0 or step == total_steps:
            if hw["cuda_available"]:
                torch.cuda.synchronize()
            elapsed_s = max(time.perf_counter() - t0, 1e-9)
            toks_so_far = step * batch_size * block_size
            tok_s = toks_so_far / elapsed_s

            model.eval()
            with torch.no_grad():
                vxb, vyb = get_batch(val_data)
                with torch.amp.autocast(device_type=hw["device"], dtype=amp_dtype, enabled=use_amp):
                    _, v_loss = model(vxb, vyb)
            model.train()

            tr_l = float(loss.item())
            va_l = float(v_loss.item()) if v_loss is not None else tr_l
            rec = {
                "step": step,
                "train_loss": round(tr_l, 4),
                "val_loss": round(va_l, 4),
                "perplexity": round(math.exp(min(va_l, 15.0)), 2),
                "tok_per_sec": round(tok_s, 1),
                "elapsed_s": round(elapsed_s, 2),
            }
            history.append(rec)
            if on_progress:
                on_progress(rec)

    if hw["cuda_available"]:
        torch.cuda.synchronize()
    train_s = max(time.perf_counter() - t0, 1e-9)
    total_tokens = total_steps * batch_size * block_size
    train_tok_s = total_tokens / train_s
    # Standard Transformer FLOPs approximation: ~6 * N_params * N_tokens
    achieved_tflops = (6.0 * param_count * total_tokens) / (train_s * 1e12)
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 2) if hw["cuda_available"] else 0.0
    )

    # Autoregressive decoding benchmark across domain prompts
    model.eval()
    eval_prompts = prompts or [
        "Neural ",
        "Customer Lifetime Value ",
        "Rust Rayon ",
    ]
    generations: List[Dict[str, Any]] = []
    t_gen0 = time.perf_counter()
    gen_tokens_total = 0
    with torch.no_grad():
        for pr in eval_prompts:
            ids = [stoi.get(c, 0) for c in pr] or [0]
            ctx = torch.tensor([ids[-block_size:]], dtype=torch.long, device=device)
            out_chars: List[str] = []
            for _ in range(max_new_tokens):
                ctx_cond = ctx[:, -block_size:]
                with torch.amp.autocast(device_type=hw["device"], dtype=amp_dtype, enabled=use_amp):
                    logits, _ = model(ctx_cond)
                next_logits = logits[:, -1, :].float() / 0.8
                top_vals, top_idx = torch.topk(next_logits, k=min(12, vocab_size))
                probs = F.softmax(top_vals, dim=-1)
                sampled = top_idx.gather(-1, torch.multinomial(probs, num_samples=1))
                tok_id = int(sampled.item())
                out_chars.append(itos.get(tok_id, ""))
                ctx = torch.cat([ctx, sampled], dim=1)
                gen_tokens_total += 1
            generations.append({"prompt": pr, "completion": "".join(out_chars)})
    if hw["cuda_available"]:
        torch.cuda.synchronize()
    infer_tok_s = gen_tokens_total / max(time.perf_counter() - t_gen0, 1e-9)

    ckpt_path = OUT_DIR / "gpt_blackwell.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": cfg,
            "vocab": vocab,
            "hardware": hw,
        },
        ckpt_path,
    )

    chart_path = OUT_DIR / "gpt_blackwell_curves.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=160)
    fig.patch.set_facecolor("#0b0f17")
    for ax in (ax1, ax2):
        ax.set_facecolor("#131a26")
        ax.tick_params(colors="#cbd5e1", labelsize=9)
        ax.xaxis.label.set_color("#e2e8f0")
        ax.yaxis.label.set_color("#e2e8f0")
        ax.title.set_color("#ffffff")
        for spine in ax.spines.values():
            spine.set_color("#26334a")

    st_x = [h["step"] for h in history]
    ax1.plot(st_x, [h["train_loss"] for h in history], label="Train Cross-Entropy", color="#38bdf8", lw=2.3)
    ax1.plot(st_x, [h["val_loss"] for h in history], label="Val Cross-Entropy", color="#f59e0b", lw=2.1, ls="--")
    ax1.set_title(f"Blackwell GPT ({param_count / 1e6:.1f}M params · {hw['precision']})")
    ax1.set_xlabel("Training Step")
    ax1.set_ylabel("Loss")
    ax1.legend(fontsize=8)

    ax2.plot(st_x, [h["tok_per_sec"] / 1000.0 for h in history], color="#10b981", lw=2.5)
    ax2.fill_between(st_x, [h["tok_per_sec"] / 1000.0 for h in history], alpha=0.18, color="#10b981")
    ax2.set_title(f"GPU Throughput: {train_tok_s / 1000.0:.1f}K tok/s ({achieved_tflops:.2f} TFLOP/s)")
    ax2.set_xlabel("Training Step")
    ax2.set_ylabel("Throughput (K tokens / sec)")

    plt.tight_layout()
    plt.savefig(chart_path, facecolor=fig.get_facecolor())
    plt.close(fig)

    report = {
        "task": "gpt_blackwell",
        "preset": preset,
        "config": cfg,
        "hardware": hw,
        "corpus_chars": len(corpus),
        "vocab_size": vocab_size,
        "param_count": param_count,
        "total_tokens": total_tokens,
        "train_seconds": round(train_s, 2),
        "train_tok_per_sec": round(train_tok_s, 1),
        "achieved_tflops": round(achieved_tflops, 2),
        "infer_tok_per_sec": round(infer_tok_s, 1),
        "peak_vram_mb": peak_vram_mb,
        "initial_loss": history[0]["train_loss"] if history else 0.0,
        "final_train_loss": history[-1]["train_loss"] if history else 0.0,
        "final_val_loss": history[-1]["val_loss"] if history else 0.0,
        "final_perplexity": history[-1]["perplexity"] if history else 0.0,
        "generations": generations,
        "checkpoint": str(ckpt_path),
        "chart": str(chart_path),
        "history": history,
    }
    report_path = OUT_DIR / "gpt_training_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
