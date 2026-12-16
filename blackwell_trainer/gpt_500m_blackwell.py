"""500M-Parameter GPT Transformer Trainer & Inference CLI for NVIDIA RTX PRO 4000 Blackwell (24 GB VRAM).

Architecture (Exact 500,825,600 Parameters / 500.83M):
  - Layers:       25 Pre-Norm Transformer Blocks
  - Hidden Dim:   1280 (16 heads x 80 head_dim, Flash/SDPA Causal Attention)
  - MLP Dim:      5120 (4x GELU FFN)
  - Vocab Size:   6144 (Tensor-Core-aligned; UTF-8 byte tokens 0..255, weight-tied)
  - Context Len:  512 default (max 1024 positional embeddings)

Blackwell 24 GB GDDR7 Optimizations:
  - Native bfloat16 Tensor Core AMP + TF32
  - Per-block Gradient Checkpointing (cuts activation VRAM by ~70%)
  - Gradient Accumulation (micro_batch=8 x accum=4 x seq=512 = 16,384 tokens/step)
  - Fused CUDA AdamW + Warmup Cosine LR Decay + Periodic & Best-Val bfloat16 Checkpointing
  - High-DPI Training/Validation Loss & Throughput Chart + Live Inference/Chat helper
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from blackwell_trainer.build_domain_corpus import OUT_CORPUS, build_project_domain_corpus  # noqa: E402
from blackwell_trainer.hw_profile import OUT_DIR, configure_blackwell_runtime  # noqa: E402

MODEL_500M_CONFIG: Dict[str, Any] = {
    "n_layer": 25,
    "n_head": 16,
    "n_embd": 1280,
    "vocab_size": 6144,
    "max_seq_len": 1024,
    "dropout": 0.1,
}


class CausalSelfAttention500M(nn.Module):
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


class TransformerBlock500M(nn.Module):
    def __init__(self, n_embd: int, n_head: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention500M(n_embd, n_head, dropout)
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


class BlackwellGPT500M(nn.Module):
    """500.83M-Parameter Causal Language Model with Gradient Checkpointing & Weight Tying."""

    def __init__(
        self,
        vocab_size: int = 6144,
        n_embd: int = 1280,
        n_head: int = 16,
        n_layer: int = 25,
        max_seq_len: int = 1024,
        dropout: float = 0.1,
        use_checkpointing: bool = True,
    ) -> None:
        super().__init__()
        self.max_seq_len = max_seq_len
        self.use_checkpointing = use_checkpointing
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(max_seq_len, n_embd)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock500M(n_embd, n_head, dropout) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # Weight tying

        self.apply(self._init_weights)
        residual_std = 0.02 / math.sqrt(2.0 * n_layer)
        for blk in self.blocks:
            nn.init.normal_(blk.attn.proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(blk.mlp[2].weight, mean=0.0, std=residual_std)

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
            if self.use_checkpointing and self.training:
                x = checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


def encode_utf8_bytes(text: str) -> torch.Tensor:
    return torch.tensor(list(text.encode("utf-8")), dtype=torch.long)


def decode_utf8_bytes(token_ids: List[int]) -> str:
    clipped = bytes([t for t in token_ids if 0 <= t < 256])
    return clipped.decode("utf-8", errors="ignore")


@torch.no_grad()
def generate_from_500m(
    model: BlackwellGPT500M,
    prompt: str,
    max_new_tokens: int = 180,
    temperature: float = 0.75,
    top_k: int = 32,
    device: Optional[torch.device] = None,
    use_amp: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> tuple[str, float]:
    model.eval()
    dev = device or next(model.parameters()).device
    ids = list(prompt.encode("utf-8")) or [32]
    ctx = torch.tensor([ids[-model.max_seq_len :]], dtype=torch.long, device=dev)
    out_ids: List[int] = []
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(max_new_tokens):
        ctx_cond = ctx[:, -model.max_seq_len :]
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp and dev.type == "cuda"):
            logits, _ = model(ctx_cond)
        # Restrict sampling to valid UTF-8 byte range 0..255
        next_logits = logits[:, -1, :256].float() / max(temperature, 1e-4)
        top_vals, top_idx = torch.topk(next_logits, k=min(top_k, 256))
        probs = F.softmax(top_vals, dim=-1)
        sampled = top_idx.gather(-1, torch.multinomial(probs, num_samples=1))
        tok = int(sampled.item())
        out_ids.append(tok)
        ctx = torch.cat([ctx, sampled], dim=1)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    tok_s = max_new_tokens / max(time.perf_counter() - t0, 1e-9)
    return decode_utf8_bytes(out_ids), tok_s


def _save_bf16_checkpoint(
    model: BlackwellGPT500M,
    ckpt_path: Path,
    param_count: int,
    hw: Dict[str, Any],
    step: int,
    val_loss: float,
) -> float:
    bf16_state = {k: v.detach().to(torch.bfloat16).cpu() for k, v in model.state_dict().items()}
    tmp_path = ckpt_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "model_state_dict": bf16_state,
            "config": MODEL_500M_CONFIG,
            "param_count": param_count,
            "step": step,
            "val_loss": round(val_loss, 4),
            "tokenizer": "utf8_bytes_0_255",
            "hardware": hw,
        },
        tmp_path,
    )
    tmp_path.replace(ckpt_path)
    return round(ckpt_path.stat().st_size / (1024.0 ** 2), 1)


def _save_curves_chart(history: List[Dict[str, Any]], param_count: int, avg_tok_s: float, tflops: float) -> Path:
    chart_path = OUT_DIR / "gpt_500m_curves.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)
    fig.patch.set_facecolor("#0b0f17")
    for ax in (ax1, ax2):
        ax.set_facecolor("#131a26")
        ax.tick_params(colors="#cbd5e1", labelsize=9)
        ax.xaxis.label.set_color("#e2e8f0")
        ax.yaxis.label.set_color("#e2e8f0")
        ax.title.set_color("#ffffff")
        for spine in ax.spines.values():
            spine.set_color("#26334a")

    sx = [h["step"] for h in history]
    ax1.plot(sx, [h["loss"] for h in history], label="Train Loss", color="#38bdf8", lw=2.2)
    if all("val_loss" in h for h in history):
        ax1.plot(sx, [h["val_loss"] for h in history], label="Val Loss", color="#f59e0b", lw=2.0, ls="--")
    ax1.set_title(f"500.8M Blackwell GPT Domain Training ({param_count / 1e6:.2f}M params)")
    ax1.set_xlabel("Optimizer Step")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.legend(fontsize=8)

    ax2.plot(sx, [h["tok_per_sec"] / 1000.0 for h in history], color="#10b981", lw=2.4)
    ax2.fill_between(sx, [h["tok_per_sec"] / 1000.0 for h in history], alpha=0.18, color="#10b981")
    ax2.set_title(f"RTX PRO 4000 Throughput: {avg_tok_s:,.0f} tok/s ({tflops:.1f} TFLOP/s)")
    ax2.set_xlabel("Optimizer Step")
    ax2.set_ylabel("Throughput (K tokens / sec)")

    plt.tight_layout()
    plt.savefig(chart_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return chart_path


def train_gpt_500m(
    corpus_path: Optional[str] = None,
    steps: int = 1000,
    seq_len: int = 512,
    micro_batch: int = 8,
    grad_accum: int = 4,
    lr: float = 2.5e-4,
    save_every: int = 250,
    save_checkpoint: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train the 500.83M-parameter Transformer on NVIDIA RTX PRO 4000 Blackwell (24 GB VRAM)."""
    hw = configure_blackwell_runtime()
    device = torch.device(hw["device"])
    use_amp = hw["cuda_available"]
    amp_dtype = torch.bfloat16 if hw["precision"] == "bfloat16" else torch.float16

    torch.manual_seed(seed)
    if hw["cuda_available"]:
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()

    if corpus_path and Path(corpus_path).exists():
        c_path = Path(corpus_path)
        text = c_path.read_text(encoding="utf-8", errors="ignore")
    else:
        c_path, n_docs, n_bytes = build_project_domain_corpus(OUT_CORPUS)
        text = c_path.read_text(encoding="utf-8", errors="ignore")
        print(f"[Corpus] Built {c_path.name}: {n_docs} project docs ({n_bytes:,} bytes)")

    all_ids = encode_utf8_bytes(text)
    if len(all_ids) < seq_len * 8:
        reps = math.ceil((seq_len * 16) / max(len(all_ids), 1))
        all_ids = all_ids.repeat(reps)

    n_split = int(len(all_ids) * 0.90)
    train_ids = all_ids[:n_split].to(device)
    val_ids = all_ids[n_split:].to(device)
    if len(val_ids) <= seq_len + 2:
        val_ids = train_ids

    model = BlackwellGPT500M(
        vocab_size=MODEL_500M_CONFIG["vocab_size"],
        n_embd=MODEL_500M_CONFIG["n_embd"],
        n_head=MODEL_500M_CONFIG["n_head"],
        n_layer=MODEL_500M_CONFIG["n_layer"],
        max_seq_len=MODEL_500M_CONFIG["max_seq_len"],
        dropout=MODEL_500M_CONFIG["dropout"],
        use_checkpointing=True,
    ).to(device)

    param_count = sum(p.numel() for p in model.parameters())
    tokens_per_step = micro_batch * grad_accum * seq_len

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        betas=(0.9, 0.95),
        weight_decay=0.1,
        fused=hw["cuda_available"],
    )

    warmup_steps = max(10, min(50, steps // 10))

    def lr_for_step(st: int) -> float:
        if st <= warmup_steps:
            return lr * (st / warmup_steps)
        prog = (st - warmup_steps) / max(1, steps - warmup_steps)
        return lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    def get_batch(src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hi = len(src) - seq_len - 1
        ix = torch.randint(0, max(1, hi), (micro_batch,), device=device)
        offsets = torch.arange(seq_len, device=device)
        idx = ix[:, None] + offsets[None, :]
        return src[idx], src[idx + 1]

    @torch.no_grad()
    def eval_val_loss(n_batches: int = 4) -> float:
        model.eval()
        losses = []
        for _ in range(n_batches):
            vxb, vyb = get_batch(val_ids)
            with torch.amp.autocast(device_type=hw["device"], dtype=amp_dtype, enabled=use_amp):
                _, vl = model(vxb, vyb)
            if vl is not None:
                losses.append(float(vl.item()))
        model.train()
        return sum(losses) / max(len(losses), 1)

    print(
        f"[500M Blackwell Domain Trainer] Device={hw['device_name']} ({hw['precision']}) | "
        f"Params={param_count:,} ({param_count / 1e6:.2f}M) | "
        f"Corpus={len(all_ids):,} bytes (90/10 split) | "
        f"Tokens/Step={tokens_per_step:,} (micro={micro_batch} x accum={grad_accum} x seq={seq_len})",
        flush=True,
    )

    # Warmup 1 step for CUDA kernel cache & memory allocator
    model.train()
    optimizer.zero_grad(set_to_none=True)
    xb, yb = get_batch(train_ids)
    with torch.amp.autocast(device_type=hw["device"], dtype=amp_dtype, enabled=use_amp):
        _, w_loss = model(xb, yb)
    assert w_loss is not None
    w_loss.backward()
    optimizer.step()
    if hw["cuda_available"]:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    ckpt_path = OUT_DIR / "gpt_500m_blackwell_bf16.pt"
    report_path = OUT_DIR / "gpt_500m_report.json"

    history: List[Dict[str, Any]] = []
    report_every = max(1, min(25, steps // 20))
    best_val = float("inf")
    ckpt_size_mb = 0.0
    t0 = time.perf_counter()

    def write_live_report(status: str, step_done: int, gens: Optional[List[Dict[str, Any]]] = None, chart_p: Optional[Path] = None) -> Dict[str, Any]:
        elapsed = max(time.perf_counter() - t0, 1e-9)
        tot_toks = step_done * tokens_per_step
        avg_tps = tot_toks / elapsed
        tflops = (8.0 * param_count * tot_toks) / (elapsed * 1e12)
        vram_gb = (
            round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 2) if hw["cuda_available"] else 0.0
        )
        rep = {
            "task": "gpt_500m_blackwell",
            "status": status,
            "hardware": hw,
            "config": MODEL_500M_CONFIG,
            "corpus_path": str(c_path),
            "corpus_bytes": int(len(all_ids)),
            "param_count": param_count,
            "step_done": step_done,
            "steps_total": steps,
            "tokens_per_step": tokens_per_step,
            "total_tokens": tot_toks,
            "train_seconds": round(elapsed, 2),
            "avg_tok_per_sec": round(avg_tps, 1),
            "achieved_tflops": round(tflops, 2),
            "peak_vram_gb": vram_gb,
            "initial_loss": history[0]["loss"] if history else 0.0,
            "final_loss": history[-1]["loss"] if history else 0.0,
            "final_val_loss": history[-1].get("val_loss", 0.0) if history else 0.0,
            "best_val_loss": round(best_val, 4) if best_val < 1e8 else 0.0,
            "checkpoint": str(ckpt_path) if save_checkpoint and ckpt_path.exists() else None,
            "checkpoint_mb": ckpt_size_mb,
            "chart": str(chart_p) if chart_p else None,
            "generations": gens or [],
            "history": history,
        }
        tmp_rep = report_path.with_suffix(".json.tmp")
        tmp_rep.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        tmp_rep.replace(report_path)
        return rep

    for step in range(1, steps + 1):
        lr_now = lr_for_step(step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(grad_accum):
            xb, yb = get_batch(train_ids)
            with torch.amp.autocast(device_type=hw["device"], dtype=amp_dtype, enabled=use_amp):
                _, loss = model(xb, yb)
                assert loss is not None
                scaled_loss = loss / grad_accum
            scaled_loss.backward()
            accum_loss += float(loss.item()) / grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % report_every == 0 or step == steps:
            if hw["cuda_available"]:
                torch.cuda.synchronize()
            elapsed = max(time.perf_counter() - t0, 1e-9)
            toks = step * tokens_per_step
            tok_s = toks / elapsed
            val_l = eval_val_loss(4)
            if val_l < best_val:
                best_val = val_l
            vram_gb = (
                torch.cuda.max_memory_allocated() / (1024.0 ** 3) if hw["cuda_available"] else 0.0
            )
            eta_s = ((steps - step) * tokens_per_step) / max(tok_s, 1.0)
            rec = {
                "step": step,
                "loss": round(accum_loss, 4),
                "val_loss": round(val_l, 4),
                "perplexity": round(math.exp(min(val_l, 15.0)), 2),
                "lr": round(lr_now, 6),
                "tok_per_sec": round(tok_s, 1),
                "elapsed_s": round(elapsed, 2),
                "peak_vram_gb": round(vram_gb, 2),
            }
            history.append(rec)
            print(
                f"  Step {step:4d}/{steps} | train={accum_loss:.4f} | val={val_l:.4f} "
                f"(ppl={rec['perplexity']:6.2f}) | {tok_s:,.0f} tok/s | "
                f"VRAM={vram_gb:.2f}GB | ETA={eta_s/60.0:.1f}m",
                flush=True,
            )
            write_live_report("running", step)

        if save_checkpoint and save_every > 0 and step % save_every == 0 and step < steps:
            ckpt_size_mb = _save_bf16_checkpoint(model, ckpt_path, param_count, hw, step, best_val)
            print(f"  [Checkpoint] Saved step {step} -> {ckpt_path.name} ({ckpt_size_mb} MB)", flush=True)

    if hw["cuda_available"]:
        torch.cuda.synchronize()
    total_s = max(time.perf_counter() - t0, 1e-9)
    total_tokens = steps * tokens_per_step
    avg_tok_s = total_tokens / total_s
    achieved_tflops = (8.0 * param_count * total_tokens) / (total_s * 1e12)

    if save_checkpoint:
        ckpt_size_mb = _save_bf16_checkpoint(model, ckpt_path, param_count, hw, steps, best_val)
        print(f"  [Final Checkpoint] Saved -> {ckpt_path} ({ckpt_size_mb} MB)", flush=True)

    # Sample domain generations
    eval_prompts = [
        "Q: What is Py-Rust CLV & AI Studio?\nA:",
        "Q: How does the CLV & Churn Prevention Strategy prioritize retention budgets?\nA:",
        "def run_clv_benchmark(",
    ]
    generations: List[Dict[str, Any]] = []
    for pr in eval_prompts:
        comp, g_tps = generate_from_500m(
            model, pr, max_new_tokens=160, temperature=0.7, top_k=24, device=device, use_amp=use_amp, amp_dtype=amp_dtype
        )
        generations.append({"prompt": pr, "completion": comp, "infer_tok_per_sec": round(g_tps, 1)})
        print(f"  [Gen {g_tps:.1f} tok/s] {pr!r} -> {comp[:110]!r}", flush=True)

    chart_path = _save_curves_chart(history, param_count, avg_tok_s, achieved_tflops)
    report = write_live_report("done", steps, gens=generations, chart_p=chart_path)
    print(f"  [Complete] 500.83M Domain Training finished in {total_s/60.0:.2f} min -> {report_path}", flush=True)
    return report


def run_prompt_500m(prompt: str, max_new_tokens: int = 200, temperature: float = 0.7) -> str:
    """Load the saved 500M bfloat16 checkpoint and generate text on Blackwell GPU."""
    hw = configure_blackwell_runtime()
    device = torch.device(hw["device"])
    ckpt_path = OUT_DIR / "gpt_500m_blackwell_bf16.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"500M checkpoint not found at {ckpt_path}. Run train-500m first.")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = BlackwellGPT500M(
        vocab_size=cfg["vocab_size"],
        n_embd=cfg["n_embd"],
        n_head=cfg["n_head"],
        n_layer=cfg["n_layer"],
        max_seq_len=cfg["max_seq_len"],
        dropout=0.0,
        use_checkpointing=False,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    if device.type == "cuda":
        model = model.to(device=device, dtype=torch.bfloat16)
    else:
        model = model.to(device=device)

    out, tps = generate_from_500m(
        model,
        prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        device=device,
        use_amp=(device.type == "cuda"),
        amp_dtype=torch.bfloat16,
    )
    print(f"\n[500.83M Blackwell GPT · {tps:.1f} tok/s · step={ckpt.get('step')}]\n{prompt}{out}\n")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="500.83M-Parameter Blackwell GPT Domain Trainer")
    parser.add_argument("--corpus", type=str, default=None, help="Optional path to UTF-8 .txt corpus")
    parser.add_argument("--steps", type=int, default=1000, help="Optimizer steps (default: 1000)")
    parser.add_argument("--seq-len", type=int, default=512, help="Sequence length (max 1024)")
    parser.add_argument("--micro-batch", type=int, default=8, help="Micro-batch size per GPU forward")
    parser.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=2.5e-4, help="Peak AdamW learning rate")
    parser.add_argument("--save-every", type=int, default=250, help="Periodic checkpoint interval")
    parser.add_argument("--no-save", action="store_true", help="Skip writing ~1 GB bfloat16 checkpoint")
    parser.add_argument("--prompt", type=str, default=None, help="If set, run inference on saved checkpoint")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    args = parser.parse_args()

    if args.prompt is not None:
        run_prompt_500m(args.prompt, max_new_tokens=args.max_new_tokens)
        return

    train_gpt_500m(
        corpus_path=args.corpus,
        steps=args.steps,
        seq_len=args.seq_len,
        micro_batch=args.micro_batch,
        grad_accum=args.grad_accum,
        lr=args.lr,
        save_every=args.save_every,
        save_checkpoint=not args.no_save,
    )


if __name__ == "__main__":
    main()
