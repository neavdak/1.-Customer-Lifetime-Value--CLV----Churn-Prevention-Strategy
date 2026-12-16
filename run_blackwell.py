#!/usr/bin/env python3
"""Standalone CLI for NVIDIA RTX PRO 4000 Blackwell PyTorch Training & Inference.

Subcommands:
  predict-clv   Score customers using the committed Multi-Task CLV+Churn weights (5.59 MB)
  train-clv     Train Multi-Task Conv1D+BiGRU+8H-Attention+ResNet on Blackwell GPU + 24-Core CPU ablation
  train-gpt     Train 19M / 45M / 85M Blackwell-Scaled GPT Transformer (bfloat16 + Flash/SDPA)
  train-500m    Train the 500.83M-parameter Blackwell GPT Domain Model (25L / 1280D / 16H)
  chat-500m     Generate text/code from a trained 500.83M checkpoint
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="RTX PRO 4000 Blackwell PyTorch Training & Inference CLI"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("predict-clv", help="Score a Telco-format CSV using the trained Multi-Task CLV+Churn model")
    pr.add_argument("--csv", default="data/raw/Telco-Customer-Churn.csv")
    pr.add_argument("--checkpoint", default=None, help="Optional .pt checkpoint path (defaults to committed weights)")
    pr.add_argument("--out", default=None, help="Optional output CSV path for all scored accounts")
    pr.add_argument("--top", type=int, default=10, help="Number of top revenue-at-risk rows to print")

    clv = sub.add_parser("train-clv", help="Train Multi-Task CLV + Churn Hybrid Network on Blackwell GPU")
    clv.add_argument("--epochs", type=int, default=35)
    clv.add_argument("--batch-size", type=int, default=512)
    clv.add_argument("--lr", type=float, default=1.5e-3)

    gpt = sub.add_parser("train-gpt", help="Train Blackwell-Scaled GPT Transformer (19M / 45M / 85M)")
    gpt.add_argument("--preset", choices=["blackwell_fast", "blackwell_pro", "blackwell_xl"], default="blackwell_fast")
    gpt.add_argument("--steps", type=int, default=0)

    g500 = sub.add_parser("train-500m", help="Train 500.83M-Parameter Blackwell GPT Domain Model (24 GB VRAM)")
    g500.add_argument("--corpus", default=None, help="Optional path to custom UTF-8 .txt corpus")
    g500.add_argument("--steps", type=int, default=1000)
    g500.add_argument("--seq-len", type=int, default=512)
    g500.add_argument("--micro-batch", type=int, default=8)
    g500.add_argument("--grad-accum", type=int, default=4)
    g500.add_argument("--lr", type=float, default=2.5e-4)
    g500.add_argument("--save-every", type=int, default=250)
    g500.add_argument("--no-save", action="store_true")

    chat = sub.add_parser("chat-500m", help="Prompt a trained 500.83M Blackwell GPT checkpoint")
    chat.add_argument("--prompt", default="def run_clv_benchmark(")
    chat.add_argument("--max-new-tokens", type=int, default=200)
    chat.add_argument("--temperature", type=float, default=0.7)

    fq = sub.add_parser("finetune-qwen3b", help="Rust 24-core SFT synthesis + Qwen2.5-3B Blackwell bf16 LoRA fine-tuning")
    fq.add_argument("--epochs", type=int, default=1)
    fq.add_argument("--seq-len", type=int, default=1024)
    fq.add_argument("--batch-size", type=int, default=4)
    fq.add_argument("--grad-accum", type=int, default=4)
    fq.add_argument("--lora-r", type=int, default=32)
    fq.add_argument("--lr", type=float, default=2.5e-4)
    fq.add_argument("--sft-jsonl", default="data/rust_sft_dataset.jsonl")

    cq = sub.add_parser("chat-qwen3b", help="Query your fine-tuned 3.15B Qwen2.5-3B CLV & Systems Copilot")
    cq.add_argument("--prompt", default="Should marketing spend a 15% retention discount on a 2-month Month-to-month Electronic check customer paying Rs.70.70/mo?")
    cq.add_argument("--max-new-tokens", type=int, default=256)

    args = parser.parse_args()

    if args.cmd == "predict-clv":
        from blackwell_trainer.inference import score_customers_csv

        score_customers_csv(
            csv_path=args.csv,
            checkpoint_path=args.checkpoint,
            out_csv=args.out,
            top_n=args.top,
        )
        return 0

    if args.cmd == "train-clv":
        from blackwell_trainer.clv_multitask import train_blackwell_clv_multitask

        rep = train_blackwell_clv_multitask(
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr
        )
        print(f"Done! AUC={rep['ablation'][-1]['roc_auc']} | CLV R2={rep['clv_regression']['r2']} | Saved={rep['checkpoint']}")
        return 0

    if args.cmd == "train-gpt":
        from blackwell_trainer.gpt_blackwell import train_blackwell_gpt

        rep = train_blackwell_gpt(preset=args.preset, steps=args.steps)
        print(f"Done! {rep['param_count']:,} params | {rep['train_tok_per_sec']:,.0f} tok/s ({rep['achieved_tflops']} TFLOP/s)")
        return 0

    if args.cmd == "train-500m":
        from blackwell_trainer.gpt_500m_blackwell import train_gpt_500m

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
        return 0

    if args.cmd == "chat-500m":
        from blackwell_trainer.gpt_500m_blackwell import run_prompt_500m

        run_prompt_500m(
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )
        return 0

    if args.cmd == "finetune-qwen3b":
        from blackwell_trainer.finetune_qwen3b import finetune_qwen3b_blackwell

        finetune_qwen3b_blackwell(
            sft_jsonl=args.sft_jsonl,
            epochs=args.epochs,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lora_r=args.lora_r,
            lr=args.lr,
        )
        return 0

    if args.cmd == "chat-qwen3b":
        from blackwell_trainer.finetune_qwen3b import chat_qwen3b

        chat_qwen3b(prompt=args.prompt, max_new_tokens=args.max_new_tokens)
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
