"""Build a clean UTF-8 Project & Domain Training Corpus natively from this repository."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_CORPUS = ROOT_DIR / "data" / "project_domain_corpus.txt"


def build_project_domain_corpus(out_path: Path = OUT_CORPUS) -> Tuple[Path, int, int]:
    """Collect README, CLV pipeline source, Blackwell trainers, and domain Q&A into one UTF-8 corpus."""
    sources: List[Tuple[str, Path]] = [
        ("readme", ROOT_DIR / "README.md"),
        ("run_pipeline_py", ROOT_DIR / "run_pipeline.py"),
        ("run_blackwell_py", ROOT_DIR / "run_blackwell.py"),
    ]

    for folder, glob_pat in [
        (ROOT_DIR / "src", "*.py"),
        (ROOT_DIR / "blackwell_trainer", "*.py"),
        (ROOT_DIR / "scripts", "*.py"),
    ]:
        if folder.exists():
            for p in sorted(folder.glob(glob_pat)):
                rel = p.relative_to(ROOT_DIR).as_posix()
                sources.append((rel, p))

    blocks: List[str] = []
    seen: set[Path] = set()
    for tag, path in sources:
        if not path.exists() or path.resolve() in seen:
            continue
        seen.add(path.resolve())
        try:
            content = path.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            continue
        if content:
            blocks.append(f"### DOCUMENT: {tag}\n{content}\n")

    qa_block = """### DOCUMENT: domain_qa_knowledge
Q: How does the CLV & Churn Prevention Strategy prioritize retention budgets?
A: Instead of offering blanket discounts or ranking by churn probability alone, the system multiplies Platt-calibrated next-month churn probability by predicted 12-month CLV to compute Expected Revenue at Risk, segments accounts into a median-split 2x2 CLV-vs-Risk matrix, simulates 5%-50% ROI curves, and maps per-customer SHAP drivers to automated CRM playbooks.

Q: What architecture powers the Blackwell Multi-Task CLV + Churn model?
A: HybridBlackwellCLVNet combines a Conv1D + BiGRU + 8-Head Self-Attention temporal branch with a 3-block Residual Gated Tabular MLP (512 -> 256 -> 128), jointly predicting Platt-calibrated Churn Probability (Binary Focal Loss) and 12-Month Discounted CLV (SmoothL1 in log-space) in native bfloat16 on NVIDIA RTX PRO 4000 Blackwell.

Q: What architecture powers the 500M-parameter Blackwell GPT model?
A: BlackwellGPT500M has 500,825,600 parameters across 25 Pre-Norm Transformer blocks, hidden dimension 1280, 16 Flash/SDPA attention heads, 5120-wide GELU MLP, weight-tied 6144 embeddings, native bfloat16 Tensor Core mixed precision, TF32, fused CUDA AdamW, and per-block activation checkpointing fitting comfortably inside 24 GB GDDR7 VRAM.
"""
    blocks.append(qa_block)

    full_text = "\n\n".join(blocks)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(full_text, encoding="utf-8")
    return out_path, len(blocks), len(full_text.encode("utf-8"))


if __name__ == "__main__":
    p, n_docs, n_bytes = build_project_domain_corpus()
    print(f"Built domain corpus: {p} ({n_docs} documents, {n_bytes:,} bytes)")
