# Local MacBook (M1 Pro) Testing Folder

This folder lets you test the full 5-stage pipeline locally on your MacBook using the included `data/raw/Telco-Customer-Churn.csv` dataset, **without changing any of the college RTX PRO 4000 Blackwell files**.

## Why It Is Isolated
* **Python 3.12 + CPU `float32`:** Your Mac's default `python3` is `3.15.2` (not supported by TensorFlow), so `run_mac_test.sh` automatically selects **Python 3.12** (`/opt/homebrew/bin/python3.12`) and avoids `tensorflow-metal` to prevent GRU/Attention/SHAP Metal compatibility bugs.
* **Lightweight defaults:** Uses `telco`, `seq_len=12`, `epochs=6`, `batch_size=256`, smaller layer widths, and `200` SHAP samples so an end-to-end smoke test finishes quickly on CPU.
* **Separate outputs:** Processed arrays, models, and charts are written strictly inside `local_pc_test/data/`, `local_pc_test/models/`, and `local_pc_test/outputs/`.

## How to Run

From the project root:

```bash
# Run full 5-stage local test (creates local_pc_test/.venv on first run)
bash local_pc_test/run_mac_test.sh
```

Run individual stages or pass custom flags:

```bash
# Only data preparation
bash local_pc_test/run_mac_test.sh --step prep

# Re-run training without baseline ablation
bash local_pc_test/run_mac_test.sh --step train --epochs 10 --no-ablation

# Re-run matrix & ROI chart
bash local_pc_test/run_mac_test.sh --step matrix
```

All generated charts and CSV/JSON reports appear in `local_pc_test/outputs/telco/`.
