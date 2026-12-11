"""Real-time localhost monitoring server for both main (Blackwell) and local pipelines."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
from urllib.parse import unquote, urlparse

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>CLV &amp; Churn Pipeline — Live Monitor</title>
  <style>
    :root {
      --bg: #0b1020;
      --surface: #121a2f;
      --surface-2: #18233f;
      --border: #273558;
      --text: #e8eefc;
      --muted: #9aa9cc;
      --accent: #38bdf8;
      --accent-2: #818cf8;
      --ok: #22c55e;
      --warn: #f59e0b;
      --err: #ef4444;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 20px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      font-size: 14px;
      line-height: 1.45;
    }
    .container { max-width: 1280px; margin: 0 auto; display: flex; flex-direction: column; gap: 18px; }
    .header {
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
      gap: 12px; padding: 16px 20px; background: var(--surface); border: 1px solid var(--border);
      border-radius: 12px;
    }
    .title { font-size: 18px; font-weight: 700; margin: 0; }
    .subtitle { color: var(--muted); font-size: 12px; margin-top: 2px; }
    .badges { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .pill {
      display: inline-flex; align-items: center; gap: 6px; padding: 5px 12px;
      border-radius: 999px; font-size: 12px; font-weight: 700; letter-spacing: 0.04em;
      background: var(--surface-2); border: 1px solid var(--border);
    }
    .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--muted); }
    .pill.running { border-color: var(--accent); color: var(--accent); }
    .pill.running .dot { background: var(--accent); animation: pulse 1.1s infinite; }
    .pill.done { border-color: var(--ok); color: var(--ok); }
    .pill.done .dot { background: var(--ok); }
    .pill.error { border-color: var(--err); color: var(--err); }
    .pill.error .dot { background: var(--err); }
    @keyframes pulse { 0%,100% { opacity: 1; transform: scale(1); } 50% { opacity: 0.4; transform: scale(0.8); } }

    .stepper { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 10px; }
    @media (max-width: 860px) { .stepper { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
    .step-card {
      padding: 12px 14px; border-radius: 10px; background: var(--surface);
      border: 1px solid var(--border); transition: border-color 0.2s;
    }
    .step-card.running { border-color: var(--accent); background: rgba(56,189,248,0.08); }
    .step-card.done { border-color: rgba(34,197,94,0.55); }
    .step-card.error { border-color: var(--err); background: rgba(239,68,68,0.1); }
    .step-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; font-weight: 600; font-size: 13px; }
    .step-meta { margin-top: 4px; font-size: 12px; color: var(--muted); }

    .kpis { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 10px; }
    @media (max-width: 1000px) { .kpis { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
    @media (max-width: 640px) { .kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
    .kpi {
      padding: 14px 16px; border-radius: 10px; background: var(--surface); border: 1px solid var(--border);
    }
    .kpi-label { color: var(--muted); font-size: 12px; }
    .kpi-val { font-size: 19px; font-weight: 700; margin-top: 4px; font-variant-numeric: tabular-nums; }

    .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }
    @media (max-width: 900px) { .grid-2 { grid-template-columns: 1fr; } }
    .panel {
      background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px;
      min-width: 0;
    }
    .panel-title { font-size: 14px; font-weight: 600; margin: 0 0 10px 0; display: flex; justify-content: space-between; }
    .panel-sub { font-size: 12px; color: var(--muted); font-weight: 400; }
    canvas { width: 100%; height: 220px; display: block; }

    .playbook-list { display: flex; flex-direction: column; gap: 8px; }
    .playbook-row {
      display: flex; justify-content: space-between; align-items: center; gap: 10px;
      padding: 8px 10px; border-radius: 8px; background: var(--surface-2); border: 1px solid var(--border);
      font-size: 12px;
    }
    .playbook-count { font-weight: 700; color: var(--accent); font-variant-numeric: tabular-nums; white-space: nowrap; }

    .gallery { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }
    @media (max-width: 900px) { .gallery { grid-template-columns: 1fr; } }
    .img-card {
      background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 12px;
    }
    .img-card img { width: 100%; border-radius: 8px; display: block; background: #fff; }
    .img-title { font-size: 13px; font-weight: 600; margin-bottom: 8px; color: var(--muted); }

    pre.logs {
      margin: 0; padding: 12px; background: #070b16; border: 1px solid var(--border);
      border-radius: 8px; max-height: 240px; overflow-y: auto; font-size: 12px;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace; color: #cbd5e1; white-space: pre-wrap;
    }
    .err-box {
      padding: 12px 16px; border-radius: 10px; border: 1px solid var(--err);
      background: rgba(239,68,68,0.12); color: #fecaca; font-family: monospace;
      font-size: 12px; white-space: pre-wrap; display: none;
    }
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <div>
        <h1 class="title">CLV &amp; Churn Pipeline — Real-Time Monitor</h1>
        <div class="subtitle" id="subline">Waiting for pipeline state...</div>
      </div>
      <div class="badges">
        <span class="pill" id="dataset-pill">dataset: -</span>
        <span class="pill" id="elapsed-pill">0.0s</span>
        <span class="pill" id="status-pill"><span class="dot"></span><span id="status-text">WAITING</span></span>
      </div>
    </div>

    <div class="err-box" id="err-box"></div>

    <div class="stepper" id="stepper"></div>

    <div class="kpis">
      <div class="kpi"><div class="kpi-label">Test Accounts</div><div class="kpi-val" id="kpi-accounts">-</div></div>
      <div class="kpi"><div class="kpi-label">ResNet Base AUC</div><div class="kpi-val" id="kpi-base-roc">-</div></div>
      <div class="kpi"><div class="kpi-label">XGBoost AUC</div><div class="kpi-val" id="kpi-xgb-roc">-</div></div>
      <div class="kpi"><div class="kpi-label">Hybrid ROC-AUC</div><div class="kpi-val" id="kpi-roc">-</div></div>
      <div class="kpi"><div class="kpi-label">Mean 12m CLV</div><div class="kpi-val" id="kpi-clv">-</div></div>
      <div class="kpi"><div class="kpi-label">Top 10% Net Saved</div><div class="kpi-val" id="kpi-saved">-</div></div>
    </div>

    <div class="grid-2">
      <div class="panel">
        <div class="panel-title">Validation ROC-AUC per Epoch <span class="panel-sub" id="epoch-count">0 epochs</span></div>
        <canvas id="auc-canvas" width="560" height="220"></canvas>
      </div>
      <div class="panel">
        <div class="panel-title">Training &amp; Validation Loss per Epoch <span class="panel-sub">Baseline vs Hybrid</span></div>
        <canvas id="loss-canvas" width="560" height="220"></canvas>
      </div>
    </div>

    <div class="panel">
      <div class="panel-title">Top 10% Retention Playbook Actions <span class="panel-sub">Per-Customer SHAP Interventions</span></div>
      <div class="playbook-list" id="playbook-list">
        <div class="playbook-row"><span>Waiting for Stage 5 matrix &amp; playbook merge...</span><span class="playbook-count">-</span></div>
      </div>
    </div>

    <div class="panel">
      <div class="panel-title">Generated Visual Charts <span class="panel-sub" id="img-count">0 / 5 charts ready</span></div>
      <div class="gallery" id="gallery"></div>
    </div>

    <div class="panel">
      <div class="panel-title">Live Execution Logs <span class="panel-sub" id="updated-at">-</span></div>
      <pre class="logs" id="logs">Waiting for pipeline output...</pre>
    </div>
  </div>

  <script>
    const renderedImages = new Map();
    let lastLogTail = "";

    function fmtNum(v, digits = 4) {
      return typeof v === "number" && Number.isFinite(v) ? v.toFixed(digits) : "-";
    }

    function drawLineChart(canvasId, seriesList, autoMinZero = false) {
      const canvas = document.getElementById(canvasId);
      const ctx = canvas.getContext("2d");
      const w = canvas.width, h = canvas.height;
      ctx.clearRect(0, 0, w, h);

      const pad = { top: 20, right: 16, bottom: 28, left: 46 };
      const cw = w - pad.left - pad.right;
      const ch = h - pad.top - pad.bottom;

      const allVals = seriesList.flatMap(s => s.points.map(p => p.y));
      const maxX = Math.max(1, ...seriesList.flatMap(s => s.points.map(p => p.x)));
      let minY = autoMinZero ? 0 : (allVals.length ? Math.min(...allVals) * 0.96 : 0);
      let maxY = allVals.length ? Math.max(...allVals) * 1.02 : 1;
      if (Math.abs(maxY - minY) < 1e-4) { minY = Math.max(0, minY - 0.1); maxY = minY + 0.2; }

      ctx.strokeStyle = "#273558";
      ctx.lineWidth = 1;
      ctx.font = "11px sans-serif";
      ctx.fillStyle = "#9aa9cc";
      for (let i = 0; i <= 4; i++) {
        const y = pad.top + (ch * i) / 4;
        ctx.beginPath(); ctx.moveTo(pad.left, y); ctx.lineTo(w - pad.right, y); ctx.stroke();
        const val = maxY - ((maxY - minY) * i) / 4;
        ctx.fillText(val.toFixed(2), 4, y + 4);
      }

      if (!allVals.length) {
        ctx.fillStyle = "#9aa9cc";
        ctx.font = "13px sans-serif";
        ctx.fillText("Waiting for TensorFlow epochs...", pad.left + 20, pad.top + ch / 2);
        return;
      }

      seriesList.forEach(s => {
        if (!s.points.length) return;
        ctx.strokeStyle = s.color;
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        s.points.forEach((pt, idx) => {
          const x = pad.left + ((pt.x - 1) / Math.max(1, maxX - 1)) * cw;
          const y = pad.top + ((maxY - pt.y) / (maxY - minY)) * ch;
          if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.stroke();

        s.points.forEach(pt => {
          const x = pad.left + ((pt.x - 1) / Math.max(1, maxX - 1)) * cw;
          const y = pad.top + ((maxY - pt.y) / (maxY - minY)) * ch;
          ctx.fillStyle = s.color;
          ctx.beginPath(); ctx.arc(x, y, 3, 0, Math.PI * 2); ctx.fill();
        });
      });

      let lx = pad.left;
      seriesList.forEach(s => {
        ctx.fillStyle = s.color;
        ctx.fillRect(lx, 6, 10, 4);
        ctx.fillStyle = "#e8eefc";
        ctx.font = "11px sans-serif";
        ctx.fillText(s.name, lx + 14, 12);
        lx += ctx.measureText(s.name).width + 32;
      });
    }

    function updateUI(state) {
      const status = (state.status || "waiting").toLowerCase();
      const statusPill = document.getElementById("status-pill");
      statusPill.className = "pill " + status;
      document.getElementById("status-text").textContent = status.toUpperCase();
      document.getElementById("dataset-pill").textContent = "dataset: " + (state.dataset || "-");
      document.getElementById("elapsed-pill").textContent = (state.elapsed_seconds || 0).toFixed(1) + "s";
      document.getElementById("updated-at").textContent = state.updated_at || "-";
      document.getElementById("subline").textContent = state.current_stage
        ? "Active stage: " + state.current_stage
        : (status === "done" ? "All 5 pipeline stages completed." : "Waiting for pipeline start...");

      const errBox = document.getElementById("err-box");
      if (state.error) {
        errBox.style.display = "block";
        errBox.textContent = state.error;
      } else {
        errBox.style.display = "none";
      }

      const stepper = document.getElementById("stepper");
      const stages = state.stages || {};
      stepper.innerHTML = Object.entries(stages).map(([k, st]) => {
        const icon = st.status === "done" ? "✓" : st.status === "running" ? "●" : st.status === "error" ? "✕" : "○";
        const secText = typeof st.seconds === "number" ? st.seconds.toFixed(1) + "s" : st.status;
        return `<div class="step-card ${st.status}">
          <div class="step-top"><span>${st.label}</span><span>${icon}</span></div>
          <div class="step-meta">${secText}${st.summary ? " · " + st.summary : ""}</div>
        </div>`;
      }).join("");

      const metrics = state.metrics || {};
      const ablation = metrics.ablation || {};
      const base = ablation.baseline_tabular_resnet || {};
      const tree = ablation.xgboost_baseline || ablation.hist_gbdt_baseline || {};
      const hybrid = ablation.hybrid_seq_attn_net || {};
      const clv = metrics.clv_summary || {};
      const exec = metrics.executive_summary || {};
      const top10 = exec.top_10pct_highest_revenue_at_risk || {};
      const curr = exec.currency || "₹";

      document.getElementById("kpi-accounts").textContent = metrics.test_accounts ?? "-";
      document.getElementById("kpi-base-roc").textContent = fmtNum(base.roc_auc, 4);
      document.getElementById("kpi-xgb-roc").textContent = fmtNum(tree.roc_auc, 4);
      document.getElementById("kpi-roc").textContent = fmtNum(hybrid.roc_auc, 4);
      document.getElementById("kpi-clv").textContent =
        typeof clv.mean_clv_12m === "number" ? curr + clv.mean_clv_12m.toFixed(0) : "-";
      document.getElementById("kpi-saved").textContent =
        typeof top10.net_revenue_saved === "number" ? curr + top10.net_revenue_saved.toLocaleString(undefined, {maximumFractionDigits: 0}) : "-";

      const epochs = state.epochs || [];
      document.getElementById("epoch-count").textContent = epochs.length + " epoch records";
      const baseEpochs = epochs.filter(e => e.model === "tabular_resnet_baseline");
      const hybEpochs = epochs.filter(e => e.model === "hybrid_seq_attn_net");

      drawLineChart("auc-canvas", [
        { name: "Baseline Val AUC", color: "#818cf8", points: baseEpochs.map(e => ({ x: e.epoch, y: e.val_roc_auc })) },
        { name: "Hybrid Val AUC", color: "#38bdf8", points: hybEpochs.map(e => ({ x: e.epoch, y: e.val_roc_auc })) },
      ]);

      drawLineChart("loss-canvas", [
        { name: "Baseline Val Loss", color: "#f59e0b", points: baseEpochs.map(e => ({ x: e.epoch, y: e.val_loss })) },
        { name: "Hybrid Train Loss", color: "#22c55e", points: hybEpochs.map(e => ({ x: e.epoch, y: e.loss })) },
        { name: "Hybrid Val Loss", color: "#38bdf8", points: hybEpochs.map(e => ({ x: e.epoch, y: e.val_loss })) },
      ], true);

      const playbook = exec.action_playbook_counts || {};
      const pbEntries = Object.entries(playbook);
      if (pbEntries.length) {
        document.getElementById("playbook-list").innerHTML = pbEntries.map(([action, count]) => `
          <div class="playbook-row">
            <span>${action}</span>
            <span class="playbook-count">${count} accounts</span>
          </div>
        `).join("");
      }

      const images = state.images || [];
      document.getElementById("img-count").textContent = images.length + " / 5 charts ready";
      const gallery = document.getElementById("gallery");
      const versionTag = state.updated_at || String(Date.now());
      images.forEach(name => {
        if (!renderedImages.has(name)) {
          const card = document.createElement("div");
          card.className = "img-card";
          card.innerHTML = `<div class="img-title">${name}</div><img src="/outputs/${encodeURIComponent(name)}?v=${encodeURIComponent(versionTag)}" alt="${name}" />`;
          gallery.appendChild(card);
          renderedImages.set(name, versionTag);
        } else if (renderedImages.get(name) !== versionTag && status === "done") {
          const imgs = gallery.querySelectorAll("img");
          imgs.forEach(img => {
            if (img.alt === name) img.src = `/outputs/${encodeURIComponent(name)}?v=${encodeURIComponent(versionTag)}`;
          });
          renderedImages.set(name, versionTag);
        }
      });

      const logs = state.logs || [];
      if (logs.length) {
        const text = logs.join("\\n");
        if (text !== lastLogTail) {
          lastLogTail = text;
          const el = document.getElementById("logs");
          el.textContent = text;
          el.scrollTop = el.scrollHeight;
        }
      }
    }

    async function poll() {
      try {
        const res = await fetch("/api/state", { cache: "no-store" });
        if (res.ok) {
          const data = await res.json();
          updateUI(data);
        }
      } catch (e) {
        // Ignore transient poll errors
      }
    }

    poll();
    setInterval(poll, 600);
  </script>
</body>
</html>
"""


def _make_handler(state_path: Path, outputs_dir: Path, dataset: str):
    class DashboardHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def _send(self, code: int, content_type: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path).path
            if parsed == "/" or parsed == "/index.html":
                self._send(HTTPStatus.OK, "text/html; charset=utf-8", DASHBOARD_HTML.encode("utf-8"))
                return

            if parsed == "/api/state":
                if state_path.exists():
                    try:
                        data = state_path.read_bytes()
                        json.loads(data.decode("utf-8"))
                        self._send(HTTPStatus.OK, "application/json; charset=utf-8", data)
                        return
                    except Exception:
                        pass
                fallback = json.dumps(
                    {
                        "status": "waiting",
                        "dataset": dataset,
                        "stages": {},
                        "epochs": [],
                        "logs": [],
                        "images": [],
                        "metrics": {},
                    }
                )
                self._send(HTTPStatus.OK, "application/json; charset=utf-8", fallback.encode("utf-8"))
                return

            if parsed.startswith("/outputs/"):
                rel_name = unquote(parsed[len("/outputs/") :])
                if not rel_name or "/" in rel_name or "\\" in rel_name or ".." in rel_name:
                    self._send(HTTPStatus.BAD_REQUEST, "text/plain", b"Invalid filename")
                    return
                target = (outputs_dir / rel_name).resolve()
                if not str(target).startswith(str(outputs_dir.resolve())) or not target.is_file():
                    self._send(HTTPStatus.NOT_FOUND, "text/plain", b"Not found")
                    return
                mime, _ = mimetypes.guess_type(str(target))
                self._send(HTTPStatus.OK, mime or "application/octet-stream", target.read_bytes())
                return

            self._send(HTTPStatus.NOT_FOUND, "text/plain", b"Not found")

    return DashboardHandler


def serve_dashboard(
    port: int, dataset: str, outputs_dir: Path, state_path: Path
) -> None:
    """Start the live localhost dashboard HTTP server."""
    outputs_dir.mkdir(parents=True, exist_ok=True)

    class ReusableServer(ThreadingHTTPServer):
        allow_reuse_address = True

    server = ReusableServer(("127.0.0.1", port), _make_handler(state_path, outputs_dir, dataset))
    print(
        f"Live dashboard serving at http://127.0.0.1:{port} "
        f"(dataset={dataset}, outputs={outputs_dir}, state={state_path})",
        flush=True,
    )
    server.serve_forever()


def main(
    default_dataset: str = "kkbox",
    default_outputs_root: Path | None = None,
    default_state_path: Path | None = None,
) -> None:
    parser = argparse.ArgumentParser(description="Live localhost dashboard for CLV & Churn pipeline.")
    parser.add_argument("--port", type=int, default=8765, help="Port to bind on 127.0.0.1.")
    parser.add_argument("--dataset", type=str, default=default_dataset, help="Dataset output subfolder.")
    parser.add_argument(
        "--outputs-dir",
        type=str,
        default=None,
        help="Path to dataset outputs directory (default: outputs/<dataset>).",
    )
    parser.add_argument(
        "--live-state",
        type=str,
        default=None,
        help="Path to live_state.json (default: <outputs-dir>/live_state.json).",
    )
    args = parser.parse_args()

    outputs_root = default_outputs_root or (PROJECT_ROOT / "outputs")
    outputs_dir = Path(args.outputs_dir) if args.outputs_dir else (outputs_root / args.dataset)
    if args.live_state:
        state_path = Path(args.live_state)
    elif default_state_path is not None:
        state_path = default_state_path
    else:
        state_path = outputs_dir / "live_state.json"

    serve_dashboard(args.port, args.dataset, outputs_dir, state_path)


if __name__ == "__main__":
    main()
