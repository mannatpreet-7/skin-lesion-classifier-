"""Interactive research dashboard for the HAM10000 skin-lesion classifier.

Run::

    python app.py
    python app.py --checkpoint outputs/runs/resnet18/best.pt --port 7860

This is a **research prototype, not a medical diagnostic tool**.  It reuses the
inference logic in :mod:`src.predict` (calibrated probabilities, validation-derived
melanoma threshold, input-quality checks, Grad-CAM).

Styling note: this Gradio build does not deliver custom CSS from ``launch(...)``,
so all critical presentation is done with **inline styles** plus native
``gr.Group()`` panels and the Soft theme — this renders identically everywhere.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr
import plotly.graph_objects as go
from PIL import Image

from src.data import CLASSES, CLASS_FULLNAMES, MELANOMA, load_metadata
from src.engine import pick_device
from src.predict import analyze, load_checkpoint_meta, load_model

DATA_DIR = Path("data/raw")
DEFAULT_CHECKPOINTS = [
    Path("outputs/runs/resnet18/best.pt"),
    Path("outputs/runs/efficientnet_b0/best.pt"),
    Path("outputs/best.pt"),
]
SAMPLE_CLASSES = ["mel", "nv", "bkl"]
# Sample JPEGs shipped in the repo so the app has one-click examples even when
# the HAM10000 dataset is absent (e.g. on a deployment).
BUNDLED_SAMPLES = sorted((Path("assets/samples")).glob("*.jpg"))

FONT = "'Inter', system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif"
CARD = (f"font-family:{FONT};background:#ffffff;border:1px solid #e5eaf1;border-radius:14px;"
        "padding:14px 16px;box-shadow:0 8px 22px rgba(15,23,42,.05);")

HERO = f"""
<div style="{FONT};background:linear-gradient(135deg,#0f172a 0%,#1e3a8a 52%,#0369a1 100%);
            color:#fff;padding:26px 28px;border-radius:20px;
            box-shadow:0 18px 46px rgba(15,23,42,.28);margin-bottom:8px;">
  <div style="font-size:2.05rem;font-weight:800;letter-spacing:-0.02em;">Skin-Lesion Research Dashboard</div>
  <div style="color:#c7d2fe;font-size:1rem;margin-top:4px;">
    HAM10000 &middot; 7 diagnostic classes &middot; melanoma-recall focused
  </div>
  <div style="margin-top:14px;">
    <span style="display:inline-block;padding:5px 11px;border-radius:999px;font-size:.75rem;
                 font-weight:600;background:rgba(255,255,255,.12);
                 border:1px solid rgba(255,255,255,.24);color:#e0e7ff;margin:0 6px 6px 0;">
      Research prototype</span>
    <span style="display:inline-block;padding:5px 11px;border-radius:999px;font-size:.75rem;
                 font-weight:600;background:rgba(255,255,255,.12);
                 border:1px solid rgba(255,255,255,.24);color:#e0e7ff;margin:0 6px 6px 0;">
      Lesion-level splits</span>
    <span style="display:inline-block;padding:5px 11px;border-radius:999px;font-size:.75rem;
                 font-weight:600;background:rgba(255,255,255,.12);
                 border:1px solid rgba(255,255,255,.24);color:#e0e7ff;margin:0 6px 6px 0;">
      Calibrated probabilities</span>
    <span style="display:inline-block;padding:5px 11px;border-radius:999px;font-size:.75rem;
                 font-weight:600;background:rgba(255,255,255,.12);
                 border:1px solid rgba(255,255,255,.24);color:#e0e7ff;margin:0 6px 6px 0;">
      Grad-CAM explainability</span>
  </div>
</div>"""

BANNER = f"""
<div style="{FONT};padding:12px 16px;border-radius:12px;background:#fff8e1;
            border:1px solid #f0c36d;color:#6b4e00;font-size:.92rem;margin-bottom:4px;">
  <b>Not a medical device.</b> Trained on dermatoscopic images only; predictions are
  experimental and must not be used for diagnosis or treatment decisions.
</div>"""


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------
def resolve_checkpoint(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    for candidate in DEFAULT_CHECKPOINTS:
        if candidate.exists():
            return candidate
    raise SystemExit("No checkpoint found. Train one, e.g. "
                     "`python -m src.train --out-dir outputs/runs/resnet18`.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--host", default=os.getenv("GRADIO_SERVER_NAME", "0.0.0.0"))
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()

    checkpoint = resolve_checkpoint(args.checkpoint)
    run_dir = checkpoint.parent
    device = pick_device()
    model, transform, cfg = load_model(checkpoint, device)
    meta = load_checkpoint_meta(checkpoint)
    threshold_default = float(meta["alert_threshold"] or 0.05)
    metrics = json.loads((run_dir / "metrics.json").read_text()) if (run_dir / "metrics.json").exists() else None
    comparison = json.loads(Path("outputs/comparison.json").read_text()) if Path("outputs/comparison.json").exists() else None
    print(f"[app] checkpoint={checkpoint} device={device} threshold={threshold_default:.3f} T={meta['temperature']:.3f}")

    def run_analysis(image, threshold):
        if image is None:
            return _placeholder_alert(), _empty_top3(), _empty_quality(), None, None
        pil = image if isinstance(image, Image.Image) else Image.open(image)
        res = analyze(model, transform, pil.convert("RGB"), device,
                      temperature=meta["temperature"], threshold=float(threshold),
                      arch=meta["arch"], with_gradcam=True)
        return (
            _alert_html(res),
            _top3_html(res),
            _quality_html(res),
            _probability_chart(res["probs"]),
            res["gradcam"],
        )

    # ------------------------------ UI -----------------------------------
    with gr.Blocks(title="Skin Lesion Classifier — Research Prototype") as demo:
        gr.HTML(HERO)
        gr.HTML(BANNER)

        with gr.Tabs():
            # ---- Analyze tab ----
            with gr.Tab("Analyze"):
                with gr.Row():
                    with gr.Group():
                        gr.Markdown("### Input")
                        image = gr.Image(type="pil", label="Dermatoscopic image", height=300)
                        threshold = gr.Slider(
                            0.0, 1.0, value=threshold_default, step=0.01,
                            label="Melanoma alert threshold",
                            info="Default is selected on the validation set to target high melanoma recall.",
                        )
                        run_btn = gr.Button("Analyze", variant="primary")
                        _samples = _sample_images()
                        if _samples:
                            gr.Examples(examples=[[p] for p in _samples],
                                        inputs=[image], label="Try a sample (one click)")
                        with gr.Accordion("Model & calibration", open=False):
                            gr.Markdown(
                                f"- Architecture: **{meta['arch']}**\n"
                                f"- Best epoch: **{meta['epoch']}**\n"
                                f"- Calibration temperature: **{meta['temperature']:.3f}**\n"
                                f"- Validation-selected alert threshold: **{threshold_default:.3f}**\n"
                                f"- Test-time augmentation: **{cfg.tta}**"
                            )
                    with gr.Group():
                        gr.Markdown("### Result")
                        alert = gr.HTML(_placeholder_alert())
                        top3 = gr.HTML(_empty_top3())
                        quality = gr.HTML(_empty_quality())
                        with gr.Row():
                            chart = gr.Plot(label="Calibrated class probabilities", scale=3)
                            gradcam = gr.Image(label="Grad-CAM (predicted class)",
                                               height=300, scale=2, interactive=False)

                for trigger in (run_btn.click, image.change, threshold.change):
                    trigger(run_analysis, inputs=[image, threshold],
                            outputs=[alert, top3, quality, chart, gradcam])

            # ---- Performance tab ----
            with gr.Tab("Model performance"):
                with gr.Group():
                    gr.Markdown("### Test-set performance")
                    if metrics:
                        gr.HTML(_metric_cards_html(metrics))
                    gr.Markdown(_performance_markdown(metrics, comparison))
                _figure_row(run_dir, "confusion_matrix.png", "per_class_recall.png",
                            "Confusion matrix (test)", "Per-class recall")
                _figure_row(run_dir, "roc_curves.png", "reliability_diagram.png",
                            "ROC curves (one-vs-rest)", "Reliability diagram (calibration)")
                _single_figure(Path("outputs/comparison.png"), "Baseline vs improved")

            # ---- About tab ----
            with gr.Tab("Limitations & methods"):
                with gr.Group():
                    gr.Markdown(_about_markdown())

    demo.launch(server_name=args.host, server_port=int(os.getenv("PORT", args.port)),
                show_error=True, share=args.share, theme=gr.themes.Soft())


# ---------------------------------------------------------------------------
# HTML builders (inline-styled for reliable rendering)
# ---------------------------------------------------------------------------
def _placeholder_alert() -> str:
    return (f"<div style=\"{FONT}padding:16px 18px;border-radius:14px;background:#f8fafc;"
            "border:2px dashed #cbd5e1;color:#475569;\">Upload an image or pick a "
            "sample to begin.</div>")


def _empty_top3() -> str:
    return f"<div style=\"{FONT}color:#64748b;font-size:.88rem;\">Top-3 predictions will appear here.</div>"


def _empty_quality() -> str:
    return ""


def _alert_html(res: dict) -> str:
    alert = res["alert"]
    mel_p = alert["melanoma_probability"]
    thr = alert["threshold"]
    if alert["triggered"]:
        return (f"<div style=\"{FONT}padding:18px 20px;border-radius:14px;background:#fef2f2;"
                "border:2px solid #ef4444;color:#7f1d1d;box-shadow:0 6px 18px rgba(239,68,68,.12);\">"
                "<div style='font-size:1.22rem;font-weight:800;letter-spacing:-0.01em;'>"
                "&#9888;&#65039; Melanoma alert</div>"
                f"<div style='margin-top:6px;'>p(melanoma) = <b>{mel_p*100:.1f}%</b> "
                f"&ge; threshold {thr*100:.0f}% &middot; recommend clinical review.</div></div>")
    return (f"<div style=\"{FONT}padding:14px 18px;border-radius:14px;background:#ecfdf5;"
            "border:2px solid #10b981;color:#065f46;\">"
            "<div style='font-weight:700;'>Melanoma probability below threshold</div>"
            f"<div style='margin-top:4px;'>p(melanoma) = <b>{mel_p*100:.1f}%</b> "
            f"&lt; {thr*100:.0f}%.</div></div>")


def _top3_html(res: dict) -> str:
    rows = []
    for rank, item in enumerate(res["top3"], 1):
        highlight = "color:#b91c1c;font-weight:700;" if item["code"] == MELANOMA else ""
        rows.append(
            f"<tr><td style='padding:6px 10px;color:#94a3b8;font-weight:700;'>{rank}</td>"
            f"<td style='padding:6px 10px;{highlight}'><code>{item['code']}</code></td>"
            f"<td style='padding:6px 10px;{highlight}'>{item['name']}</td>"
            f"<td style='padding:6px 10px;text-align:right;{highlight}'>{item['probability']*100:.1f}%</td></tr>"
        )
    unc = res["uncertainty"]
    unc_html = ""
    if unc["uncertain"]:
        unc_html = ("<div style='margin-top:10px;padding:9px 12px;border-radius:10px;"
                    "background:#fffbeb;border:1px solid #fcd34d;color:#7a5b00;font-size:.9rem;'>"
                    f"<b>Uncertain prediction.</b> {unc['reason']} "
                    f"(entropy {unc['entropy']:.2f})</div>")
    return (f"<div style=\"{FONT}\">"
            "<div style='font-weight:700;margin-bottom:6px;'>Top 3 predictions</div>"
            "<table style='border-collapse:collapse;width:100%;'>" + "".join(rows) + "</table>"
            + unc_html + "</div>")


def _quality_html(res: dict) -> str:
    q = res["quality"]
    if q["status"] == "ok":
        return (f"<div style=\"{FONT}padding:9px 12px;border-radius:10px;background:#eff6ff;"
                "border:1px solid #bfdbfe;color:#1e3a8a;font-size:.9rem;\">"
                "Input quality: looks suitable for this model.</div>")
    items = "".join(f"<li>{w}</li>" for w in q["warnings"])
    return (f"<div style=\"{FONT}padding:10px 12px;border-radius:10px;background:#fff7ed;"
            "border:1px solid #fdba74;color:#7c2d12;font-size:.9rem;\">"
            "<b>Input-quality warnings</b>"
            f"<ul style='margin:6px 0 0 18px;'>{items}</ul></div>")


def _probability_chart(probs: dict) -> go.Figure:
    values = [probs[c] for c in CLASSES]
    colors = ["#d62728" if c == MELANOMA else "#3b82f6" for c in CLASSES]
    fig = go.Figure(go.Bar(
        x=CLASSES, y=values, marker_color=colors,
        text=[f"{v*100:.1f}%" for v in values], textposition="outside", cliponaxis=False,
        hovertemplate="%{x}: %{y:.3f}<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text="Calibrated class probabilities", font=dict(size=14)),
        xaxis_title="lesion class",
        yaxis=dict(title="probability", range=[0, 1.08], tickformat=".0%"),
        font=dict(family="Inter, system-ui, sans-serif", size=12, color="#334155"),
        margin=dict(l=50, r=20, t=46, b=40), showlegend=False, height=330,
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(15,23,42,0.07)")
    return fig


def _sample_images() -> list[str]:
    # Prefer the samples bundled in the repo (works without the dataset).
    if BUNDLED_SAMPLES:
        return [str(p) for p in BUNDLED_SAMPLES[:3]]

    part1 = DATA_DIR / "HAM10000_images_part_1"
    files = sorted(part1.glob("*.jpg"))
    if not files:
        return []
    stems = {p.stem: p for p in files}
    picks: list[str] = []
    try:
        meta = load_metadata(DATA_DIR)
        for cls in SAMPLE_CLASSES:
            for image_id in meta.loc[meta["dx"] == cls, "image_id"]:
                if image_id in stems:
                    picks.append(str(stems[image_id]))
                    break
    except Exception:
        pass
    for path in files:
        if len(picks) >= 3:
            break
        if str(path) not in picks:
            picks.append(str(path))
    return picks[:3]


# ---------------------------------------------------------------------------
# Performance / about
# ---------------------------------------------------------------------------
def _metric_cards_html(m: dict) -> str:
    cal = m.get("calibration", {})
    cards = [
        ("Accuracy", f"{m.get('accuracy', float('nan')):.3f}"),
        ("Balanced acc.", f"{m.get('balanced_accuracy', float('nan')):.3f}"),
        ("Macro F1", f"{m.get('macro_f1', float('nan')):.3f}"),
        ("Macro ROC-AUC", f"{m.get('macro_roc_auc_ovr', float('nan')):.3f}"),
        ("Melanoma recall", f"{m.get('melanoma_recall', float('nan')):.3f}"),
        ("ECE (calibrated)", f"{cal.get('ece_calibrated', float('nan')):.3f}"),
    ]
    cells = "".join(
        "<div style='background:linear-gradient(180deg,#ffffff,#f7faff);border:1px solid #e5eaf1;"
        "border-radius:14px;padding:12px 14px;'>"
        f"<div style='font-size:.72rem;font-weight:700;letter-spacing:.04em;text-transform:uppercase;"
        f"color:#64748b;'>{k}</div>"
        f"<div style='font-size:1.5rem;font-weight:800;letter-spacing:-0.02em;color:#0b1f4b;"
        f"margin-top:4px;'>{v}</div></div>"
        for k, v in cards
    )
    return (f"<div style=\"{FONT}display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));"
            f"gap:12px;margin:6px 0 10px;\">{cells}</div>")


def _performance_markdown(metrics: dict | None, comparison: dict | None) -> str:
    if not metrics:
        return "No `metrics.json` found for this run yet."
    m = metrics
    cal = m.get("calibration", {})
    alert = m.get("alert", {})
    test_alert = alert.get("test", {})
    lines = [
        "#### Overall",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| Accuracy | {m['accuracy']:.3f} |",
        f"| Balanced accuracy | {m['balanced_accuracy']:.3f} |",
        f"| Macro F1 | {m['macro_f1']:.3f} |",
        f"| Weighted F1 | {m['weighted_f1']:.3f} |",
        f"| Macro ROC-AUC (OvR) | {m['macro_roc_auc_ovr']:.3f} |",
        f"| Top-3 accuracy | {m['top3_accuracy']:.3f} |",
        f"| Melanoma recall (arg-max) | {m['melanoma_recall']:.3f} |",
        f"| Melanoma precision (arg-max) | {m['melanoma_precision']:.3f} |",
        f"| ECE (raw → calibrated) | {cal.get('ece_raw', float('nan')):.3f} → "
        f"{cal.get('ece_calibrated', float('nan')):.3f} |",
        "",
        "#### Melanoma alert — threshold chosen on validation, applied to test",
        f"- threshold **{alert.get('threshold', float('nan')):.3f}**, target recall "
        f"{alert.get('target_recall', 0.9):.0%}",
        f"- test recall **{test_alert.get('melanoma_recall', float('nan')):.3f}**, "
        f"precision {test_alert.get('melanoma_precision', float('nan')):.3f}, "
        f"specificity **{test_alert.get('melanoma_specificity', float('nan')):.3f}**",
        "",
        "#### Per class",
        "| class | precision | recall | F1 | ROC-AUC | support |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for c in CLASSES:
        pc = m["per_class"][c]
        auc = m.get("per_class_roc_auc", {}).get(c, float("nan"))
        lines.append(f"| {c} | {pc['precision']:.3f} | {pc['recall']:.3f} | "
                     f"{pc['f1']:.3f} | {auc:.3f} | {pc['support']} |")
    if comparison:
        lines += ["", "---", "#### Baseline vs improved (same test set)", "",
                  "| metric | baseline | improved | Δ |", "|---|---:|---:|---:|"]
        for row in comparison["overall_delta"]:
            lines.append(f"| {row['metric']} | {row['baseline']:.3f} | {row['improved']:.3f} | "
                         f"{row['delta']:+.3f} |")
    return "\n".join(lines)


def _about_markdown() -> str:
    return """
### Methods
- **Data:** HAM10000 (10,015 dermatoscopic images, 7 classes).
- **Splits:** lesion-level, stratified — a lesion never appears in two splits.
- **Imbalance:** class-balanced sampling + gentle focal loss.
- **Threshold:** chosen on the **validation** set, then applied to test.
- **Calibration:** temperature scaling fitted on validation logits.
- **Explainability:** Grad-CAM on the final convolutional block.
- **TTA:** flip/rotation test-time augmentation.

### Limitations & honest caveats
- This is a **research prototype**, not a medical diagnostic tool.
- HAM10000 is a *dermatoscopy* dataset; performance will not transfer to phone photos.
- Hardest confusions: melanoma ↔ nevus and melanoma ↔ benign keratosis.
- Metrics come from a single split and single seed — not a clinical-accuracy claim.
"""


def _figure_row(run_dir: Path, left: str, right: str, left_label: str, right_label: str) -> None:
    with gr.Row():
        for name, label in ((left, left_label), (right, right_label)):
            path = run_dir / name
            with gr.Group():
                if path.exists():
                    gr.Image(value=str(path), label=label, interactive=False)
                else:
                    gr.Markdown(f"*{label}: not generated yet.*")


def _single_figure(path: Path, label: str) -> None:
    if path.exists():
        with gr.Group():
            gr.Image(value=str(path), label=label, interactive=False)


if __name__ == "__main__":
    main()