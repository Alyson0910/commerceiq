from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.io import to_html


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DASHBOARD_DIR = PROJECT_ROOT / "dashboard"
OUTPUT_FILE = DASHBOARD_DIR / "commerceiq_dashboard.html"


def _read_csv(name: str, **kwargs) -> pd.DataFrame:
    path = PROCESSED_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Required dashboard dataset not found: {path}")
    return pd.read_csv(path, **kwargs)


def _figure_html(fig, include_plotlyjs: bool = False) -> str:
    return to_html(
        fig,
        include_plotlyjs=include_plotlyjs,
        full_html=False,
        config={"displayModeBar": False, "responsive": True},
    )


def _build_kpi_html(prediction_output: pd.DataFrame, model_summary: pd.DataFrame) -> str:
    sessions = len(prediction_output)
    predicted = int(prediction_output["predicted_purchase"].sum())
    predicted_rate = prediction_output["predicted_purchase"].mean()
    avg_probability = prediction_output["purchase_probability"].mean()
    best_model = prediction_output["model_name"].iloc[0]
    threshold = prediction_output["decision_threshold"].iloc[0]
    best_auc = model_summary.loc[model_summary["model_name"] == best_model, "roc_auc"].iloc[0]

    kpis = [
        ("Sessions", f"{sessions:,}", "Total sessions scored"),
        ("Predicted Buyers", f"{predicted:,}", f"{predicted_rate:.2%} of scored sessions"),
        ("Avg Probability", f"{avg_probability:.2%}", "Mean purchase propensity"),
        ("Best Model", best_model.replace("_", " ").title(), f"ROC AUC {best_auc:.3f}"),
        ("Threshold", f"{threshold:.2f}", "Selected by best F1"),
    ]

    return "\n".join(
        f"""
        <section class="kpi">
          <span>{label}</span>
          <strong>{value}</strong>
          <small>{detail}</small>
        </section>
        """
        for label, value, detail in kpis
    )


def _build_figures() -> dict[str, str]:
    prediction_output = _read_csv("prediction_output.csv", parse_dates=["session_start", "session_end"])
    model_summary = _read_csv("model_evaluation_summary.csv")
    threshold_analysis = _read_csv("model_threshold_analysis.csv")
    confusion = _read_csv("model_confusion_matrix.csv")
    roc_curve = _read_csv("model_roc_curve.csv")
    pr_curve = _read_csv("model_precision_recall_curve.csv")

    segment_order = ["low", "medium", "high", "very_high"]
    segment_counts = (
        prediction_output["probability_segment"]
        .value_counts()
        .reindex(segment_order)
        .fillna(0)
        .rename_axis("probability_segment")
        .reset_index(name="sessions")
    )

    segment_fig = px.bar(
        segment_counts,
        x="probability_segment",
        y="sessions",
        color="probability_segment",
        category_orders={"probability_segment": segment_order},
        color_discrete_map={
            "low": "#6b7280",
            "medium": "#2563eb",
            "high": "#f59e0b",
            "very_high": "#dc2626",
        },
        title="Prediction Segments",
    )
    segment_fig.update_layout(showlegend=False, margin=dict(l=24, r=24, t=48, b=24))

    model_metrics = model_summary.melt(
        id_vars="model_name",
        value_vars=["precision", "recall", "f1", "roc_auc", "pr_auc"],
        var_name="metric",
        value_name="score",
    )
    model_fig = px.bar(
        model_metrics,
        x="metric",
        y="score",
        color="model_name",
        barmode="group",
        title="Model Performance",
        color_discrete_sequence=["#0f766e", "#2563eb", "#b45309"],
    )
    model_fig.update_yaxes(range=[0, 1])
    model_fig.update_layout(margin=dict(l=24, r=24, t=48, b=24), legend_title_text="")

    threshold_fig = px.line(
        threshold_analysis,
        x="threshold",
        y="f1",
        color="model_name",
        markers=True,
        title="F1 by Decision Threshold",
        color_discrete_sequence=["#0f766e", "#2563eb", "#b45309"],
    )
    threshold_fig.update_layout(margin=dict(l=24, r=24, t=48, b=24), legend_title_text="")

    roc_fig = px.line(
        roc_curve,
        x="false_positive_rate",
        y="true_positive_rate",
        color="model_name",
        title="ROC Curve",
        color_discrete_sequence=["#0f766e", "#2563eb", "#b45309"],
    )
    roc_fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            line=dict(color="#9ca3af", dash="dash"),
            name="baseline",
        )
    )
    roc_fig.update_layout(margin=dict(l=24, r=24, t=48, b=24), legend_title_text="")

    pr_fig = px.line(
        pr_curve,
        x="recall",
        y="precision",
        color="model_name",
        title="Precision-Recall Curve",
        color_discrete_sequence=["#0f766e", "#2563eb", "#b45309"],
    )
    pr_fig.update_layout(margin=dict(l=24, r=24, t=48, b=24), legend_title_text="")

    matrix_fig = _build_confusion_matrix_figure(confusion)

    return {
        "kpis": _build_kpi_html(prediction_output, model_summary),
        "segment": _figure_html(segment_fig, include_plotlyjs=True),
        "model": _figure_html(model_fig),
        "threshold": _figure_html(threshold_fig),
        "roc": _figure_html(roc_fig),
        "pr": _figure_html(pr_fig),
        "matrix": _figure_html(matrix_fig),
        "prediction_records": prediction_output.head(500).to_dict(orient="records"),
    }


def _build_confusion_matrix_figure(confusion: pd.DataFrame) -> go.Figure:
    """Build categorical 2x2 confusion matrices without numeric binning."""
    model_names = confusion["model_name"].unique().tolist()
    fig = go.Figure()

    for index, model_name in enumerate(model_names):
        model_matrix = (
            confusion[confusion["model_name"] == model_name]
            .pivot(index="actual", columns="predicted", values="count")
            .reindex(index=[1, 0], columns=[0, 1])
            .fillna(0)
        )
        visible = index == 0
        fig.add_trace(
            go.Heatmap(
                z=model_matrix.values,
                x=["Pred 0", "Pred 1"],
                y=["Actual 1", "Actual 0"],
                text=model_matrix.values,
                texttemplate="%{text}",
                colorscale=[[0, "#f8fafc"], [1, "#2563eb"]],
                showscale=False,
                visible=visible,
                hovertemplate="Actual=%{y}<br>Predicted=%{x}<br>Count=%{z}<extra></extra>",
            )
        )

    buttons = []
    for index, model_name in enumerate(model_names):
        visible = [False] * len(model_names)
        visible[index] = True
        buttons.append(
            {
                "label": model_name.replace("_", " ").title(),
                "method": "update",
                "args": [
                    {"visible": visible},
                    {"title": f"Confusion Matrix: {model_name.replace('_', ' ').title()}"},
                ],
            }
        )

    fig.update_layout(
        title=f"Confusion Matrix: {model_names[0].replace('_', ' ').title()}",
        margin=dict(l=24, r=24, t=70, b=24),
        xaxis=dict(type="category", side="bottom"),
        yaxis=dict(type="category"),
        updatemenus=[
            {
                "buttons": buttons,
                "direction": "down",
                "x": 1,
                "xanchor": "right",
                "y": 1.16,
                "yanchor": "top",
            }
        ],
    )
    return fig


def build_dashboard(output_file: str | Path = OUTPUT_FILE) -> Path:
    parts = _build_figures()
    prediction_json = json.dumps(parts["prediction_records"], default=str)

    html = f"""<!doctype html>
<html lang="zh-Hant">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>CommerceIQ Dashboard</title>
  <style>
    :root {{
      --bg: #f4f6f8;
      --panel: #ffffff;
      --ink: #172033;
      --muted: #667085;
      --line: #d8dee8;
      --teal: #0f766e;
      --blue: #2563eb;
      --amber: #b45309;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: Arial, "Microsoft JhengHei", sans-serif;
      background: var(--bg);
      color: var(--ink);
    }}
    header {{
      position: sticky;
      top: 0;
      z-index: 5;
      background: var(--panel);
      border-bottom: 1px solid var(--line);
      padding: 14px 24px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
    }}
    .brand h1 {{
      font-size: 20px;
      margin: 0;
      letter-spacing: 0;
    }}
    .brand p {{
      margin: 3px 0 0;
      color: var(--muted);
      font-size: 13px;
    }}
    nav {{
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
      justify-content: flex-end;
    }}
    nav button, .filters button {{
      border: 1px solid var(--line);
      background: #fff;
      color: var(--ink);
      border-radius: 6px;
      padding: 8px 10px;
      cursor: pointer;
      font-size: 13px;
    }}
    nav button.active, .filters button.active {{
      background: var(--teal);
      border-color: var(--teal);
      color: white;
    }}
    main {{
      max-width: 1440px;
      margin: 0 auto;
      padding: 20px 24px 40px;
    }}
    .tab {{ display: none; }}
    .tab.active {{ display: block; }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(12, 1fr);
      gap: 16px;
    }}
    .kpi {{
      grid-column: span 2;
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 14px;
      min-height: 104px;
    }}
    .kpi span, .panel-title {{
      display: block;
      color: var(--muted);
      font-size: 13px;
      margin-bottom: 8px;
    }}
    .kpi strong {{
      display: block;
      font-size: 24px;
      margin-bottom: 6px;
      letter-spacing: 0;
    }}
    .kpi small {{ color: var(--muted); }}
    .panel {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 10px;
      min-width: 0;
    }}
    .span-4 {{ grid-column: span 4; }}
    .span-6 {{ grid-column: span 6; }}
    .span-8 {{ grid-column: span 8; }}
    .span-12 {{ grid-column: span 12; }}
    .filters {{
      display: flex;
      gap: 10px;
      align-items: center;
      flex-wrap: wrap;
      margin-bottom: 14px;
    }}
    .filters input {{
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 9px 10px;
      min-width: 260px;
      font-size: 13px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }}
    th, td {{
      border-bottom: 1px solid var(--line);
      padding: 9px 8px;
      text-align: left;
      white-space: nowrap;
    }}
    th {{
      color: var(--muted);
      font-weight: 600;
      background: #f8fafc;
      position: sticky;
      top: 0;
    }}
    .table-wrap {{
      max-height: 620px;
      overflow: auto;
      border: 1px solid var(--line);
      border-radius: 8px;
    }}
    .badge {{
      display: inline-block;
      padding: 4px 7px;
      border-radius: 999px;
      font-size: 12px;
      background: #eef2f7;
    }}
    .very_high {{ color: #991b1b; background: #fee2e2; }}
    .high {{ color: #92400e; background: #fef3c7; }}
    .medium {{ color: #1d4ed8; background: #dbeafe; }}
    .low {{ color: #475467; background: #f2f4f7; }}
    @media (max-width: 980px) {{
      header {{ align-items: flex-start; flex-direction: column; }}
      nav {{ justify-content: flex-start; }}
      .kpi, .span-4, .span-6, .span-8, .span-12 {{ grid-column: span 12; }}
    }}
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <h1>CommerceIQ Dashboard</h1>
      <p>Session purchase prediction and model performance</p>
    </div>
    <nav>
      <button class="tab-button active" data-tab="overview">Overview</button>
      <button class="tab-button" data-tab="model">Model</button>
      <button class="tab-button" data-tab="predictions">Predictions</button>
    </nav>
  </header>

  <main>
    <section id="overview" class="tab active">
      <div class="grid">
        {parts["kpis"]}
        <div class="panel span-6">{parts["segment"]}</div>
        <div class="panel span-6">{parts["model"]}</div>
      </div>
    </section>

    <section id="model" class="tab">
      <div class="grid">
        <div class="panel span-6">{parts["threshold"]}</div>
        <div class="panel span-6">{parts["matrix"]}</div>
        <div class="panel span-6">{parts["roc"]}</div>
        <div class="panel span-6">{parts["pr"]}</div>
      </div>
    </section>

    <section id="predictions" class="tab">
      <div class="panel">
        <span class="panel-title">Top scored sessions</span>
        <div class="filters">
          <input id="sessionSearch" placeholder="Search session or user id">
          <button class="segment-filter active" data-segment="all">All</button>
          <button class="segment-filter" data-segment="very_high">Very High</button>
          <button class="segment-filter" data-segment="high">High</button>
          <button class="segment-filter" data-segment="medium">Medium</button>
          <button class="segment-filter" data-segment="low">Low</button>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Session</th>
                <th>User</th>
                <th>Start</th>
                <th>Probability</th>
                <th>Segment</th>
                <th>Action</th>
                <th>Events</th>
                <th>Cart</th>
                <th>Products</th>
                <th>Actual</th>
              </tr>
            </thead>
            <tbody id="predictionRows"></tbody>
          </table>
        </div>
      </div>
    </section>
  </main>

  <script>
    const predictionRows = {prediction_json};
    let activeSegment = "all";

    function setTab(tabId) {{
      document.querySelectorAll(".tab").forEach(tab => tab.classList.remove("active"));
      document.querySelectorAll(".tab-button").forEach(button => button.classList.remove("active"));
      document.getElementById(tabId).classList.add("active");
      document.querySelector(`[data-tab="${{tabId}}"]`).classList.add("active");
      window.dispatchEvent(new Event("resize"));
    }}

    function formatProbability(value) {{
      return `${{(Number(value) * 100).toFixed(1)}}%`;
    }}

    function renderRows() {{
      const search = document.getElementById("sessionSearch").value.toLowerCase();
      const tbody = document.getElementById("predictionRows");
      const filtered = predictionRows.filter(row => {{
        const segmentMatch = activeSegment === "all" || row.probability_segment === activeSegment;
        const text = `${{row.user_session}} ${{row.user_id}}`.toLowerCase();
        return segmentMatch && text.includes(search);
      }}).slice(0, 200);

      tbody.innerHTML = filtered.map(row => `
        <tr>
          <td>${{row.user_session}}</td>
          <td>${{row.user_id}}</td>
          <td>${{row.session_start}}</td>
          <td>${{formatProbability(row.purchase_probability)}}</td>
          <td><span class="badge ${{row.probability_segment}}">${{row.probability_segment}}</span></td>
          <td>${{row.recommended_action}}</td>
          <td>${{row.event_count}}</td>
          <td>${{row.cart_count}}</td>
          <td>${{row.unique_products}}</td>
          <td>${{row.target_purchase}}</td>
        </tr>
      `).join("");
    }}

    document.querySelectorAll(".tab-button").forEach(button => {{
      button.addEventListener("click", () => setTab(button.dataset.tab));
    }});

    document.querySelectorAll(".segment-filter").forEach(button => {{
      button.addEventListener("click", () => {{
        document.querySelectorAll(".segment-filter").forEach(item => item.classList.remove("active"));
        button.classList.add("active");
        activeSegment = button.dataset.segment;
        renderRows();
      }});
    }});

    document.getElementById("sessionSearch").addEventListener("input", renderRows);
    renderRows();
  </script>
</body>
</html>"""

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path


if __name__ == "__main__":
    path = build_dashboard()
    print(f"Dashboard written to: {path}")
