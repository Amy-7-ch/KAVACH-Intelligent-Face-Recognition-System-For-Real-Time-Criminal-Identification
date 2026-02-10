import os
import base64
from datetime import datetime

import pandas as pd
import plotly.express as px

from dash import Dash, dcc, html, dash_table
from dash.dependencies import Input, Output
import dash_bootstrap_components as dbc

# ----------------- CONFIG -----------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(BASE_DIR, "logs", "detection_log.xlsx")

REFRESH_MS = 5000  # auto-refresh Excel every 5 seconds


# ----------------- DATA LOADING -----------------

def load_data():
    """
    Load detection_log.xlsx and prepare a clean DataFrame.
    Handles missing file / empty data safely.
    """
    expected_cols = [
        "Date",
        "Time",
        "Person Name",
        "Identity Type",
        "Confidence Score (%)",
        "Camera ID",
        "Alert Status",
        "Snapshot File Path",
        "Face Quality Status",
        "Risk Level",
    ]

    if not os.path.exists(LOG_PATH):
        return pd.DataFrame(columns=expected_cols)

    try:
        df = pd.read_excel(LOG_PATH, engine="openpyxl")
    except Exception as e:
        print(f"[ERROR] Could not read Excel: {e}")
        return pd.DataFrame(columns=expected_cols)

    # Ensure all expected columns exist
    for col in expected_cols:
        if col not in df.columns:
            df[col] = None

    # SAFE date/time parsing (no exceptions; invalid → NaT)
    # We assume Date in "YYYY-MM-DD" and Time in "HH:MM:SS" as written by logger
    df["Date"] = pd.to_datetime(df["Date"].astype(str), format="%Y-%m-%d", errors="coerce").dt.date
    df["Time"] = pd.to_datetime(df["Time"].astype(str), format="%H:%M:%S", errors="coerce").dt.time

    try:
        df["DateTime"] = pd.to_datetime(
            df["Date"].astype(str) + " " + df["Time"].astype(str),
            format="%Y-%m-%d %H:%M:%S",
            errors="coerce",
        )
    except Exception:
        df["DateTime"] = pd.NaT

    # Fill missing values
    df["Person Name"] = df["Person Name"].fillna("Unknown")
    df["Identity Type"] = df["Identity Type"].fillna("Unknown")
    df["Risk Level"] = df["Risk Level"].fillna("Low")
    df["Camera ID"] = df["Camera ID"].fillna("Unknown")
    df["Alert Status"] = df["Alert Status"].fillna("Not Triggered")
    df["Face Quality Status"] = df["Face Quality Status"].fillna("Unknown")

    # Normalize confidence as float
    df["Confidence Score (%)"] = pd.to_numeric(
        df["Confidence Score (%)"], errors="coerce"
    )

    # Helper flags
    df["is_criminal"] = df["Identity Type"].str.lower().eq("criminal")
    df["alert_triggered"] = df["Alert Status"].str.lower().eq("triggered")

    # Sort descending by time if present
    if "DateTime" in df.columns:
        df = df.sort_values("DateTime", ascending=False, na_position="last")

    return df


# ----------------- DASH APP SETUP -----------------

external_stylesheets = [dbc.themes.CYBORG]
app = Dash(__name__, external_stylesheets=external_stylesheets)
app.title = "Criminal Detection Intelligence Console"

app.layout = html.Div(
    className="app-shell",
    children=[
        dcc.Interval(id="interval-refresh", interval=REFRESH_MS, n_intervals=0),
        dcc.Store(id="store-data", data=[]),
        dbc.Navbar(
            dark=True,
            color="dark",
            className="shadow-sm",
            children=[
                dbc.Row(
                    align="center",
                    className="g-0",
                    children=[
                        dbc.Col(
                            html.Div(
                                "CD",
                                style={
                                    "width": "38px",
                                    "height": "38px",
                                    "borderRadius": "999px",
                                    "background": "radial-gradient(circle at 30% 30%, #5ce1e6, #3b82f6)",
                                    "display": "flex",
                                    "alignItems": "center",
                                    "justifyContent": "center",
                                    "fontWeight": "700",
                                    "marginRight": "10px",
                                },
                            ),
                            width="auto",
                        ),
                        dbc.Col(
                            html.Div(
                                [
                                    html.Div(
                                        "Criminal Detection Intelligence Console",
                                        className="navbar-brand-title",
                                        style={"fontSize": "1rem"},
                                    ),
                                    html.Small(
                                        "Live analytics from detection_log.xlsx",
                                        style={"fontSize": "0.78rem", "color": "#9ca3af"},
                                    ),
                                ]
                            ),
                            width="auto",
                        ),
                    ],
                ),
                dbc.NavbarToggler(id="navbar-toggler"),
                dbc.Row(
                    align="center",
                    className="ms-auto g-2",
                    children=[
                        dbc.Col(
                            html.Span(
                                id="last-update-text",
                                style={"fontSize": "0.78rem", "color": "#9ca3af"},
                            ),
                            width="auto",
                        ),
                        dbc.Col(
                            dbc.Badge(
                                "LIVE",
                                color="success",
                                pill=True,
                                style={"fontSize": "0.7rem"},
                            ),
                            width="auto",
                        ),
                    ],
                ),
            ],
        ),
        dbc.Container(
            fluid=True,
            className="mt-3 mb-4",
            children=[
                # Filters row
                dbc.Row(
                    className="g-3",
                    children=[
                        dbc.Col(
                            width=3,
                            children=dbc.Card(
                                body=True,
                                style={
                                    "borderRadius": "16px",
                                    "background": "radial-gradient(circle at top left, rgba(79,70,229,0.16), #020617)",
                                    "border": "1px solid rgba(15,23,42,1)",
                                    "boxShadow": "0 18px 40px rgba(0,0,0,0.55)",
                                },
                                children=[
                                    html.Div(
                                        "Date Range",
                                        style={
                                            "fontSize": "0.75rem",
                                            "textTransform": "uppercase",
                                            "letterSpacing": "0.08em",
                                            "color": "#9ca3af",
                                        },
                                    ),
                                    dcc.DatePickerRange(
                                        id="filter-date-range",
                                        minimum_nights=0,
                                        clearable=True,
                                        display_format="YYYY-MM-DD",
                                        style={"width": "100%"},
                                    ),
                                ],
                            ),
                        ),
                        dbc.Col(
                            width=3,
                            children=dbc.Card(
                                body=True,
                                style={
                                    "borderRadius": "16px",
                                    "background": "radial-gradient(circle at top left, rgba(79,70,229,0.16), #020617)",
                                    "border": "1px solid rgba(15,23,42,1)",
                                    "boxShadow": "0 18px 40px rgba(0,0,0,0.55)",
                                },
                                children=[
                                    html.Div(
                                        "Camera",
                                        style={
                                            "fontSize": "0.75rem",
                                            "textTransform": "uppercase",
                                            "letterSpacing": "0.08em",
                                            "color": "#9ca3af",
                                        },
                                    ),
                                    dcc.Dropdown(
                                        id="filter-camera",
                                        options=[],
                                        value=[],
                                        multi=True,
                                        placeholder="All cameras",
                                        style={"fontSize": "0.82rem"},
                                    ),
                                    html.Br(),
                                    html.Div(
                                        "Identity Type",
                                        style={
                                            "fontSize": "0.75rem",
                                            "textTransform": "uppercase",
                                            "letterSpacing": "0.08em",
                                            "color": "#9ca3af",
                                        },
                                    ),
                                    dcc.Dropdown(
                                        id="filter-identity",
                                        options=[
                                            {"label": "Criminal", "value": "Criminal"},
                                            {"label": "Unknown", "value": "Unknown"},
                                        ],
                                        value=["Criminal", "Unknown"],
                                        multi=True,
                                        style={"fontSize": "0.82rem"},
                                    ),
                                ],
                            ),
                        ),
                        dbc.Col(
                            width=3,
                            children=dbc.Card(
                                body=True,
                                style={
                                    "borderRadius": "16px",
                                    "background": "radial-gradient(circle at top left, rgba(79,70,229,0.16), #020617)",
                                    "border": "1px solid rgba(15,23,42,1)",
                                    "boxShadow": "0 18px 40px rgba(0,0,0,0.55)",
                                },
                                children=[
                                    html.Div(
                                        "Risk Level",
                                        style={
                                            "fontSize": "0.75rem",
                                            "textTransform": "uppercase",
                                            "letterSpacing": "0.08em",
                                            "color": "#9ca3af",
                                        },
                                    ),
                                    dcc.Dropdown(
                                        id="filter-risk",
                                        options=[
                                            {"label": "High", "value": "High"},
                                            {"label": "Medium", "value": "Medium"},
                                            {"label": "Low", "value": "Low"},
                                        ],
                                        value=["High", "Medium", "Low"],
                                        multi=True,
                                        style={"fontSize": "0.82rem"},
                                    ),
                                    html.Br(),
                                    html.Div(
                                        "Min Confidence",
                                        style={
                                            "fontSize": "0.75rem",
                                            "textTransform": "uppercase",
                                            "letterSpacing": "0.08em",
                                            "color": "#9ca3af",
                                        },
                                    ),
                                    dcc.Slider(
                                        id="filter-min-confidence",
                                        min=0,
                                        max=100,
                                        step=1,
                                        value=60,
                                        marks={
                                            0: "0%",
                                            50: "50%",
                                            75: "75%",
                                            90: "90%",
                                            100: "100%",
                                        },
                                    ),
                                    html.Div(
                                        id="filter-min-confidence-label",
                                        style={"fontSize": "0.78rem", "marginTop": "4px"},
                                    ),
                                ],
                            ),
                        ),
                        dbc.Col(
                            width=3,
                            children=dbc.Card(
                                body=True,
                                style={
                                    "borderRadius": "16px",
                                    "background": "radial-gradient(circle at top left, rgba(79,70,229,0.16), #020617)",
                                    "border": "1px solid rgba(15,23,42,1)",
                                    "boxShadow": "0 18px 40px rgba(0,0,0,0.55)",
                                },
                                children=[
                                    html.Div(
                                        "System Info",
                                        style={
                                            "fontSize": "0.75rem",
                                            "textTransform": "uppercase",
                                            "letterSpacing": "0.08em",
                                            "color": "#9ca3af",
                                        },
                                    ),
                                    html.Ul(
                                        style={
                                            "listStyle": "none",
                                            "paddingLeft": 0,
                                            "fontSize": "0.82rem",
                                            "color": "#9ca3af",
                                        },
                                        children=[
                                            html.Li("• Live auto-refresh every 5s"),
                                            html.Li("• Excel logs + snapshot evidence"),
                                            html.Li("• Filters by date, camera, identity, risk"),
                                        ],
                                    ),
                                ],
                            ),
                        ),
                    ],
                ),
                # KPI Row
                dbc.Row(
                    className="g-3 mt-3",
                    children=[
                        dbc.Col(
                            width=3,
                            children=dbc.Card(
                                body=True,
                                style={
                                    "borderRadius": "14px",
                                    "background": "radial-gradient(circle at top left, rgba(56,189,248,0.16), #020617)",
                                    "border": "1px solid rgba(15,23,42,1)",
                                    "boxShadow": "0 18px 40px rgba(0,0,0,0.55)",
                                },
                                children=[
                                    html.Div(
                                        "Total Detections",
                                        style={
                                            "fontSize": "0.75rem",
                                            "textTransform": "uppercase",
                                            "letterSpacing": "0.08em",
                                            "color": "#9ca3af",
                                        },
                                    ),
                                    html.Div(
                                        id="kpi-total",
                                        style={"fontSize": "1.6rem", "fontWeight": "700"},
                                    ),
                                    html.Div(
                                        "Rows in current view",
                                        style={"fontSize": "0.78rem", "color": "#6b7280"},
                                    ),
                                ],
                            ),
                        ),
                        dbc.Col(
                            width=3,
                            children=dbc.Card(
                                body=True,
                                style={
                                    "borderRadius": "14px",
                                    "background": "radial-gradient(circle at top left, rgba(248,113,113,0.22), #020617)",
                                    "border": "1px solid rgba(15,23,42,1)",
                                    "boxShadow": "0 18px 40px rgba(0,0,0,0.55)",
                                },
                                children=[
                                    html.Div(
                                        "Criminal Detections",
                                        style={
                                            "fontSize": "0.75rem",
                                            "textTransform": "uppercase",
                                            "letterSpacing": "0.08em",
                                            "color": "#fecaca",
                                        },
                                    ),
                                    html.Div(
                                        id="kpi-criminals",
                                        style={"fontSize": "1.6rem", "fontWeight": "700"},
                                    ),
                                    html.Div(
                                        "Identity Type = Criminal",
                                        style={"fontSize": "0.78rem", "color": "#fca5a5"},
                                    ),
                                ],
                            ),
                        ),
                        dbc.Col(
                            width=3,
                            children=dbc.Card(
                                body=True,
                                style={
                                    "borderRadius": "14px",
                                    "background": "radial-gradient(circle at top left, rgba(250,204,21,0.22), #020617)",
                                    "border": "1px solid rgba(15,23,42,1)",
                                    "boxShadow": "0 18px 40px rgba(0,0,0,0.55)",
                                },
                                children=[
                                    html.Div(
                                        "Triggered Alerts",
                                        style={
                                            "fontSize": "0.75rem",
                                            "textTransform": "uppercase",
                                            "letterSpacing": "0.08em",
                                            "color": "#fef9c3",
                                        },
                                    ),
                                    html.Div(
                                        id="kpi-alerts",
                                        style={"fontSize": "1.6rem", "fontWeight": "700"},
                                    ),
                                    html.Div(
                                        "Alert Status = Triggered",
                                        style={"fontSize": "0.78rem", "color": "#facc15"},
                                    ),
                                ],
                            ),
                        ),
                        dbc.Col(
                            width=3,
                            children=dbc.Card(
                                body=True,
                                style={
                                    "borderRadius": "14px",
                                    "background": "radial-gradient(circle at top left, rgba(56,189,248,0.22), #020617)",
                                    "border": "1px solid rgba(15,23,42,1)",
                                    "boxShadow": "0 18px 40px rgba(0,0,0,0.55)",
                                },
                                children=[
                                    html.Div(
                                        "Avg Confidence",
                                        style={
                                            "fontSize": "0.75rem",
                                            "textTransform": "uppercase",
                                            "letterSpacing": "0.08em",
                                            "color": "#bae6fd",
                                        },
                                    ),
                                    html.Div(
                                        id="kpi-avg-confidence",
                                        style={"fontSize": "1.6rem", "fontWeight": "700"},
                                    ),
                                    html.Div(
                                        "Average Confidence Score (%)",
                                        style={"fontSize": "0.78rem", "color": "#7dd3fc"},
                                    ),
                                ],
                            ),
                        ),
                    ],
                ),
                # Graphs Row
                dbc.Row(
                    className="g-3 mt-3",
                    children=[
                        dbc.Col(
                            width=4,
                            children=dbc.Card(
                                body=True,
                                style={
                                    "borderRadius": "16px",
                                    "background": "radial-gradient(circle at top left, rgba(79,70,229,0.16), #020617)",
                                    "border": "1px solid rgba(15,23,42,1)",
                                    "boxShadow": "0 18px 40px rgba(0,0,0,0.55)",
                                },
                                children=[
                                    html.Div(
                                        "Detections Over Time",
                                        style={
                                            "fontSize": "0.75rem",
                                            "textTransform": "uppercase",
                                            "letterSpacing": "0.08em",
                                            "color": "#9ca3af",
                                        },
                                    ),
                                    dcc.Graph(id="graph-time", config={"displayModeBar": False}),
                                ],
                            ),
                        ),
                        dbc.Col(
                            width=4,
                            children=dbc.Card(
                                body=True,
                                style={
                                    "borderRadius": "16px",
                                    "background": "radial-gradient(circle at top left, rgba(79,70,229,0.16), #020617)",
                                    "border": "1px solid rgba(15,23,42,1)",
                                    "boxShadow": "0 18px 40px rgba(0,0,0,0.55)",
                                },
                                children=[
                                    html.Div(
                                        "Camera & Identity",
                                        style={
                                            "fontSize": "0.75rem",
                                            "textTransform": "uppercase",
                                            "letterSpacing": "0.08em",
                                            "color": "#9ca3af",
                                        },
                                    ),
                                    dcc.Graph(id="graph-camera", config={"displayModeBar": False}),
                                ],
                            ),
                        ),
                        dbc.Col(
                            width=4,
                            children=dbc.Card(
                                body=True,
                                style={
                                    "borderRadius": "16px",
                                    "background": "radial-gradient(circle at top left, rgba(79,70,229,0.16), #020617)",
                                    "border": "1px solid rgba(15,23,42,1)",
                                    "boxShadow": "0 18px 40px rgba(0,0,0,0.55)",
                                },
                                children=[
                                    html.Div(
                                        "Risk Distribution",
                                        style={
                                            "fontSize": "0.75rem",
                                            "textTransform": "uppercase",
                                            "letterSpacing": "0.08em",
                                            "color": "#9ca3af",
                                        },
                                    ),
                                    dcc.Graph(id="graph-risk", config={"displayModeBar": False}),
                                ],
                            ),
                        ),
                    ],
                ),
                # Heatmap + Table
                dbc.Row(
                    className="g-3 mt-3",
                    children=[
                        dbc.Col(
                            width=4,
                            children=dbc.Card(
                                body=True,
                                style={
                                    "borderRadius": "16px",
                                    "background": "radial-gradient(circle at top left, rgba(79,70,229,0.16), #020617)",
                                    "border": "1px solid rgba(15,23,42,1)",
                                    "boxShadow": "0 18px 40px rgba(0,0,0,0.55)",
                                },
                                children=[
                                    html.Div(
                                        "Detections Heatmap",
                                        style={
                                            "fontSize": "0.75rem",
                                            "textTransform": "uppercase",
                                            "letterSpacing": "0.08em",
                                            "color": "#9ca3af",
                                        },
                                    ),
                                    dcc.Graph(id="graph-heatmap", config={"displayModeBar": False}),
                                ],
                            ),
                        ),
                        dbc.Col(
                            width=8,
                            children=dbc.Card(
                                body=True,
                                style={
                                    "borderRadius": "16px",
                                    "background": "radial-gradient(circle at top left, rgba(79,70,229,0.16), #020617)",
                                    "border": "1px solid rgba(15,23,42,1)",
                                    "boxShadow": "0 18px 40px rgba(0,0,0,0.55)",
                                },
                                children=[
                                    html.Div(
                                        "Detection Records",
                                        style={
                                            "fontSize": "0.75rem",
                                            "textTransform": "uppercase",
                                            "letterSpacing": "0.08em",
                                            "color": "#9ca3af",
                                        },
                                    ),
                                    dash_table.DataTable(
                                        id="detections-table",
                                        columns=[
                                            {"name": "Time", "id": "DateTimeStr"},
                                            {"name": "Person", "id": "Person Name"},
                                            {"name": "Identity", "id": "Identity Type"},
                                            {"name": "Risk", "id": "Risk Level"},
                                            {"name": "Confidence", "id": "Confidence Score (%)"},
                                            {"name": "Camera", "id": "Camera ID"},
                                            {"name": "Alert", "id": "Alert Status"},
                                            {"name": "Quality", "id": "Face Quality Status"},
                                        ],
                                        data=[],
                                        page_size=12,
                                        style_as_list_view=True,
                                        style_header={
                                            "backgroundColor": "#020617",
                                            "fontWeight": "600",
                                            "border": "1px solid #111827",
                                        },
                                        style_cell={
                                            "backgroundColor": "rgba(15,23,42,0.96)",
                                            "color": "#e5e7eb",
                                            "border": "1px solid #111827",
                                            "fontSize": "12px",
                                            "padding": "6px 8px",
                                            "whiteSpace": "normal",
                                            "height": "auto",
                                        },
                                        style_data_conditional=[
                                            {
                                                "if": {"filter_query": '{Identity Type} = "Criminal"'},
                                                "backgroundColor": "rgba(127,29,29,0.6)",
                                            },
                                            {
                                                "if": {"filter_query": '{Alert Status} = "Triggered"'},
                                                "borderLeft": "3px solid #f97316",
                                            },
                                        ],
                                        row_selectable="single",
                                    ),
                                ],
                            ),
                        ),
                    ],
                ),
            ],
        ),
    ],
)


# ----------------- CALLBACKS -----------------

@app.callback(
    Output("store-data", "data"),
    Output("last-update-text", "children"),
    Input("interval-refresh", "n_intervals"),
)
def refresh_data_callback(n):
    df = load_data()
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    return df.to_dict("records"), f"Last update: {now}"


@app.callback(
    Output("filter-camera", "options"),
    Output("filter-date-range", "start_date"),
    Output("filter-date-range", "end_date"),
    Input("store-data", "data"),
)
def init_filter_options(data):
    if not data:
        return [], None, None
    df = pd.DataFrame(data)

    # Re-parse Date from JSON strings
    df["Date"] = pd.to_datetime(df["Date"].astype(str), format="%Y-%m-%d", errors="coerce").dt.date

    if "Camera ID" in df.columns:
        cameras = sorted([c for c in df["Camera ID"].unique() if pd.notna(c)])
    else:
        cameras = []
    camera_options = [{"label": c, "value": c} for c in cameras]

    if "Date" in df.columns and not df.empty:
        min_date = df["Date"].min()
        max_date = df["Date"].max()
    else:
        min_date = None
        max_date = None

    return camera_options, min_date, max_date


@app.callback(
    Output("filter-min-confidence-label", "children"),
    Input("filter-min-confidence", "value"),
)
def update_conf_label(val):
    return f"Filtering detections ≥ {val:.0f}% confidence"


@app.callback(
    Output("kpi-total", "children"),
    Output("kpi-criminals", "children"),
    Output("kpi-alerts", "children"),
    Output("kpi-avg-confidence", "children"),
    Output("graph-time", "figure"),
    Output("graph-camera", "figure"),
    Output("graph-risk", "figure"),
    Output("graph-heatmap", "figure"),
    Output("detections-table", "data"),
    Input("store-data", "data"),
    Input("filter-date-range", "start_date"),
    Input("filter-date-range", "end_date"),
    Input("filter-camera", "value"),
    Input("filter-identity", "value"),
    Input("filter-risk", "value"),
    Input("filter-min-confidence", "value"),
)
def update_dashboard(
    data,
    start_date,
    end_date,
    camera_filter,
    identity_filter,
    risk_filter,
    min_conf,
):
    def empty_outputs(msg="No data"):
        fig = px.line(title=msg)
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.9)",
            xaxis_title=None,
            yaxis_title=None,
        )
        return "0", "0", "0", "–", fig, fig, fig, fig, []

    try:
        if not data:
            return empty_outputs("No data yet")

        df = pd.DataFrame(data)

        if df.empty:
            return empty_outputs("No data in file")

        # Re-parse Date & DateTime from JSON-serialized values
        df["Date"] = pd.to_datetime(df["Date"].astype(str), format="%Y-%m-%d", errors="coerce").dt.date
        df["Time"] = pd.to_datetime(df["Time"].astype(str), format="%H:%M:%S", errors="coerce").dt.time
        df["DateTime"] = pd.to_datetime(
            df["Date"].astype(str) + " " + df["Time"].astype(str),
            format="%Y-%m-%d %H:%M:%S",
            errors="coerce",
        )

        if "is_criminal" not in df.columns:
            df["is_criminal"] = df["Identity Type"].str.lower().eq("criminal")
        if "alert_triggered" not in df.columns:
            df["alert_triggered"] = df["Alert Status"].str.lower().eq("triggered")

        # Filters
        if start_date:
            start_d = pd.to_datetime(start_date).date()
            df = df[df["Date"] >= start_d]

        if end_date:
            end_d = pd.to_datetime(end_date).date()
            df = df[df["Date"] <= end_d]

        if camera_filter:
            df = df[df["Camera ID"].isin(camera_filter)]

        if identity_filter:
            df = df[df["Identity Type"].isin(identity_filter)]

        if risk_filter:
            df = df[df["Risk Level"].isin(risk_filter)]

        if min_conf is not None:
            df = df[df["Confidence Score (%)"] >= float(min_conf)]

        if df.empty:
            return empty_outputs("No data in filter range")

        # KPIs
        total = len(df)
        criminals = int(df["is_criminal"].sum())
        alerts = int(df["alert_triggered"].sum())
        avg_conf = df["Confidence Score (%)"].mean()
        avg_conf_str = f"{avg_conf:.1f}%" if pd.notna(avg_conf) else "–"

        # --- Time series ---
        if df["DateTime"].notna().any():
            df_time = df.copy()
            # Use 'h' to avoid FutureWarning
            df_time["Hour"] = df_time["DateTime"].dt.floor("h")
            time_series = (
                df_time.groupby(["Hour", "Identity Type"])
                .size()
                .reset_index(name="Count")
                .sort_values("Hour")
            )
            fig_time = px.line(
                time_series,
                x="Hour",
                y="Count",
                color="Identity Type",
                markers=True,
                title=None,
            )
            fig_time.update_traces(mode="lines+markers")
        else:
            fig_time = px.line(title=None)

        fig_time.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.9)",
            margin=dict(l=40, r=10, t=10, b=30),
            legend_title_text="Identity",
            xaxis_title=None,
            yaxis_title="Detections",
        )

        # --- Camera breakdown ---
        cam_df = (
            df.groupby(["Camera ID", "Identity Type"])
            .size()
            .reset_index(name="Count")
        )
        fig_camera = px.bar(
            cam_df,
            x="Camera ID",
            y="Count",
            color="Identity Type",
            barmode="group",
            title=None,
        )
        fig_camera.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.9)",
            margin=dict(l=40, r=10, t=10, b=30),
            xaxis_title="Camera",
            yaxis_title="Detections",
            legend_title_text="Identity",
        )

        # --- Risk distribution ---
        risk_df = df["Risk Level"].value_counts().reset_index()
        risk_df.columns = ["Risk Level", "Count"]
        fig_risk = px.pie(
            risk_df,
            names="Risk Level",
            values="Count",
            hole=0.4,
            title=None,
        )
        fig_risk.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            legend_title_text="Risk Level",
            margin=dict(l=10, r=10, t=10, b=10),
        )

        # --- Heatmap ---
        if df["DateTime"].notna().any():
            heat_df = df.copy()
            heat_df["Hour"] = heat_df["DateTime"].dt.hour
            heat_df["Weekday"] = heat_df["DateTime"].dt.day_name()
            heat_pivot = (
                heat_df.groupby(["Weekday", "Hour"])
                .size()
                .reset_index(name="Count")
            )
            weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            heat_pivot["Weekday"] = pd.Categorical(
                heat_pivot["Weekday"], categories=weekday_order, ordered=True
            )
            heat_pivot = heat_pivot.sort_values(["Weekday", "Hour"])

            fig_heat = px.density_heatmap(
                heat_pivot,
                x="Hour",
                y="Weekday",
                z="Count",
                color_continuous_scale="Viridis",
                title=None,
            )
        else:
            fig_heat = px.density_heatmap(title=None)

        fig_heat.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.9)",
            margin=dict(l=40, r=10, t=10, b=40),
            xaxis_title="Hour of Day",
            yaxis_title=None,
            coloraxis_colorbar_title="Detections",
        )

        # --- Table data ---
        df = df.sort_values("DateTime", ascending=False, na_position="last")

        table_df = df.copy()
        table_df["DateTimeStr"] = table_df["DateTime"].dt.strftime(
            "%Y-%m-%d %H:%M:%S"
        ).fillna("")

        cols_for_table = [
            "DateTimeStr",
            "Person Name",
            "Identity Type",
            "Risk Level",
            "Confidence Score (%)",
            "Camera ID",
            "Alert Status",
            "Face Quality Status",
            "Snapshot File Path",
        ]
        for c in cols_for_table:
            if c not in table_df.columns:
                table_df[c] = ""

        table_data = table_df[cols_for_table].head(300).to_dict("records")

        return (
            str(total),
            str(criminals),
            str(alerts),
            avg_conf_str,
            fig_time,
            fig_camera,
            fig_risk,
            fig_heat,
            table_data,
        )

    except Exception as e:
        print(f"[DASH CALLBACK ERROR] update_dashboard: {e}")
        return empty_outputs("Error in callback")


# ----------------- MAIN -----------------

if __name__ == "__main__":
    app.run(debug=True)