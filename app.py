import random

import streamlit as st
from databricks.sdk import WorkspaceClient

st.set_page_config(page_title="Iris Lab", page_icon="🌸", layout="wide")

w = WorkspaceClient()  # runs as the app's service principal, so there is no token in this file

ENDPOINT_NAME = "iris-challenge"
FEATURES = ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]
LABELS = ["Sepal length", "Sepal width", "Petal length", "Petal width"]
SPECIES = {0: "setosa", 1: "versicolor", 2: "virginica"}
COLORS = {"setosa": "#8b5cf6", "versicolor": "#38bdf8", "virginica": "#f472b6"}
TITLE_COLORS = {"setosa": "#a78bfa", "versicolor": "#7dd3fc", "virginica": "#f9a8d4"}
# average of each measurement per species in the classic iris data set
AVERAGES = {
    "setosa": (5.006, 3.428, 1.462, 0.246),
    "versicolor": (5.936, 2.770, 4.260, 1.326),
    "virginica": (6.588, 2.974, 5.552, 2.026),
}
# real rows from the iris data set: four measurements plus the true species
SAMPLES = [
    (5.1, 3.5, 1.4, 0.2, "setosa"),
    (4.9, 3.0, 1.4, 0.2, "setosa"),
    (7.0, 3.2, 4.7, 1.4, "versicolor"),
    (6.4, 3.2, 4.5, 1.5, "versicolor"),
    (6.3, 3.3, 6.0, 2.5, "virginica"),
    (5.8, 2.7, 5.1, 1.9, "virginica"),
]
AXIS_MAX = 8.0  # the comparison chart runs from 0 to 8 cm

CSS = """
<style>
#MainMenu, footer {visibility: hidden;}
header[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 2rem; max-width: 1280px;}
.st-key-controls, .st-key-hero, .st-key-chart {
  background: #151730; border: 1px solid #262a4d; border-radius: 20px; padding: 24px;
}
.st-key-hero {padding: 32px;}
.st-key-hero button, .st-key-controls button {border-radius: 12px; min-height: 44px;}
h3 {font-weight: 700;}
[data-testid="stSliderThumbValue"] {color: #e8e9f5;}
</style>
"""


def html(markup: str) -> None:
    # Streamlit's markdown parser treats indented or blank lines as code, so flatten the markup first
    st.markdown(" ".join(line.strip() for line in markup.splitlines() if line.strip()), unsafe_allow_html=True)


def flower(species: str, size: int) -> str:
    c = COLORS[species]
    return f"""
    <svg viewBox="-100 -100 200 200" width="{size}" height="{size}" role="img"
         aria-label="Illustration of a {species} iris seen from above">
      <g fill="{c}">
        <ellipse cx="0" cy="-48" rx="26" ry="50"/>
        <ellipse cx="0" cy="-48" rx="26" ry="50" transform="rotate(120)"/>
        <ellipse cx="0" cy="-48" rx="26" ry="50" transform="rotate(240)"/>
      </g>
      <g fill="#ddd6fe" opacity="0.85">
        <ellipse cx="0" cy="-34" rx="14" ry="32" transform="rotate(60)"/>
        <ellipse cx="0" cy="-34" rx="14" ry="32" transform="rotate(180)"/>
        <ellipse cx="0" cy="-34" rx="14" ry="32" transform="rotate(300)"/>
      </g>
      <circle r="9" fill="#fbbf24"/>
    </svg>
    """


def pos(value: float) -> float:
    return max(0.0, min(100.0, value / AXIS_MAX * 100))


def strip_row(i: int, mine: float) -> str:
    ticks = "".join(
        f'<div style="position:absolute;left:{pos(AVERAGES[s][i]):.1f}%;top:6px;width:4px;height:16px;'
        f'margin-left:-2px;border-radius:2px;background:{COLORS[s]}"></div>'
        for s in SPECIES.values()
    )
    return f"""
    <div style="display:flex;align-items:center;gap:16px;margin-top:14px">
      <div style="width:120px;flex:none;font-size:14px;color:#b4b6d2">{LABELS[i]}</div>
      <div style="position:relative;flex:1;min-width:0;height:28px">
        <div style="position:absolute;left:0;right:0;top:13px;height:2px;background:#2a2e55"></div>
        {ticks}
        <div style="position:absolute;left:{pos(mine):.1f}%;top:4px;width:20px;height:20px;margin-left:-10px;
             border-radius:50%;border:3px solid #fff;box-sizing:border-box"></div>
      </div>
      <div style="width:40px;flex:none;text-align:right;font-weight:600;color:#fff">{mine:.1f}</div>
    </div>
    """


@st.cache_data(show_spinner=False)
def predict(values: tuple) -> str:
    # only the endpoint query is cached: the same four numbers never hit the endpoint twice
    record = dict(zip(FEATURES, values))
    resp = w.serving_endpoints.query(name=ENDPOINT_NAME, dataframe_records=[record])
    return SPECIES[int(resp.predictions[0])]


def load(sample: tuple) -> None:
    for f, v in zip(FEATURES, sample[:4]):
        st.session_state[f] = v
    st.session_state["truth"] = sample[4]


def surprise() -> None:
    load(random.choice(SAMPLES))


def sample_of(species: str) -> None:
    load(random.choice([s for s in SAMPLES if s[4] == species]))


def clear_truth() -> None:
    st.session_state["truth"] = None


# Streamlit reruns this whole script on every widget change, so values live in session_state
for f, v in zip(FEATURES, SAMPLES[0][:4]):
    st.session_state.setdefault(f, v)
st.session_state.setdefault("truth", None)

html(CSS)
html("""
<div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:12px;margin-bottom:8px">
  <div style="display:flex;align-items:center;gap:12px">
    <svg viewBox="-60 -60 120 120" width="34" height="34" aria-hidden="true">
      <g fill="#8b5cf6"><ellipse cx="0" cy="-26" rx="15" ry="28"/>
      <ellipse cx="0" cy="-26" rx="15" ry="28" transform="rotate(120)"/>
      <ellipse cx="0" cy="-26" rx="15" ry="28" transform="rotate(240)"/></g>
      <circle r="6" fill="#fbbf24"/>
    </svg>
    <span style="font-weight:700;font-size:22px;color:#fff">Iris Lab</span>
  </div>
  <div style="padding:8px 14px;border-radius:999px;background:#151730;border:1px solid #262a4d;font-size:13px;color:#b4b6d2">
    Model endpoint: iris-challenge
  </div>
</div>
""")

values = tuple(st.session_state[f] for f in FEATURES)
try:
    with st.spinner("Waking up the model. The first request after a pause takes a few seconds."):
        species = predict(values)
except Exception as e:
    st.error(f"Could not get a prediction from the endpoint: {e}")
    st.stop()

truth = st.session_state["truth"]
if truth is None:
    note = ""
elif truth == species:
    note = (
        '<div style="display:inline-block;padding:8px 14px;border-radius:999px;background:#12302a;'
        f'color:#6ee7b7;font-size:14px;font-weight:500">Real label: {truth}. The model got it right.</div>'
    )
else:
    note = (
        '<div style="display:inline-block;padding:8px 14px;border-radius:999px;background:#3a2d10;'
        f'color:#fcd34d;font-size:14px;font-weight:500">Real label: {truth}. The model said {species}.</div>'
    )

left, right = st.columns([1, 2], gap="medium")

with left:
    with st.container(key="controls"):
        st.markdown("### Measure your flower")
        for f, label in zip(FEATURES, LABELS):
            st.slider(f"{label} (cm)", 0.0, 10.0, step=0.1, format="%.1f", key=f, on_change=clear_truth)
        st.button("Surprise me with a real flower", type="primary", on_click=surprise, use_container_width=True)

with right:
    with st.container(key="hero"):
        html(f"""
        <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:24px">
          <div style="flex:1 1 260px">
            <div style="font-size:12px;letter-spacing:0.14em;font-weight:600;color:#9a9cb8">PREDICTED SPECIES</div>
            <div style="font-size:84px;line-height:1.05;font-weight:700;letter-spacing:-0.03em;
                 color:{TITLE_COLORS[species]};margin:10px 0 14px">{species.capitalize()}</div>
            {note}
          </div>
          <div style="width:240px;height:240px;border-radius:50%;display:flex;align-items:center;justify-content:center;
               background:radial-gradient(circle,#2e2563 0%,#151730 70%)">{flower(species, 200)}</div>
        </div>
        """)
        c1, c2, c3 = st.columns(3)
        for col, name in zip((c1, c2, c3), SPECIES.values()):
            col.button(f"Try a {name}", key=f"try_{name}", on_click=sample_of, args=(name,), use_container_width=True)

with st.container(key="chart"):
    legend = "".join(
        f'<span style="display:inline-flex;align-items:center;gap:6px"><span style="display:inline-block;width:4px;'
        f'height:14px;border-radius:2px;background:{COLORS[s]}"></span>{s.capitalize()} average</span>'
        for s in SPECIES.values()
    )
    rows = "".join(strip_row(i, v) for i, v in enumerate(values))
    html(f"""
    <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:baseline;gap:12px">
      <div style="font-size:20px;font-weight:700;color:#fff">Your flower vs species averages</div>
      <div style="display:flex;flex-wrap:wrap;gap:16px;font-size:13px;color:#b4b6d2">
        <span style="display:inline-flex;align-items:center;gap:6px"><span style="display:inline-block;width:14px;
          height:14px;border-radius:50%;border:3px solid #fff;box-sizing:border-box"></span>You</span>
        {legend}
      </div>
    </div>
    {rows}
    """)

st.caption("Every slider move asks the serving endpoint (a random forest registered in Unity Catalog) for the species.")
