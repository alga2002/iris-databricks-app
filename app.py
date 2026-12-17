import random
import streamlit as st
from databricks.sdk import WorkspaceClient

st.set_page_config(page_title="Iris species predictor", page_icon="🌸", layout="wide")

w = WorkspaceClient()   # runs as the app's service principal, no token in this file

ENDPOINT_NAME = "iris-challenge"
FEATURES = ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]
SPECIES = {0: "setosa", 1: "versicolor", 2: "virginica"}

# Real flowers from the iris dataset: sepal L, sepal W, petal L, petal W, true class
SAMPLES = [
    (5.1, 3.5, 1.4, 0.2, 0), (4.9, 3.0, 1.4, 0.2, 0),
    (7.0, 3.2, 4.7, 1.4, 1), (6.4, 3.2, 4.5, 1.5, 1),
    (6.3, 3.3, 6.0, 2.5, 2), (5.8, 2.7, 5.1, 1.9, 2),
]

for f in FEATURES:
    st.session_state.setdefault(f, 5.0)


@st.cache_data(show_spinner=False)
def predict(values: tuple) -> int:
    record = dict(zip(FEATURES, values))
    resp = w.serving_endpoints.query(name=ENDPOINT_NAME, dataframe_records=[record])
    return int(resp.predictions[0])


def surprise():
    *vals, label = random.choice(SAMPLES)
    for f, v in zip(FEATURES, vals):
        st.session_state[f] = v
    st.session_state["truth"] = SPECIES[label]


def clear_truth():
    st.session_state.pop("truth", None)


# ---- Sidebar: controls ----
st.sidebar.header("Flower measurements")
inputs = {
    f: st.sidebar.slider(f, 0.0, 10.0, step=0.1, key=f, on_change=clear_truth)
    for f in FEATURES
}
st.sidebar.button("🎲 Surprise me", on_click=surprise)

# ---- Main page ----
st.title("🌸 Iris species predictor")
st.caption("Move the sliders and a random forest served on Databricks predicts the species. This version is deployed from GitHub.")

try:
    with st.spinner("Asking the model (the first request after idle can take a few seconds)..."):
        class_id = predict(tuple(inputs.values()))
except Exception as e:
    st.error(f"Could not get a prediction: {e}")
    st.stop()

species = SPECIES[class_id]
col1, col2 = st.columns(2)
with col1:
    st.metric("Predicted species", species.capitalize())
    st.success(f"The model says this flower is **{species}**.")
    truth = st.session_state.get("truth")
    if truth:
        if truth == species:
            st.info(f"Real label: {truth}. The model got it right.")
        else:
            st.warning(f"Real label: {truth}. The model got it wrong.")
with col2:
    st.subheader("Your flower")
    st.dataframe(inputs, use_container_width=True)
