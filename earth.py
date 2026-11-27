import re
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn

st.set_page_config(page_title="Earthquake magnitude predictor", page_icon="🌍")


class ANN(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128), nn.LeakyReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.LeakyReLU(), nn.Dropout(0.2),
            nn.Linear(64, 32), nn.LeakyReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x)


@st.cache_resource
def load_artifacts():
    with open("quake_bundle.pkl", "rb") as f:
        prep = pickle.load(f)
    model = ANN(prep["in_dim"])
    model.load_state_dict(prep["state_dict"])
    model.eval()
    return model, prep


def clean(text):
    return re.sub(r"[^a-z\s]", " ", text.lower())


def build_features(prep, lat, lon, depth, hour, lands, country):
    columns = prep["columns"]
    row = pd.DataFrame(np.zeros((1, len(columns))), columns=columns)
    row.loc[0, "Latitude"] = lat
    row.loc[0, "Longitude"] = lon
    row.loc[0, "Depth"] = depth
    row.loc[0, "hour"] = hour

    bow = prep["cv"].transform([clean(f"{lands} {country}")])
    words = prep["cv"].get_feature_names_out()
    for idx, count in zip(bow.nonzero()[1], bow.data):
        if words[idx] in row.columns:
            row.loc[0, words[idx]] = count

    num_cols = prep["num_cols"]
    row[num_cols] = prep["scaler"].transform(row[num_cols])
    return torch.tensor(row.values.astype(np.float32))


st.title("🌍 Earthquake magnitude predictor")
st.caption("Predicts whether an earthquake is strong (magnitude 3.0 or higher) or weak.")

try:
    model, prep = load_artifacts()
except FileNotFoundError:
    st.error("quake_bundle.pkl not found. Save it from your notebook first.")
    st.stop()

col1, col2 = st.columns(2)
with col1:
    lat = st.number_input("Latitude", -90.0, 90.0, 38.2, step=0.001, format="%.3f")
    depth = st.number_input("Depth (km)", 0.0, 800.0, 7.0, step=1.0)
    lands = st.text_input("Lands", "EASTERN")
with col2:
    lon = st.number_input("Longitude", -180.0, 180.0, 38.8, step=0.001, format="%.3f")
    hour = st.slider("Hour of day", 0, 23, 12)
    country = st.text_input("Country", "TURKEY")

threshold = st.slider("Decision threshold", 0.1, 0.9, 0.5, 0.05,
                      help="Lower it to catch more strong quakes, at the cost of more false alarms.")

if st.button("Predict", type="primary"):
    x = build_features(prep, lat, lon, depth, hour, lands, country)
    with torch.no_grad():
        prob = torch.sigmoid(model(x)).item()

    label = "Strong (magnitude ≥ 3.0)" if prob >= threshold else "Weak (magnitude < 3.0)"
    st.subheader(label)
    st.metric("Probability of a strong quake", f"{prob * 100:.1f}%")
    st.progress(min(max(prob, 0.0), 1.0))

    known = set(prep["cv"].get_feature_names_out())
    typed = set(clean(f"{lands} {country}").split())
    unknown = typed - known
    if unknown:
        st.info(f"Words the model has never seen (ignored): {', '.join(sorted(unknown))}")
