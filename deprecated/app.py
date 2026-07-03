import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
MODELS_DIR = APP_DIR / "models"
LINEAR_MODEL_PATH = MODELS_DIR / "modelo_regresion_lineal_performance_score.pkl"
SVR_MODEL_PATH = MODELS_DIR / "modelo_svr_performance_score.pkl"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

DEFAULT_FEATURES = [
    "team_name",
    "player_role",
    "map_played",
    "match_type",
    "kills",
    "assists",
    "deaths",
    "accuracy_percent",
    "reaction_time_ms",
    "fatigue_index",
    "win_probability",
]

# Main predictors used in the interface. The remaining variables are filled with defaults.
MAIN_NUMERIC_PREDICTORS = [
    "kills",
    "assists",
    "deaths",
    "accuracy_percent",
    "reaction_time_ms",
    "fatigue_index",
    "win_probability",
]

DEFAULT_CATEGORIES = {
    "team_name": "Team Alpha",
    "player_role": "Entry Fragger",
    "map_played": "Dust Arena",
    "match_type": "Group Stage",
}

CATEGORY_OPTIONS = {
    "team_name": ["CyberX", "Phantom Squad", "Red Vortex", "Team Alpha", "Team Nova", "Titan Esports"],
    "player_role": ["Entry Fragger", "Flex", "IGL", "Sniper", "Support"],
    "map_played": ["Desert Storm", "Dust Arena", "Frozen Base", "Neon City", "Skyline"],
    "match_type": ["Final", "Group Stage", "Playoff", "Qualifier", "Semi-Final"],
}

RANDOM_RANGES = {
    "kills": (4, 30),
    "assists": (0, 20),
    "deaths": (1, 20),
    "accuracy_percent": (45.0, 95.0),
    "reaction_time_ms": (170.0, 380.0),
    "fatigue_index": (0.0, 1.0),
    "win_probability": (0.47, 1.0),
}

FIELD_LABELS = {
    "team_name": "Team",
    "player_role": "Player role",
    "map_played": "Map played",
    "match_type": "Match type",
    "kills": "Kills",
    "assists": "Assists",
    "deaths": "Deaths",
    "accuracy_percent": "Accuracy (%)",
    "reaction_time_ms": "Reaction time (ms)",
    "fatigue_index": "Fatigue index",
    "win_probability": "Win probability",
}

st.set_page_config(
    page_title="MVP Performance Lab",
    page_icon="🎮",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top left, #1b1640 0%, #0a0f1f 35%, #05070d 100%);
        color: #e7f7ff;
    }
    .hero {
        padding: 28px;
        border: 1px solid rgba(0, 245, 255, 0.35);
        border-radius: 18px;
        background: linear-gradient(135deg, rgba(18, 25, 56, .92), rgba(49, 14, 75, .82));
        box-shadow: 0 0 24px rgba(0, 245, 255, .18), inset 0 0 30px rgba(255, 0, 128, .08);
        margin-bottom: 18px;
    }
    .hero h1 {
        color: #00f5ff;
        text-shadow: 0 0 12px rgba(0, 245, 255, .65);
        font-size: 44px;
        margin-bottom: 4px;
    }
    .hero p {
        color: #d9e7ff;
        font-size: 18px;
    }
    .metric-card {
        padding: 20px;
        border-radius: 16px;
        background: rgba(10, 15, 31, .78);
        border: 1px solid rgba(255, 0, 128, .35);
        box-shadow: 0 0 18px rgba(255, 0, 128, .14);
        min-height: 125px;
    }
    .metric-card h3 {
        margin: 0 0 8px 0;
        color: #ff4fd8;
    }
    .score {
        font-size: 38px;
        font-weight: 800;
        color: #00f5ff;
        text-shadow: 0 0 12px rgba(0, 245, 255, .55);
    }
    .small-note {
        color: #a8b3d6;
        font-size: 14px;
    }
    .stButton>button {
        border: 1px solid #00f5ff;
        background: linear-gradient(90deg, #00f5ff 0%, #ff4fd8 100%);
        color: #05070d;
        font-weight: 800;
        border-radius: 12px;
    }
    div[data-testid="stMetricValue"] {
        color: #00f5ff;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_metadata() -> dict:
    if METADATA_PATH.exists():
        with open(METADATA_PATH, "r", encoding="utf-8") as file:
            return json.load(file)
    return {"features": DEFAULT_FEATURES}


@st.cache_resource
def load_models():
    missing = []
    for path in [LINEAR_MODEL_PATH, SVR_MODEL_PATH]:
        if not path.exists():
            missing.append(str(path))

    if missing:
        return None, None, missing

    linear_model = joblib.load(LINEAR_MODEL_PATH)
    svr_model = joblib.load(SVR_MODEL_PATH)
    return linear_model, svr_model, []


def generate_random_profile() -> dict:
    rng = np.random.default_rng()
    profile = {
        "team_name": rng.choice(CATEGORY_OPTIONS["team_name"]),
        "player_role": rng.choice(CATEGORY_OPTIONS["player_role"]),
        "map_played": rng.choice(CATEGORY_OPTIONS["map_played"]),
        "match_type": rng.choice(CATEGORY_OPTIONS["match_type"]),
        "kills": int(rng.integers(RANDOM_RANGES["kills"][0], RANDOM_RANGES["kills"][1] + 1)),
        "assists": int(rng.integers(RANDOM_RANGES["assists"][0], RANDOM_RANGES["assists"][1] + 1)),
        "deaths": int(rng.integers(RANDOM_RANGES["deaths"][0], RANDOM_RANGES["deaths"][1] + 1)),
        "accuracy_percent": round(float(rng.uniform(*RANDOM_RANGES["accuracy_percent"])), 2),
        "reaction_time_ms": round(float(rng.uniform(*RANDOM_RANGES["reaction_time_ms"])), 2),
        "fatigue_index": round(float(rng.uniform(*RANDOM_RANGES["fatigue_index"])), 3),
        "win_probability": round(float(rng.uniform(*RANDOM_RANGES["win_probability"])), 3),
    }
    return profile


def default_profile() -> dict:
    return {
        "team_name": DEFAULT_CATEGORIES["team_name"],
        "player_role": DEFAULT_CATEGORIES["player_role"],
        "map_played": DEFAULT_CATEGORIES["map_played"],
        "match_type": DEFAULT_CATEGORIES["match_type"],
        "kills": 18,
        "assists": 6,
        "deaths": 10,
        "accuracy_percent": 72.5,
        "reaction_time_ms": 245.0,
        "fatigue_index": 0.35,
        "win_probability": 0.68,
    }


def build_input_dataframe(profile: dict, feature_order: list[str]) -> pd.DataFrame:
    row = {}
    for feature in feature_order:
        if feature in profile:
            row[feature] = profile[feature]
        elif feature in DEFAULT_CATEGORIES:
            row[feature] = DEFAULT_CATEGORIES[feature]
        else:
            row[feature] = 0
    return pd.DataFrame([row], columns=feature_order)


def render_profile_editor(profile: dict) -> dict:
    st.subheader("🎯 Player input")
    st.caption("Solo se muestran los predictores principales usados para estimar el rendimiento.")

    col1, col2 = st.columns(2)

    with col1:
        team_name = st.selectbox(
            FIELD_LABELS["team_name"],
            CATEGORY_OPTIONS["team_name"],
            index=CATEGORY_OPTIONS["team_name"].index(profile["team_name"]),
        )
        player_role = st.selectbox(
            FIELD_LABELS["player_role"],
            CATEGORY_OPTIONS["player_role"],
            index=CATEGORY_OPTIONS["player_role"].index(profile["player_role"]),
        )
        map_played = st.selectbox(
            FIELD_LABELS["map_played"],
            CATEGORY_OPTIONS["map_played"],
            index=CATEGORY_OPTIONS["map_played"].index(profile["map_played"]),
        )
        match_type = st.selectbox(
            FIELD_LABELS["match_type"],
            CATEGORY_OPTIONS["match_type"],
            index=CATEGORY_OPTIONS["match_type"].index(profile["match_type"]),
        )

    with col2:
        kills = st.number_input(FIELD_LABELS["kills"], min_value=0, max_value=60, value=int(profile["kills"]), step=1)
        assists = st.number_input(FIELD_LABELS["assists"], min_value=0, max_value=60, value=int(profile["assists"]), step=1)
        deaths = st.number_input(FIELD_LABELS["deaths"], min_value=0, max_value=60, value=int(profile["deaths"]), step=1)
        accuracy_percent = st.number_input(
            FIELD_LABELS["accuracy_percent"],
            min_value=0.0,
            max_value=100.0,
            value=float(profile["accuracy_percent"]),
            step=0.1,
        )
        reaction_time_ms = st.number_input(
            FIELD_LABELS["reaction_time_ms"],
            min_value=50.0,
            max_value=700.0,
            value=float(profile["reaction_time_ms"]),
            step=1.0,
        )
        fatigue_index = st.slider(
            FIELD_LABELS["fatigue_index"],
            min_value=0.0,
            max_value=1.0,
            value=float(profile["fatigue_index"]),
            step=0.01,
        )
        win_probability = st.slider(
            FIELD_LABELS["win_probability"],
            min_value=0.0,
            max_value=1.0,
            value=float(profile["win_probability"]),
            step=0.01,
        )

    return {
        "team_name": team_name,
        "player_role": player_role,
        "map_played": map_played,
        "match_type": match_type,
        "kills": kills,
        "assists": assists,
        "deaths": deaths,
        "accuracy_percent": accuracy_percent,
        "reaction_time_ms": reaction_time_ms,
        "fatigue_index": fatigue_index,
        "win_probability": win_probability,
    }


st.markdown(
    """
    <div class="hero">
        <h1>🎮 MVP Performance Lab</h1>
        <p>Calcula el <b>performance_score</b> con el modelo lineal y compáralo con la predicción del modelo <b>SVR</b>.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

metadata = load_metadata()
feature_order = metadata.get("features", DEFAULT_FEATURES)
linear_model, svr_model, missing_models = load_models()

if missing_models:
    st.error("No se encontraron los modelos entrenados.")
    st.write("Copia estos archivos dentro de la carpeta `models/` junto a `app.py`:")
    for missing in missing_models:
        st.code(missing)
    st.stop()

if "profile" not in st.session_state:
    st.session_state.profile = default_profile()

left, right = st.columns([1, 1])
with left:
    if st.button("🎲 Generar sample gamer"):
        st.session_state.profile = generate_random_profile()
        st.rerun()
with right:
    if st.button("♻️ Restaurar valores base"):
        st.session_state.profile = default_profile()
        st.rerun()

profile = render_profile_editor(st.session_state.profile)
input_df = build_input_dataframe(profile, feature_order)

st.markdown("---")

if st.button("⚡ Calcular performance"):
    linear_prediction = float(linear_model.predict(input_df)[0])
    svr_prediction = float(svr_model.predict(input_df)[0])
    difference = abs(linear_prediction - svr_prediction)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            f"""
            <div class="metric-card">
                <h3>Score lineal</h3>
                <div class="score">{linear_prediction:.2f}</div>
                <div class="small-note">Aproximación de fórmula interna del performance_score.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""
            <div class="metric-card">
                <h3>Predicción SVR</h3>
                <div class="score">{svr_prediction:.2f}</div>
                <div class="small-note">Modelo seleccionado para predicción general.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f"""
            <div class="metric-card">
                <h3>Diferencia</h3>
                <div class="score">{difference:.2f}</div>
                <div class="small-note">Distancia entre fórmula lineal y predicción SVR.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.expander("Ver registro enviado al modelo"):
        st.dataframe(input_df, use_container_width=True)

st.markdown("---")
st.caption(
    "El modelo lineal se interpreta como referencia analítica porque obtuvo R² casi perfecto. "
    "El SVR se usa como modelo predictivo alternativo por su alto desempeño sin depender de un ajuste lineal perfecto."
)
