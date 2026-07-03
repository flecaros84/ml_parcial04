import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ============================================================
# CONFIGURACIÓN GENERAL DE RUTAS
# ============================================================

APP_DIR = Path(__file__).resolve().parent
MODELS_DIR = APP_DIR / "models"

LINEAR_MODEL_PATH = MODELS_DIR / "modelo_regresion_lineal_performance_score.pkl"
SVR_MODEL_PATH = MODELS_DIR / "modelo_svr_performance_score.pkl"
CLASSIFIER_MODEL_PATH = MODELS_DIR / "modelo_gradient_boosting_performance_level.pkl"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

# Variables usadas por los modelos entrenados.
# Este orden debe coincidir con el utilizado en el notebook.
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

# Etiquetas por defecto del modelo de clasificación.
DEFAULT_CLASSIFICATION_LABELS = ["Bajo", "Medio", "Alto"]

# Categorías base para completar registros si falta alguna variable.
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

# Rangos usados para generar perfiles aleatorios de prueba.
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
    "team_name": "Equipo",
    "player_role": "Rol del jugador",
    "map_played": "Mapa jugado",
    "match_type": "Tipo de partida",
    "kills": "Kills",
    "assists": "Assists",
    "deaths": "Deaths",
    "accuracy_percent": "Accuracy (%)",
    "reaction_time_ms": "Reaction time (ms)",
    "fatigue_index": "Fatigue index",
    "win_probability": "Win probability",
}

# ============================================================
# CONFIGURACIÓN VISUAL DE STREAMLIT
# ============================================================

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
        min-height: 130px;
    }
    .metric-card h3 {
        margin: 0 0 8px 0;
        color: #ff4fd8;
    }
    .score {
        font-size: 36px;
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

# ============================================================
# FUNCIONES DE CARGA Y PREPARACIÓN
# ============================================================


def load_metadata() -> dict:
    """Carga los metadatos del proyecto si existen."""
    if METADATA_PATH.exists():
        with open(METADATA_PATH, "r", encoding="utf-8") as file:
            return json.load(file)

    # Si no existe el archivo, se retorna una estructura mínima.
    return {"features": DEFAULT_FEATURES}


@st.cache_resource
def load_models():
    """Carga los modelos entrenados desde la carpeta models."""
    missing = []

    for path in [LINEAR_MODEL_PATH, SVR_MODEL_PATH, CLASSIFIER_MODEL_PATH]:
        if not path.exists():
            missing.append(str(path))

    if missing:
        return None, None, None, missing

    linear_model = joblib.load(LINEAR_MODEL_PATH)
    svr_model = joblib.load(SVR_MODEL_PATH)
    classifier_model = joblib.load(CLASSIFIER_MODEL_PATH)

    return linear_model, svr_model, classifier_model, []


def get_classification_metadata(metadata: dict) -> dict:
    """Obtiene los metadatos de clasificación con valores por defecto seguros."""
    classification = metadata.get("classification", {})

    return {
        "model_name": classification.get("model_name", "Gradient Boosting"),
        "features": classification.get("features", DEFAULT_FEATURES),
        "labels": classification.get("labels", DEFAULT_CLASSIFICATION_LABELS),
        "bins": classification.get("bins"),
        "metrics": classification.get("metrics", {}),
        "classifier_classes_order": classification.get("classifier_classes_order"),
    }


def get_classifier_classes(classifier_model, metadata_clf: dict) -> list[str]:
    """Recupera el orden real de clases usado por el clasificador."""
    try:
        # En este proyecto el modelo es un Pipeline con un paso llamado classifier.
        return classifier_model.named_steps["classifier"].classes_.tolist()
    except Exception:
        # Si por algún motivo no se puede leer desde el modelo, se usa metadata.
        classes_from_metadata = metadata_clf.get("classifier_classes_order")
        if classes_from_metadata:
            return classes_from_metadata
        return metadata_clf.get("labels", DEFAULT_CLASSIFICATION_LABELS)


def generate_random_profile() -> dict:
    """Genera un perfil aleatorio para probar la aplicación."""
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
    """Entrega un perfil base para inicializar los controles de la app."""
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
    """Construye un DataFrame con el mismo orden de columnas usado por el modelo."""
    row = {}

    for feature in feature_order:
        if feature in profile:
            row[feature] = profile[feature]
        elif feature in DEFAULT_CATEGORIES:
            row[feature] = DEFAULT_CATEGORIES[feature]
        else:
            row[feature] = 0

    return pd.DataFrame([row], columns=feature_order)


def score_to_performance_level(score: float, bins: list[float] | None, labels: list[str]) -> str | None:
    """Convierte un performance_score real en una categoría Bajo, Medio o Alto."""
    if not bins or len(bins) < 4:
        return None

    # pd.cut usa los mismos cortes guardados desde el notebook.
    # include_lowest=True asegura que el valor mínimo quede incluido en la primera clase.
    level = pd.cut(
        [score],
        bins=bins,
        labels=labels,
        include_lowest=True,
        right=True,
    )[0]

    if pd.isna(level):
        return "Fuera de rango"

    return str(level)


def build_probability_table(probabilities, classes_order: list[str], labels_order: list[str]) -> pd.DataFrame:
    """Construye una tabla ordenada con las probabilidades por clase."""
    probability_df = pd.DataFrame({
        "Clase": classes_order,
        "Probabilidad (%)": np.round(probabilities * 100, 2),
    })

    # Se ordena la tabla en el orden conceptual del target: Bajo, Medio, Alto.
    probability_df["Clase"] = pd.Categorical(
        probability_df["Clase"],
        categories=labels_order,
        ordered=True,
    )

    probability_df = probability_df.sort_values("Clase").reset_index(drop=True)
    probability_df["Clase"] = probability_df["Clase"].astype(str)

    return probability_df


def render_profile_editor(profile: dict) -> dict:
    """Renderiza los controles para ingresar las variables del jugador."""
    st.subheader("🎯 Datos del jugador")
    st.caption("Se muestran los predictores usados por los modelos para estimar rendimiento y nivel de desempeño.")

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


# ============================================================
# INTERFAZ PRINCIPAL
# ============================================================

st.markdown(
    """
    <div class="hero">
        <h1>🎮 MVP Performance Lab</h1>
        <p>
            Calcula el <b>performance_score</b> y predice el nivel de rendimiento
            <b>performance_level</b> con modelos de Machine Learning.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

metadata = load_metadata()
metadata_clf = get_classification_metadata(metadata)

# Se usan órdenes de columnas separados por si en el futuro difieren entre regresión y clasificación.
regression_feature_order = metadata.get("features", DEFAULT_FEATURES)
classification_feature_order = metadata_clf.get("features", DEFAULT_FEATURES)
classification_labels = metadata_clf.get("labels", DEFAULT_CLASSIFICATION_LABELS)
classification_bins = metadata_clf.get("bins")
classification_metrics = metadata_clf.get("metrics", {})

linear_model, svr_model, classifier_model, missing_models = load_models()

if missing_models:
    st.error("No se encontraron todos los modelos entrenados.")
    st.write("Copia estos archivos dentro de la carpeta `models/` junto a `app.py`:")
    for missing in missing_models:
        st.code(missing)
    st.stop()

classifier_classes_order = get_classifier_classes(classifier_model, metadata_clf)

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

# Se crean DataFrames separados, aunque actualmente usan las mismas variables.
# Esto deja la app preparada si luego los modelos usan columnas distintas.
input_regression_df = build_input_dataframe(profile, regression_feature_order)
input_classifier_df = build_input_dataframe(profile, classification_feature_order)

st.markdown("---")

st.subheader("🧪 Validación opcional")
st.caption(
    "Esta sección permite comparar la clasificación predicha contra una clasificación real calculada desde un performance_score conocido."
)

activar_validacion = st.checkbox("Comparar con performance_score real")
performance_score_real = None

if activar_validacion:
    if classification_bins:
        min_score = float(classification_bins[0])
        max_score = float(classification_bins[-1])
        default_score = float(np.mean(classification_bins[1:3]))

        performance_score_real = st.number_input(
            "performance_score real",
            min_value=min_score,
            max_value=max_score,
            value=default_score,
            step=0.01,
            format="%.2f",
        )
    else:
        st.warning(
            "No se encontraron cortes de clasificación en model_metadata.json. "
            "La comparación real vs predicha no estará disponible."
        )

st.markdown("---")

if st.button("⚡ Calcular performance"):
    # ========================================================
    # Predicción numérica de performance_score
    # ========================================================

    linear_prediction = float(linear_model.predict(input_regression_df)[0])
    svr_prediction = float(svr_model.predict(input_regression_df)[0])
    difference = abs(linear_prediction - svr_prediction)

    # ========================================================
    # Predicción categórica de performance_level
    # ========================================================

    classification_prediction = str(classifier_model.predict(input_classifier_df)[0])
    classification_probabilities = classifier_model.predict_proba(input_classifier_df)[0]

    probability_df = build_probability_table(
        probabilities=classification_probabilities,
        classes_order=classifier_classes_order,
        labels_order=classification_labels,
    )

    confidence = probability_df.loc[
        probability_df["Clase"] == classification_prediction,
        "Probabilidad (%)",
    ].iloc[0]

    # ========================================================
    # Tarjetas principales de resultados
    # ========================================================

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(
            f"""
            <div class="metric-card">
                <h3>Score lineal</h3>
                <div class="score">{linear_prediction:.2f}</div>
                <div class="small-note">Referencia analítica del performance_score.</div>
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
                <div class="small-note">Predicción numérica alternativa.</div>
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
                <div class="small-note">Distancia entre modelo lineal y SVR.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col4:
        st.markdown(
            f"""
            <div class="metric-card">
                <h3>Nivel predicho</h3>
                <div class="score">{classification_prediction}</div>
                <div class="small-note">Confianza del clasificador: {confidence:.2f}%.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # ========================================================
    # Probabilidades por clase
    # ========================================================

    col_prob, col_meta = st.columns([1.2, 1])

    with col_prob:
        st.subheader("📊 Probabilidades por clase")
        st.dataframe(probability_df, use_container_width=True)

    with col_meta:
        st.subheader("📌 Modelo clasificador")
        st.write(f"Modelo: **{metadata_clf.get('model_name', 'Gradient Boosting')}**")

        if classification_metrics:
            st.write("Métricas principales del modelo final:")
            st.write(f"- Accuracy: `{classification_metrics.get('accuracy', 'N/D')}`")
            st.write(f"- F1-score macro: `{classification_metrics.get('f1_score_macro', 'N/D')}`")
            st.write(f"- ROC AUC macro: `{classification_metrics.get('roc_auc_macro', 'N/D')}`")
        else:
            st.write("No se encontraron métricas del modelo en los metadatos.")

    # ========================================================
    # Comparación opcional contra clasificación real
    # ========================================================

    if activar_validacion and performance_score_real is not None and classification_bins:
        classification_real = score_to_performance_level(
            score=performance_score_real,
            bins=classification_bins,
            labels=classification_labels,
        )

        st.markdown("---")
        st.subheader("✅ Comparación real vs predicha")

        col_real, col_pred, col_result = st.columns(3)

        with col_real:
            st.metric("Clasificación real", classification_real)

        with col_pred:
            st.metric("Clasificación predicha", classification_prediction)

        with col_result:
            if classification_real == classification_prediction:
                st.success("Coincide")
            else:
                st.warning("No coincide")

        st.caption(
            "La clasificación real se calcula desde el performance_score ingresado usando los mismos cortes guardados desde el notebook."
        )

    # ========================================================
    # Detalle técnico de datos enviados
    # ========================================================

    with st.expander("Ver registros enviados a los modelos"):
        st.write("Registro enviado a modelos de regresión:")
        st.dataframe(input_regression_df, use_container_width=True)

        st.write("Registro enviado al modelo de clasificación:")
        st.dataframe(input_classifier_df, use_container_width=True)

st.markdown("---")
st.caption(
    "La app utiliza modelos guardados desde el notebook. "
    "El modelo de clasificación predice directamente performance_level desde las variables del jugador y la partida; "
    "no utiliza performance_score como predictor."
)
