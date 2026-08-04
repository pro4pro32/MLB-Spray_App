"""
sprayapp.py — Statcast Hit Probability Dashboard (multilingual)
===============================================================
Uruchomienie:
    streamlit run sprayapp.py

Wymagania:
    pip install streamlit pandas numpy plotly xgboost scikit-learn pyarrow

Pliki Parquet (ten sam folder co sprayapp.py lub ustaw DATA_DIR):
    statcast_raw_2015.parquet … statcast_raw_2025.parquet
"""

# ── Imports ───────────────────────────────────────────────────────────────────
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Robustly locate the repo root (the directory that contains `common/`)
# so `from common... import ...` works no matter where this page file
# actually ends up (app_pages/, repo root, etc.) — some GitHub upload
# flows flatten folder structure, which broke a hardcoded "two levels
# up" assumption here before.
_here = Path(__file__).resolve().parent
for _candidate in (_here, _here.parent, _here.parent.parent):
    if (_candidate / "common").is_dir():
        sys.path.insert(0, str(_candidate))
        break
else:
    sys.path.insert(0, str(_here.parent))  # best-effort fallback

from common.data_loader import load_years as _shared_load_years
from common.model import (
    MODEL_FEATURES, add_stand_num, safe_dropna,
    train_xgb, predict_df, train_years_excluding,
)
from common.data_loader import discover_available_years

warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR = Path(".")          # ← zmień jeśli pliki są w podfolderze
YEARS    = list(range(2015, 2026))
# Held-out test year options are discovered at runtime from the actual
# parquet files present (see main()), not assumed from this static list.

SPRAY_BIN_CENTERS = list(range(-40, 50, 10))   # -40,-30,...,40
SPRAY_BIN_LABELS  = [f"{c-5} to {c+5}" for c in SPRAY_BIN_CENTERS]

BB_TYPES_MAP   = {"GB": "ground_ball", "LD": "line_drive", "FB": "fly_ball", "PU": "popup"}
# MODEL_FEATURES now comes from common.model (single source of truth,
# shared with the Team View page).

# ─────────────────────────────────────────────────────────────────────────────
# Translations dict  (English · Polski · Español · Français · 日本語)
# ─────────────────────────────────────────────────────────────────────────────
TRANSLATIONS = {
    # ── English ──────────────────────────────────────────────────────────────
    "English": {
        "flag": "🇺🇸",
        "page_title":     "Statcast Hit Probability Dashboard",
        "header_title":   "⚾ Statcast Hit Probability Dashboard",
        "header_desc": (
            "XGBoost model trained on batted balls — compare <b>Predicted P(Hit)</b>, "
            "official <b>Statcast xBA</b> and real <b>Batting Average</b> "
            "for any combination of Exit Velocity / Launch Angle / Spray / Handedness."
        ),
        "sidebar_title":  "⚙️ Filters",
        "years_label":    "📅 Data years",
        "years_help":     "Data from selected years will be used for model training and filtering.",
        "bat_params":     "**🏏 Batted ball parameters**",
        "ev_label":       "Exit Velocity (mph)",
        "la_label":       "Launch Angle (°)",
        "spray_section":  "**📐 Spray & Type**",
        "spray_label":    "Spray Bins (10°)",
        "spray_help":     "Empty = all directions.",
        "hand_label":     "🧤 Batter handedness",
        "hand_all":       "All",
        "hand_l":         "LHB",
        "hand_r":         "RHB",
        "bbtype_label":   "BB Type",
        "bbtype_help":    "Empty = all types.",
        "hm_section":     "**🌡️ Heatmap — spray angle**",
        "hm_slider":      "Spray angle for heatmap (°)",
        "hm_slider_help": "Spray angle used to draw the contour plot.",
        "warn_no_year":   "⚠️ Select at least one year.",
        "loading_parquet":"⏳ Loading Parquet files…",
        "loading_model":  "🤖 Training XGBoost model…",
        "error_no_files": (
            "❌ No Parquet files found in: `{dir}`\n\n"
            "Make sure `statcast_raw_YYYY.parquet` files are in the same folder "
            "as `sprayapp.py`, or change `DATA_DIR`."
        ),
        "error_no_model": "❌ Cannot train model — check `is_hit` column.",
        "warn_no_obs":    "⚠️ No batted balls match the selected filters.",
        "section_metrics":"📊 Key metrics",
        "metric_obs":     "Observations",
        "metric_pred":    "Predicted P(Hit)",
        "metric_xba":     "xBA (Statcast)",
        "metric_actual":  "Actual BA",
        "metric_auc":     "Model AUC",
        "info_model": (
            "Model trained on <b>{n}</b> batted balls ({years}). "
            "Features: launch_speed, launch_angle, spray_angle, stand. "
            "Delta = Predicted/xBA − Actual BA."
        ),
        "section_heatmap":   "🌡️ Heatmap & Hit distribution",
        "no_events_col":     "No hit-type data (column `events` missing).",
        "section_spray":     "🗺️ Hits by spray bin",
        "section_comparison":"📈 Predicted vs Actual vs xBA",
        "not_enough_data":   "Not enough data for comparison chart.",
        "section_table":     "📋 Sample batted balls",
        "table_caption":     "Showing {n_show} of {n_obs:,} rows matching filters. Sorted by EV descending.",
        "expander_imp":      "🔍 XGBoost Feature Importance",
        "imp_title":         "XGBoost Feature Importance",
        "imp_x":             "Importance (gain)",
        "contour_title":     "Hit Probability — spray ≈{angle:.0f}°",
        "contour_x":         "Exit Velocity (mph)",
        "contour_y":         "Launch Angle (°)",
        "comp_title":        "Predicted vs Actual vs xBA (binned by EV)",
        "comp_x":            "Exit Velocity (mph)",
        "comp_y":            "Probability",
        "leg_actual":        "Actual BA",
        "leg_pred":          "Predicted XGB",
        "leg_xba":           "xBA (Statcast)",
        "scatter_title":     "Sample of {n} batted balls — color = P(Hit XGB)",
        "pie_title":         "Hit type distribution",
        "pie_center":        "Hits",
        "spray_title":       "Hits by spray bin and type",
        "spray_x":           "Spray Bin (°)",
        "spray_y":           "Hit type",
        "spray_color":       "Count",
        "footer": (
            "Data: Baseball Savant / Statcast. "
            "Model: XGBoost (launch_speed, launch_angle, spray_angle, stand). "
            "xBA: estimated_ba_using_speedangle per MLB."
        ),
        "missing_years": "Missing files for: {years}",
    },

    # ── Polski ────────────────────────────────────────────────────────────────
    "Polski": {
        "flag": "🇵🇱",
        "page_title":     "Statcast — Dashboard Prawdopodobieństwa Hitu",
        "header_title":   "⚾ Statcast Hit Probability Dashboard",
        "header_desc": (
            "Model XGBoost wytrenowany na batted balls — porównaj <b>Predicted P(Hit)</b>, "
            "oficjalny <b>xBA Statcast</b> i rzeczywisty <b>Batting Average</b> "
            "dla dowolnej kombinacji Exit Velocity / Launch Angle / Spray / Ręka."
        ),
        "sidebar_title":  "⚙️ Filtry",
        "years_label":    "📅 Lata danych",
        "years_help":     "Dane z wybranych lat zostaną użyte do treningu modelu i filtrowania.",
        "bat_params":     "**🏏 Parametry uderzenia**",
        "ev_label":       "Exit Velocity (mph)",
        "la_label":       "Launch Angle (°)",
        "spray_section":  "**📐 Spray & Typ**",
        "spray_label":    "Spray Bins (10°)",
        "spray_help":     "Puste = wszystkie kierunki.",
        "hand_label":     "🧤 Ręka pałkarza",
        "hand_all":       "Wszyscy",
        "hand_l":         "LHB",
        "hand_r":         "RHB",
        "bbtype_label":   "Typ uderzenia",
        "bbtype_help":    "Puste = wszystkie typy.",
        "hm_section":     "**🌡️ Heatmapa — spray angle**",
        "hm_slider":      "Spray angle do heatmapy (°)",
        "hm_slider_help": "Wartość spray angle użyta do rysowania contour plot.",
        "warn_no_year":   "⚠️ Wybierz co najmniej jeden rok.",
        "loading_parquet":"⏳ Wczytuję pliki Parquet…",
        "loading_model":  "🤖 Trenuję model XGBoost…",
        "error_no_files": (
            "❌ Nie znaleziono plików Parquet w katalogu: `{dir}`\n\n"
            "Upewnij się, że pliki `statcast_raw_YYYY.parquet` są "
            "w tym samym folderze co `sprayapp.py`, lub zmień `DATA_DIR`."
        ),
        "error_no_model": "❌ Nie można wytrenować modelu — sprawdź kolumnę `is_hit`.",
        "warn_no_obs":    "⚠️ Żadne uderzenia nie pasują do wybranych filtrów.",
        "section_metrics":"📊 Kluczowe metryki",
        "metric_obs":     "Obserwacji",
        "metric_pred":    "Predicted P(Hit)",
        "metric_xba":     "xBA (Statcast)",
        "metric_actual":  "Actual BA",
        "metric_auc":     "AUC modelu",
        "info_model": (
            "Model wytrenowany na <b>{n}</b> batted balls ({years}). "
            "Cechy: launch_speed, launch_angle, spray_angle, stand. "
            "Delta = Predicted/xBA − Actual BA."
        ),
        "section_heatmap":   "🌡️ Heatmapa i rozkład hitów",
        "no_events_col":     "Brak danych o typach hitów (kolumna `events`).",
        "section_spray":     "🗺️ Hity wg spray binu",
        "section_comparison":"📈 Predicted vs Actual vs xBA",
        "not_enough_data":   "Za mało danych do wykresu porównawczego.",
        "section_table":     "📋 Próbka uderzeń",
        "table_caption":     "Wyświetlono {n_show} z {n_obs:,} wierszy pasujących do filtrów. Sortowane po EV malejąco.",
        "expander_imp":      "🔍 Ważność cech modelu XGBoost",
        "imp_title":         "XGBoost — Ważność cech",
        "imp_x":             "Ważność (gain)",
        "contour_title":     "Prawdopodobieństwo hitu — spray ≈{angle:.0f}°",
        "contour_x":         "Exit Velocity (mph)",
        "contour_y":         "Launch Angle (°)",
        "comp_title":        "Predicted vs Actual vs xBA (binowane po EV)",
        "comp_x":            "Exit Velocity (mph)",
        "comp_y":            "Prawdopodobieństwo",
        "leg_actual":        "Actual BA",
        "leg_pred":          "Predicted XGB",
        "leg_xba":           "xBA (Statcast)",
        "scatter_title":     "Próbka {n} uderzeń — kolor = P(Hit XGB)",
        "pie_title":         "Rozkład typów hitów",
        "pie_center":        "Hity",
        "spray_title":       "Hity wg spray binu i typu",
        "spray_x":           "Spray Bin (°)",
        "spray_y":           "Typ hitu",
        "spray_color":       "Liczba",
        "footer": (
            "Dane: Baseball Savant / Statcast. "
            "Model: XGBoost (launch_speed, launch_angle, spray_angle, stand). "
            "xBA: estimated_ba_using_speedangle wg MLB."
        ),
        "missing_years": "Brak pliku dla: {years}",
    },

    # ── Español ───────────────────────────────────────────────────────────────
    "Español": {
        "flag": "🇪🇸",
        "page_title":     "Statcast — Panel de Probabilidad de Hit",
        "header_title":   "⚾ Statcast Hit Probability Dashboard",
        "header_desc": (
            "Modelo XGBoost entrenado con batted balls — compara <b>P(Hit) predicha</b>, "
            "<b>xBA oficial de Statcast</b> y el <b>Batting Average real</b> "
            "para cualquier combinación de Exit Velocity / Launch Angle / Spray / Bateo."
        ),
        "sidebar_title":  "⚙️ Filtros",
        "years_label":    "📅 Años de datos",
        "years_help":     "Los datos de los años seleccionados se usarán para entrenar el modelo y filtrar.",
        "bat_params":     "**🏏 Parámetros de bateo**",
        "ev_label":       "Exit Velocity (mph)",
        "la_label":       "Launch Angle (°)",
        "spray_section":  "**📐 Spray & Tipo**",
        "spray_label":    "Spray Bins (10°)",
        "spray_help":     "Vacío = todas las direcciones.",
        "hand_label":     "🧤 Mano del bateador",
        "hand_all":       "Todos",
        "hand_l":         "LHB",
        "hand_r":         "RHB",
        "bbtype_label":   "Tipo de bateo",
        "bbtype_help":    "Vacío = todos los tipos.",
        "hm_section":     "**🌡️ Mapa de calor — spray angle**",
        "hm_slider":      "Spray angle para mapa de calor (°)",
        "hm_slider_help": "Spray angle usado para dibujar el contour plot.",
        "warn_no_year":   "⚠️ Selecciona al menos un año.",
        "loading_parquet":"⏳ Cargando archivos Parquet…",
        "loading_model":  "🤖 Entrenando modelo XGBoost…",
        "error_no_files": (
            "❌ No se encontraron archivos Parquet en: `{dir}`\n\n"
            "Asegúrate de que los archivos `statcast_raw_YYYY.parquet` estén "
            "en la misma carpeta que `sprayapp.py`, o cambia `DATA_DIR`."
        ),
        "error_no_model": "❌ No se puede entrenar el modelo — verifica la columna `is_hit`.",
        "warn_no_obs":    "⚠️ Ningún bateo coincide con los filtros seleccionados.",
        "section_metrics":"📊 Métricas clave",
        "metric_obs":     "Observaciones",
        "metric_pred":    "P(Hit) predicha",
        "metric_xba":     "xBA (Statcast)",
        "metric_actual":  "BA real",
        "metric_auc":     "AUC del modelo",
        "info_model": (
            "Modelo entrenado con <b>{n}</b> batted balls ({years}). "
            "Variables: launch_speed, launch_angle, spray_angle, stand. "
            "Delta = Predicha/xBA − BA real."
        ),
        "section_heatmap":   "🌡️ Mapa de calor y distribución de hits",
        "no_events_col":     "Sin datos de tipo de hit (columna `events` ausente).",
        "section_spray":     "🗺️ Hits por spray bin",
        "section_comparison":"📈 Predicho vs Real vs xBA",
        "not_enough_data":   "Datos insuficientes para el gráfico comparativo.",
        "section_table":     "📋 Muestra de bateos",
        "table_caption":     "Mostrando {n_show} de {n_obs:,} filas que coinciden con los filtros. Ordenado por EV descendente.",
        "expander_imp":      "🔍 Importancia de variables XGBoost",
        "imp_title":         "XGBoost — Importancia de variables",
        "imp_x":             "Importancia (gain)",
        "contour_title":     "Probabilidad de hit — spray ≈{angle:.0f}°",
        "contour_x":         "Exit Velocity (mph)",
        "contour_y":         "Launch Angle (°)",
        "comp_title":        "Predicho vs Real vs xBA (agrupado por EV)",
        "comp_x":            "Exit Velocity (mph)",
        "comp_y":            "Probabilidad",
        "leg_actual":        "BA real",
        "leg_pred":          "Predicho XGB",
        "leg_xba":           "xBA (Statcast)",
        "scatter_title":     "Muestra de {n} bateos — color = P(Hit XGB)",
        "pie_title":         "Distribución de tipos de hit",
        "pie_center":        "Hits",
        "spray_title":       "Hits por spray bin y tipo",
        "spray_x":           "Spray Bin (°)",
        "spray_y":           "Tipo de hit",
        "spray_color":       "Cantidad",
        "footer": (
            "Datos: Baseball Savant / Statcast. "
            "Modelo: XGBoost (launch_speed, launch_angle, spray_angle, stand). "
            "xBA: estimated_ba_using_speedangle según MLB."
        ),
        "missing_years": "Archivos faltantes para: {years}",
    },

    # ── Français ──────────────────────────────────────────────────────────────
    "Français": {
        "flag": "🇫🇷",
        "page_title":     "Statcast — Tableau de bord probabilité de hit",
        "header_title":   "⚾ Statcast Hit Probability Dashboard",
        "header_desc": (
            "Modèle XGBoost entraîné sur des batted balls — comparez la <b>P(Hit) prédite</b>, "
            "le <b>xBA officiel Statcast</b> et la <b>moyenne au bâton réelle</b> "
            "pour toute combinaison Exit Velocity / Launch Angle / Spray / Latéralité."
        ),
        "sidebar_title":  "⚙️ Filtres",
        "years_label":    "📅 Années de données",
        "years_help":     "Les données des années sélectionnées seront utilisées pour l'entraînement et le filtrage.",
        "bat_params":     "**🏏 Paramètres de frappe**",
        "ev_label":       "Exit Velocity (mph)",
        "la_label":       "Launch Angle (°)",
        "spray_section":  "**📐 Spray & Type**",
        "spray_label":    "Spray Bins (10°)",
        "spray_help":     "Vide = toutes les directions.",
        "hand_label":     "🧤 Latéralité du frappeur",
        "hand_all":       "Tous",
        "hand_l":         "LHB",
        "hand_r":         "RHB",
        "bbtype_label":   "Type de frappe",
        "bbtype_help":    "Vide = tous les types.",
        "hm_section":     "**🌡️ Carte de chaleur — spray angle**",
        "hm_slider":      "Spray angle pour la carte de chaleur (°)",
        "hm_slider_help": "Spray angle utilisé pour le contour plot.",
        "warn_no_year":   "⚠️ Sélectionnez au moins une année.",
        "loading_parquet":"⏳ Chargement des fichiers Parquet…",
        "loading_model":  "🤖 Entraînement du modèle XGBoost…",
        "error_no_files": (
            "❌ Aucun fichier Parquet trouvé dans : `{dir}`\n\n"
            "Assurez-vous que les fichiers `statcast_raw_YYYY.parquet` se trouvent "
            "dans le même dossier que `sprayapp.py`, ou modifiez `DATA_DIR`."
        ),
        "error_no_model": "❌ Impossible d'entraîner le modèle — vérifiez la colonne `is_hit`.",
        "warn_no_obs":    "⚠️ Aucune frappe ne correspond aux filtres sélectionnés.",
        "section_metrics":"📊 Métriques clés",
        "metric_obs":     "Observations",
        "metric_pred":    "P(Hit) prédite",
        "metric_xba":     "xBA (Statcast)",
        "metric_actual":  "Moyenne réelle",
        "metric_auc":     "AUC du modèle",
        "info_model": (
            "Modèle entraîné sur <b>{n}</b> batted balls ({years}). "
            "Variables : launch_speed, launch_angle, spray_angle, stand. "
            "Delta = Prédit/xBA − Réel."
        ),
        "section_heatmap":   "🌡️ Carte de chaleur et distribution des hits",
        "no_events_col":     "Pas de données sur les types de hits (colonne `events` absente).",
        "section_spray":     "🗺️ Hits par spray bin",
        "section_comparison":"📈 Prédit vs Réel vs xBA",
        "not_enough_data":   "Données insuffisantes pour le graphique comparatif.",
        "section_table":     "📋 Échantillon de frappes",
        "table_caption":     "Affichage de {n_show} sur {n_obs:,} lignes. Triées par EV décroissant.",
        "expander_imp":      "🔍 Importance des variables XGBoost",
        "imp_title":         "XGBoost — Importance des variables",
        "imp_x":             "Importance (gain)",
        "contour_title":     "Probabilité de hit — spray ≈{angle:.0f}°",
        "contour_x":         "Exit Velocity (mph)",
        "contour_y":         "Launch Angle (°)",
        "comp_title":        "Prédit vs Réel vs xBA (groupé par EV)",
        "comp_x":            "Exit Velocity (mph)",
        "comp_y":            "Probabilité",
        "leg_actual":        "Moyenne réelle",
        "leg_pred":          "Prédit XGB",
        "leg_xba":           "xBA (Statcast)",
        "scatter_title":     "Échantillon de {n} frappes — couleur = P(Hit XGB)",
        "pie_title":         "Répartition des types de hits",
        "pie_center":        "Hits",
        "spray_title":       "Hits par spray bin et type",
        "spray_x":           "Spray Bin (°)",
        "spray_y":           "Type de hit",
        "spray_color":       "Nombre",
        "footer": (
            "Données : Baseball Savant / Statcast. "
            "Modèle : XGBoost (launch_speed, launch_angle, spray_angle, stand). "
            "xBA : estimated_ba_using_speedangle selon MLB."
        ),
        "missing_years": "Fichiers manquants pour : {years}",
    },

    # ── 日本語 ────────────────────────────────────────────────────────────────
    "日本語": {
        "flag": "🇯🇵",
        "page_title":     "Statcast ヒット確率ダッシュボード",
        "header_title":   "⚾ Statcast ヒット確率ダッシュボード",
        "header_desc": (
            "バテッドボールで学習したXGBoostモデル — <b>予測P(ヒット)</b>、"
            "公式<b>Statcast xBA</b>、実際の<b>打率</b>を"
            "任意のEV・LA・スプレー・打席の組み合わせで比較できます。"
        ),
        "sidebar_title":  "⚙️ フィルター",
        "years_label":    "📅 データ年度",
        "years_help":     "選択した年のデータでモデルを学習し、フィルタリングします。",
        "bat_params":     "**🏏 打球パラメータ**",
        "ev_label":       "打球速度 Exit Velocity (mph)",
        "la_label":       "打球角度 Launch Angle (°)",
        "spray_section":  "**📐 スプレー＆タイプ**",
        "spray_label":    "スプレービン（10°刻み）",
        "spray_help":     "未選択 = 全方向。",
        "hand_label":     "🧤 打者の利き手",
        "hand_all":       "全員",
        "hand_l":         "左打者 (LHB)",
        "hand_r":         "右打者 (RHB)",
        "bbtype_label":   "打球タイプ",
        "bbtype_help":    "未選択 = 全タイプ。",
        "hm_section":     "**🌡️ ヒートマップ — スプレー角度**",
        "hm_slider":      "ヒートマップ用スプレー角度 (°)",
        "hm_slider_help": "コンタープロットに使用するスプレー角度。",
        "warn_no_year":   "⚠️ 少なくとも1年を選択してください。",
        "loading_parquet":"⏳ Parquetファイルを読み込み中…",
        "loading_model":  "🤖 XGBoostモデルを学習中…",
        "error_no_files": (
            "❌ Parquetファイルが見つかりません: `{dir}`\n\n"
            "`statcast_raw_YYYY.parquet` ファイルを `sprayapp.py` と同じフォルダに置くか、"
            "`DATA_DIR` を変更してください。"
        ),
        "error_no_model": "❌ モデルを学習できません — `is_hit` 列を確認してください。",
        "warn_no_obs":    "⚠️ 選択したフィルターに一致する打球がありません。",
        "section_metrics":"📊 主要指標",
        "metric_obs":     "サンプル数",
        "metric_pred":    "予測P(ヒット)",
        "metric_xba":     "xBA (Statcast)",
        "metric_actual":  "実際の打率",
        "metric_auc":     "モデルAUC",
        "info_model": (
            "<b>{n}</b>件のバテッドボールで学習（{years}）。"
            "特徴量: launch_speed, launch_angle, spray_angle, stand。"
            "Δ = 予測/xBA − 実際の打率。"
        ),
        "section_heatmap":   "🌡️ ヒートマップとヒット分布",
        "no_events_col":     "ヒットタイプデータなし（`events` 列が存在しません）。",
        "section_spray":     "🗺️ スプレービン別ヒット",
        "section_comparison":"📈 予測 vs 実際 vs xBA",
        "not_enough_data":   "比較グラフを作成するためのデータが不足しています。",
        "section_table":     "📋 打球サンプル",
        "table_caption":     "フィルターに一致する {n_obs:,} 件中 {n_show} 件を表示。EVの降順。",
        "expander_imp":      "🔍 XGBoost 特徴量の重要度",
        "imp_title":         "XGBoost — 特徴量の重要度",
        "imp_x":             "重要度 (gain)",
        "contour_title":     "ヒット確率 — スプレー ≈{angle:.0f}°",
        "contour_x":         "打球速度 (mph)",
        "contour_y":         "打球角度 (°)",
        "comp_title":        "予測 vs 実際 vs xBA（EVビン別）",
        "comp_x":            "打球速度 (mph)",
        "comp_y":            "確率",
        "leg_actual":        "実際の打率",
        "leg_pred":          "予測 XGB",
        "leg_xba":           "xBA (Statcast)",
        "scatter_title":     "{n}件の打球サンプル — 色 = P(ヒット XGB)",
        "pie_title":         "ヒットタイプの分布",
        "pie_center":        "ヒット",
        "spray_title":       "スプレービン別・タイプ別ヒット",
        "spray_x":           "スプレービン (°)",
        "spray_y":           "ヒットタイプ",
        "spray_color":       "件数",
        "footer": (
            "データ: Baseball Savant / Statcast。"
            "モデル: XGBoost (launch_speed, launch_angle, spray_angle, stand)。"
            "xBA: estimated_ba_using_speedangle（MLB基準）。"
        ),
        "missing_years": "ファイルが見つからない年度: {years}",
    },
}

# ── New keys for the leave-one-season-out split (added on top of the
# original TRANSLATIONS above so every existing key stays untouched). ──
_EXTRA_TR = {
    "English": dict(
        train_locked_badge="🔁 Leave-one-season-out: trains on every other available season, evaluates on the one you pick below.",
        apply_year_label="🗓️ Held-out season to evaluate",
        apply_year_help="The model retrains on every available season EXCEPT this one, then is scored on this one — a genuine out-of-sample test for whichever year you pick.",
        metric_auc_oos="AUC (held-out season)",
        metric_auc_in="AUC (in-sample test)",
        warn_no_apply_year="⚠️ Need at least 2 seasons of data (one to hold out, one to train on).",
        info_model_v2=(
            "Model trained on <b>{n_train:,}</b> batted balls from every available season except {apply_year} ({train_years}). "
            "Evaluated on the held-out <b>{apply_year}</b> season ({n_apply:,} batted balls it never trained on). "
            "In-sample test AUC: <b>{auc_in:.4f}</b> · Held-out season AUC: <b>{auc_oos}</b>."
        ),
    ),
    "Polski": dict(
        train_locked_badge="🔁 Leave-one-season-out: model trenuje się na wszystkich innych dostępnych sezonach, a ocenia na tym, który wybierzesz poniżej.",
        apply_year_label="🗓️ Sezon wyłączony z treningu (do oceny)",
        apply_year_help="Model trenuje się na wszystkich dostępnych sezonach OPRÓCZ tego, a potem jest oceniany na nim — prawdziwy test out-of-sample dla dowolnie wybranego roku.",
        metric_auc_oos="AUC (sezon wyłączony)",
        metric_auc_in="AUC (test in-sample)",
        warn_no_apply_year="⚠️ Potrzeba co najmniej 2 sezonów danych (jeden do wyłączenia, jeden do treningu).",
        info_model_v2=(
            "Model wytrenowany na <b>{n_train:,}</b> uderzeniach ze wszystkich dostępnych sezonów oprócz {apply_year} ({train_years}). "
            "Oceniany na wyłączonym sezonie <b>{apply_year}</b> ({n_apply:,} uderzeń, których nigdy nie widział). "
            "AUC in-sample (test): <b>{auc_in:.4f}</b> · AUC sezonu wyłączonego: <b>{auc_oos}</b>."
        ),
    ),
    "Español": dict(
        train_locked_badge="🔁 Leave-one-season-out: el modelo entrena con todas las demás temporadas disponibles y se evalúa en la que elijas abajo.",
        apply_year_label="🗓️ Temporada excluida (para evaluar)",
        apply_year_help="El modelo entrena con todas las temporadas disponibles EXCEPTO esta, y luego se evalúa en ella — una prueba real fuera de muestra para cualquier año que elijas.",
        metric_auc_oos="AUC (temporada excluida)",
        metric_auc_in="AUC (prueba in-sample)",
        warn_no_apply_year="⚠️ Se necesitan al menos 2 temporadas de datos (una para excluir, otra para entrenar).",
        info_model_v2=(
            "Modelo entrenado con <b>{n_train:,}</b> bateos de todas las temporadas disponibles excepto {apply_year} ({train_years}). "
            "Evaluado en la temporada excluida <b>{apply_year}</b> ({n_apply:,} bateos nunca vistos). "
            "AUC in-sample (test): <b>{auc_in:.4f}</b> · AUC temporada excluida: <b>{auc_oos}</b>."
        ),
    ),
    "Français": dict(
        train_locked_badge="🔁 Leave-one-season-out : le modèle s'entraîne sur toutes les autres saisons disponibles et est évalué sur celle que vous choisissez ci-dessous.",
        apply_year_label="🗓️ Saison exclue (à évaluer)",
        apply_year_help="Le modèle s'entraîne sur toutes les saisons disponibles SAUF celle-ci, puis est évalué dessus — un vrai test hors échantillon pour l'année de votre choix.",
        metric_auc_oos="AUC (saison exclue)",
        metric_auc_in="AUC (test in-sample)",
        warn_no_apply_year="⚠️ Il faut au moins 2 saisons de données (une à exclure, une pour l'entraînement).",
        info_model_v2=(
            "Modèle entraîné sur <b>{n_train:,}</b> balles frappées de toutes les saisons disponibles sauf {apply_year} ({train_years}). "
            "Évalué sur la saison exclue <b>{apply_year}</b> ({n_apply:,} balles jamais vues). "
            "AUC in-sample (test) : <b>{auc_in:.4f}</b> · AUC saison exclue : <b>{auc_oos}</b>."
        ),
    ),
    "日本語": dict(
        train_locked_badge="🔁 Leave-one-season-out方式：下で選んだシーズンを除く、利用可能な全シーズンで学習し、そのシーズンで評価します。",
        apply_year_label="🗓️ 除外して評価するシーズン",
        apply_year_help="モデルはこのシーズンを除く全ての利用可能なシーズンで学習し、その後このシーズンで評価されます — 選んだ年について真の未学習データ検証となります。",
        metric_auc_oos="AUC（除外シーズン）",
        metric_auc_in="AUC（学習内テスト）",
        warn_no_apply_year="⚠️ 最低2シーズン分のデータが必要です（除外用と学習用）。",
        info_model_v2=(
            "<b>{apply_year}</b> を除く全ての利用可能なシーズン（{train_years}）の"
            "<b>{n_train:,}</b> 件の打球で学習。"
            "除外した <b>{apply_year}</b> シーズン（{n_apply:,} 件、学習時未使用）で評価。"
            "学習内テストAUC: <b>{auc_in:.4f}</b> ・ 除外シーズンAUC: <b>{auc_oos}</b>"
        ),
    ),
}
for _lang, _keys in _EXTRA_TR.items():
    if _lang in TRANSLATIONS:
        TRANSLATIONS[_lang].update(_keys)

LANG_OPTIONS = list(TRANSLATIONS.keys())

# ── Page setup ────────────────────────────────────────────────────────────────
# NOTE: st.set_page_config() is now called ONCE in Home.py (the
# st.navigation() entry point), not per-page.

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Oswald:wght@400;600;700&family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
h1, h2, h3 { font-family: 'Oswald', sans-serif; letter-spacing: 0.03em; }

.header-bar {
    background: linear-gradient(135deg, #0d1117 0%, #1a2744 50%, #0d2137 100%);
    border-left: 5px solid #e63946;
    border-radius: 4px;
    padding: 1.4rem 1.8rem;
    margin-bottom: 1.2rem;
}
.header-bar h1 { color: #f0f4ff; margin: 0 0 0.3rem 0; font-size: 2rem; }
.header-bar p  { color: #8fa8c8; margin: 0; font-size: 0.9rem; }

[data-testid="metric-container"] {
    background: #0f1923;
    border: 1px solid #1e3050;
    border-radius: 6px;
    padding: 0.8rem 1rem;
}
[data-testid="stMetricValue"] {
    font-family: 'IBM Plex Mono', monospace !important;
    color: #57d9a3 !important;
    font-size: 1.6rem !important;
}
[data-testid="stMetricLabel"] { color: #8fa8c8 !important; font-size: 0.8rem !important; }

[data-testid="stSidebar"] {
    background: #0d1117;
    border-right: 1px solid #1e3050;
}
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] label { color: #8fa8c8 !important; }

.section-header {
    font-family: 'Oswald', sans-serif;
    font-size: 1.15rem;
    color: #c9d8f0;
    border-bottom: 2px solid #e63946;
    padding-bottom: 0.3rem;
    margin: 1.5rem 0 0.8rem 0;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}

.info-box {
    background: #0f1923;
    border: 1px solid #1e3050;
    border-left: 3px solid #457b9d;
    border-radius: 4px;
    padding: 0.7rem 1rem;
    font-size: 0.85rem;
    color: #8fa8c8;
    margin: 0.5rem 0 1rem 0;
}
</style>
""", unsafe_allow_html=True)

# ── Language selector (top of sidebar) ───────────────────────────────────────
with st.sidebar:
    lang_labels = [f"{v['flag']}  {k}" for k, v in TRANSLATIONS.items()]
    lang_choice = st.selectbox(
        "🌐 Language / Język / Idioma / Langue / 言語",
        options=lang_labels,
        index=0,   # English default
    )
    lang_key = lang_choice.split("  ", 1)[1]   # "🇵🇱  Polski" → "Polski"
    T = TRANSLATIONS[lang_key]

# ─────────────────────────────────────────────────────────────────────────────
# Data helpers
# ─────────────────────────────────────────────────────────────────────────────

# Columns we actually need — loading all columns is the #1 speed bottleneck
_NEEDED_COLS = [
    "launch_speed", "launch_angle", "spray_angle", "spray_bin_10deg",
    "stand", "bb_type", "is_hit", "events",
    "estimated_ba_using_speedangle", "player_name", "game_date",
]


def load_years(years: tuple):
    """Thin wrapper over the shared loader, kept under this name/signature
    so the rest of this page (predict_df, apply_filters, etc.) needs no
    other changes. Returns (DataFrame, missing_years)."""
    return _shared_load_years(years, tuple(_NEEDED_COLS))


# add_stand_num, safe_dropna, train_xgb, predict_df now all live in
# common/model.py — shared with the Team View page so the cached model
# is only trained once per session, no matter which page loads first.


# ─────────────────────────────────────────────────────────────────────────────
# Filtering
# ─────────────────────────────────────────────────────────────────────────────

def apply_filters(df, ev_range, la_range, spray_bins, hand, bb_types, T):
    mask = pd.Series(True, index=df.index)

    if "launch_speed" in df.columns:
        mask &= df["launch_speed"].between(*ev_range)
    if "launch_angle" in df.columns:
        mask &= df["launch_angle"].between(*la_range)

    if hand == T["hand_l"]:
        mask &= df["stand"] == "L"
    elif hand == T["hand_r"]:
        mask &= df["stand"] == "R"

    if bb_types:
        raw_vals = [BB_TYPES_MAP.get(b, b.lower()) for b in bb_types]
        if "bb_type" in df.columns:
            mask &= df["bb_type"].isin(raw_vals)

    if spray_bins and "spray_bin_10deg" in df.columns:
        centers = []
        for lbl in spray_bins:
            parts = lbl.replace(" ", "").split("to")
            lo, hi = int(parts[0]), int(parts[1])
            centers.append((lo + hi) // 2)
        mask &= df["spray_bin_10deg"].isin(centers)

    return df[mask].copy()


# ─────────────────────────────────────────────────────────────────────────────
# Plotly base theme
# ─────────────────────────────────────────────────────────────────────────────

DARK_BG   = "#0d1117"
GRID_COL  = "#1e3050"
TEXT_COL  = "#c9d8f0"

PBASE = dict(
    paper_bgcolor=DARK_BG,
    plot_bgcolor="#0f1923",
    font=dict(color=TEXT_COL, family="IBM Plex Sans"),
    xaxis=dict(gridcolor=GRID_COL, zeroline=False),
    yaxis=dict(gridcolor=GRID_COL, zeroline=False),
    legend=dict(bgcolor="#0f1923", bordercolor=GRID_COL, borderwidth=1),
)


# ─────────────────────────────────────────────────────────────────────────────
# Chart builders
# ─────────────────────────────────────────────────────────────────────────────

def fig_contour(model, ev_range, la_range, spray_val, hand, T):
    ev_arr = np.linspace(ev_range[0], ev_range[1], 40)
    la_arr = np.linspace(la_range[0], la_range[1], 40)
    EV, LA = np.meshgrid(ev_arr, la_arr)
    stand_num = 0.0 if hand == T["hand_l"] else 1.0
    X = np.column_stack([
        EV.ravel(), LA.ravel(),
        np.full(EV.size, spray_val),
        np.full(EV.size, stand_num),
    ])
    Z = model.predict_proba(X)[:, 1].reshape(EV.shape)

    fig = go.Figure(go.Contour(
        x=ev_arr, y=la_arr, z=Z,
        colorscale="RdYlGn", zmin=0, zmax=1,
        colorbar=dict(title="P(Hit)", tickfont=dict(color=TEXT_COL)),
        contours=dict(showlabels=True, labelfont=dict(size=9, color="white")),
        line=dict(width=0.5),
        hovertemplate=(
            f"{T['contour_x']}: %{{x:.1f}}<br>"
            f"{T['contour_y']}: %{{y:.1f}}°<br>"
            "P(Hit): %{z:.3f}<extra></extra>"
        ),
    ))
    fig.update_layout(
        **PBASE,
        title=dict(text=T["contour_title"].format(angle=spray_val), font=dict(size=14)),
        xaxis_title=T["contour_x"],
        yaxis_title=T["contour_y"],
        height=440,
    )
    return fig


def fig_comparison(df_pred, T):
    df_c = df_pred.copy()
    df_c["ev_bin"] = pd.cut(df_c["launch_speed"], bins=12)
    agg = df_c.groupby("ev_bin", observed=True).agg(
        actual_ba=("is_hit", "mean"),
        pred_prob=("pred_prob", "mean"),
    ).reset_index()
    if "estimated_ba_using_speedangle" in df_c.columns:
        xba = df_c.groupby("ev_bin", observed=True)["estimated_ba_using_speedangle"].mean()
        agg = agg.join(xba, on="ev_bin")
    agg["ev_mid"] = agg["ev_bin"].apply(lambda x: x.mid)
    agg = agg.dropna(subset=["ev_mid"])

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=agg["ev_mid"], y=agg["actual_ba"],
        mode="lines+markers", name=T["leg_actual"],
        line=dict(color="#4cc9f0", width=2), marker=dict(size=6),
    ))
    fig.add_trace(go.Scatter(
        x=agg["ev_mid"], y=agg["pred_prob"],
        mode="lines+markers", name=T["leg_pred"],
        line=dict(color="#57d9a3", dash="dash", width=2),
        marker=dict(size=6, symbol="diamond"),
    ))
    if "estimated_ba_using_speedangle" in agg.columns:
        fig.add_trace(go.Scatter(
            x=agg["ev_mid"], y=agg["estimated_ba_using_speedangle"],
            mode="lines+markers", name=T["leg_xba"],
            line=dict(color="#ffb703", dash="dot", width=2),
            marker=dict(size=6, symbol="triangle-up"),
        ))
    fig.update_layout(
        **PBASE,
        xaxis_title=T["comp_x"], yaxis_title=T["comp_y"],
        title=dict(text=T["comp_title"], font=dict(size=14)),
        height=380,
    )
    return fig


def fig_pie(df, T):
    hits = df[df["is_hit"] == 1]
    if "events" not in hits.columns or len(hits) == 0:
        return None
    event_map = {"single": "Single", "double": "Double", "triple": "Triple", "home_run": "HR"}
    counts = {v: int((hits["events"] == k).sum()) for k, v in event_map.items()}
    total  = sum(counts.values())
    if total == 0:
        return None

    fig = go.Figure(go.Pie(
        labels=list(counts.keys()),
        values=list(counts.values()),
        marker=dict(
            colors=["#4cc9f0", "#57d9a3", "#ffb703", "#e63946"],
            line=dict(color=DARK_BG, width=2),
        ),
        textfont=dict(family="IBM Plex Mono", size=13),
        hovertemplate="%{label}: %{value} (%{percent})<extra></extra>",
        hole=0.42,
    ))
    fig.add_annotation(
        text=f"<b>{total}</b><br>{T['pie_center']}",
        x=0.5, y=0.5, showarrow=False,
        font=dict(size=14, color=TEXT_COL, family="IBM Plex Mono"),
    )
    fig.update_layout(
        **PBASE,
        title=dict(text=T["pie_title"], font=dict(size=14)),
        height=340, margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def fig_spray_heatmap(df, T):
    if "spray_bin_10deg" not in df.columns or "events" not in df.columns:
        return None
    event_map = {"single": "1B", "double": "2B", "triple": "3B", "home_run": "HR"}
    df_h = df[df["is_hit"] == 1].copy()
    df_h["hit_type"] = df_h["events"].map(event_map)
    df_h = df_h.dropna(subset=["hit_type", "spray_bin_10deg"])
    if df_h.empty:
        return None

    pivot = (
        df_h.groupby(["spray_bin_10deg", "hit_type"], observed=True)
            .size().unstack(fill_value=0)
            .reindex(columns=["1B", "2B", "3B", "HR"], fill_value=0)
    )
    fig = px.imshow(
        pivot.T,
        color_continuous_scale="Blues",
        aspect="auto",
        labels={"x": T["spray_x"], "y": T["spray_y"], "color": T["spray_color"]},
        title=T["spray_title"],
    )
    fig.update_layout(**PBASE, height=280, margin=dict(l=60, r=30, t=50, b=50))
    return fig


def fig_scatter(df_pred, T, n_sample=600):
    df_s = df_pred.dropna(subset=["launch_speed", "launch_angle", "pred_prob"]).copy()
    if len(df_s) > n_sample:
        df_s = df_s.sample(n_sample, random_state=7)
    df_s["hit_label"] = df_s["is_hit"].map({1: "Hit", 0: "Out"})
    hover = {c: True for c in ["player_name", "events", "pred_prob", "launch_speed", "launch_angle"]
             if c in df_s.columns}
    f = px.scatter(
        df_s, x="launch_speed", y="launch_angle",
        color="pred_prob", symbol="hit_label",
        color_continuous_scale="RdYlGn", range_color=[0, 1],
        hover_data=hover,
        labels={"launch_speed": T["contour_x"], "launch_angle": T["contour_y"], "pred_prob": "P(Hit)"},
        title=T["scatter_title"].format(n=n_sample),
    )
    f.update_layout(
        **PBASE, height=400,
        coloraxis_colorbar=dict(title="P(Hit)", tickfont=dict(color=TEXT_COL)),
    )
    f.update_traces(marker=dict(size=6, opacity=0.75, line=dict(width=0.3, color=DARK_BG)))
    return f


def fig_importance(model, T):
    feat_df = pd.DataFrame({
        "Feature": MODEL_FEATURES,
        "Importance": model.feature_importances_,
    }).sort_values("Importance", ascending=True)

    fig = go.Figure(go.Bar(
        x=feat_df["Importance"], y=feat_df["Feature"],
        orientation="h",
        marker=dict(color="#57d9a3", line=dict(width=0)),
    ))
    fig.update_layout(
        **PBASE,
        xaxis_title=T["imp_x"],
        title=T["imp_title"],
        height=230,
        margin=dict(l=110, r=30, t=40, b=40),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Section header helper
# ─────────────────────────────────────────────────────────────────────────────

def sh(label: str):
    st.markdown(f'<div class="section-header">{label}</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # ── Header ────────────────────────────────────────────────────────────────
    st.markdown(f"""
    <div class="header-bar">
        <h1>{T["header_title"]}</h1>
        <p>{T["header_desc"]}</p>
    </div>
    """, unsafe_allow_html=True)

    available_years = discover_available_years()
    if len(available_years) < 2:
        st.warning(T["warn_no_apply_year"])
        st.stop()

    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown(f"## {T['sidebar_title']}")

        st.markdown(
            f'<div class="info-box">{T["train_locked_badge"]}</div>',
            unsafe_allow_html=True,
        )
        apply_year = st.selectbox(
            T["apply_year_label"],
            options=sorted(available_years, reverse=True),
            help=T["apply_year_help"],
        )

        st.markdown("---")
        st.markdown(T["bat_params"])
        ev_range = st.slider(T["ev_label"],  70, 120,  (80, 112), step=1)
        la_range = st.slider(T["la_label"], -20,  60,   (8,  40), step=1)

        st.markdown("---")
        st.markdown(T["spray_section"])
        spray_sel = st.multiselect(
            T["spray_label"], options=SPRAY_BIN_LABELS,
            default=[], help=T["spray_help"],
        )
        hand = st.radio(
            T["hand_label"],
            [T["hand_all"], T["hand_l"], T["hand_r"]],
            horizontal=True,
        )
        bb_sel = st.multiselect(
            T["bbtype_label"], options=list(BB_TYPES_MAP.keys()),
            default=[], help=T["bbtype_help"],
        )

        st.markdown("---")
        st.markdown(T["hm_section"])
        spray_angle_hm = st.slider(
            T["hm_slider"], -45, 45, 0, step=5,
            help=T["hm_slider_help"],
        )

    # ── Leave-one-season-out: train on every year except apply_year ─────────
    train_years = train_years_excluding(apply_year, available_years)

    placeholder = st.empty()
    with placeholder.container():
        with st.spinner(T["loading_model"]):
            model, auc_in, n_train = train_xgb(train_years)

        if model is None:
            st.error(T["error_no_model"])
            st.stop()

        with st.spinner(T["loading_parquet"]):
            df_all, missing = load_years((apply_year,))

        if missing:
            st.sidebar.warning(T["missing_years"].format(years=missing))

        if df_all.empty:
            st.error(T["error_no_files"].format(dir=DATA_DIR.resolve()))
            st.stop()

        # Headline honesty check: AUC on the FULL, unfiltered held-out
        # season — computed once here (not inside apply_filters) so the
        # user's EV/LA/spray exploration filters below can't bias it.
        _req = ["launch_speed", "launch_angle", "spray_angle", "stand", "is_hit"]
        df_oos = safe_dropna(df_all, _req)
        df_oos = add_stand_num(df_oos).dropna(subset=["is_hit"])
        df_oos["is_hit"] = df_oos["is_hit"].astype(int)
        if len(df_oos) > 0:
            from sklearn.metrics import roc_auc_score
            auc_oos = roc_auc_score(
                df_oos["is_hit"].values,
                model.predict_proba(df_oos[MODEL_FEATURES].values)[:, 1],
            )
        else:
            auc_oos = None

    placeholder.empty()

    # ── Filter + predict ──────────────────────────────────────────────────────
    df_f = apply_filters(df_all, ev_range, la_range, spray_sel, hand, bb_sel, T)
    n_obs = len(df_f)
    df_f["pred_prob"] = predict_df(model, df_f)

    # ── Top metrics ───────────────────────────────────────────────────────────
    sh(T["section_metrics"])

    mean_pred  = df_f["pred_prob"].mean()
    actual_ba  = df_f["is_hit"].mean()            if "is_hit"  in df_f.columns else np.nan
    mean_xba   = (df_f["estimated_ba_using_speedangle"].mean()
                  if "estimated_ba_using_speedangle" in df_f.columns else np.nan)
    diff_model = (mean_pred - actual_ba) if not (np.isnan(mean_pred) or np.isnan(actual_ba)) else None
    diff_xba   = (mean_xba  - actual_ba) if not (np.isnan(mean_xba)  or np.isnan(actual_ba)) else None

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric(T["metric_obs"],    f"{n_obs:,}")
    m2.metric(T["metric_pred"],   f"{mean_pred:.3f}" if not np.isnan(mean_pred) else "—",
              delta=f"{diff_model:+.3f}" if diff_model is not None else None, delta_color="off")
    m3.metric(T["metric_xba"],    f"{mean_xba:.3f}"  if not np.isnan(mean_xba)  else "—",
              delta=f"{diff_xba:+.3f}"   if diff_xba   is not None else None, delta_color="off")
    m4.metric(T["metric_actual"], f"{actual_ba:.3f}"  if not np.isnan(actual_ba) else "—")
    m5.metric(T["metric_auc_oos"], f"{auc_oos:.4f}" if auc_oos is not None else "—",
              help=T["apply_year_help"])

    st.markdown(
        f'<div class="info-box">'
        + T["info_model_v2"].format(
            n_train=n_train,
            train_years=", ".join(str(y) for y in train_years),
            apply_year=apply_year,
            n_apply=len(df_oos),
            auc_in=auc_in,
            auc_oos=f"{auc_oos:.4f}" if auc_oos is not None else "—",
        )
        + "</div>",
        unsafe_allow_html=True,
    )

    if n_obs == 0:
        st.warning(T["warn_no_obs"])
        st.stop()

    # ── Contour + Pie ─────────────────────────────────────────────────────────
    sh(T["section_heatmap"])
    c1, c2 = st.columns([1.6, 1])
    with c1:
        st.plotly_chart(
            fig_contour(model, ev_range, la_range, spray_angle_hm, hand, T),
            use_container_width=True,
        )
    with c2:
        fp = fig_pie(df_f, T)
        if fp:
            st.plotly_chart(fp, use_container_width=True)
        else:
            st.info(T["no_events_col"])

    # ── Spray heatmap ─────────────────────────────────────────────────────────
    fsh = fig_spray_heatmap(df_f, T)
    if fsh:
        sh(T["section_spray"])
        st.plotly_chart(fsh, use_container_width=True)

    # ── Comparison + Scatter ──────────────────────────────────────────────────
    sh(T["section_comparison"])
    df_valid = df_f.dropna(subset=["pred_prob", "is_hit"])  # is_hit is float after coerce

    if len(df_valid) >= 10:
        st.plotly_chart(fig_comparison(df_valid, T), use_container_width=True)
        st.plotly_chart(fig_scatter(df_valid, T),    use_container_width=True)
    else:
        st.info(T["not_enough_data"])

    # ── Sample table ──────────────────────────────────────────────────────────
    sh(T["section_table"])
    desired_cols = [
        "player_name", "game_date", "year",
        "launch_speed", "launch_angle", "spray_angle", "spray_bin_10deg",
        "bb_type", "stand", "is_hit", "events",
        "estimated_ba_using_speedangle", "pred_prob",
    ]
    show_cols = [c for c in desired_cols if c in df_f.columns]
    n_show    = min(200, n_obs)
    sample_df = (
        df_f[show_cols]
        .dropna(subset=["launch_speed"])
        .sort_values("launch_speed", ascending=False)
        .head(n_show)
        .reset_index(drop=True)
    )
    float_cols = ["launch_speed", "launch_angle", "spray_angle",
                  "estimated_ba_using_speedangle", "pred_prob"]
    fmt = {c: "{:.3f}" for c in float_cols if c in sample_df.columns}
    st.dataframe(sample_df.style.format(fmt), use_container_width=True, height=420)
    st.caption(T["table_caption"].format(n_show=n_show, n_obs=n_obs))

    # ── Feature importance ────────────────────────────────────────────────────
    with st.expander(T["expander_imp"]):
        st.plotly_chart(fig_importance(model, T), use_container_width=True)

    # ── Footer ────────────────────────────────────────────────────────────────
    st.markdown("---")
    st.caption(T["footer"])


if __name__ == "__main__":
    main()
