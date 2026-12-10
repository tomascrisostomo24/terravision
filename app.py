"""
Terravision NC — Build-to-Sell MVP
Dashboard local en Streamlit para evaluación de lotes en Carolina del Norte
bajo el modelo Construir para Vender (Build-to-Sell) con veredicto automático
GO / PRECAUCIÓN / NO-GO, Ciclo de Capital y Gobernanza BIM (ISO 19650 / 4D-5D).
"""

from __future__ import annotations

import datetime as dt
import html
import io
import json
import os
import re
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from db_store import (
    PAIS_DISPLAY,
    PAISES_VALIDOS,
    VEREDICTOS_VALIDOS,
    VERTICAL_DISPLAY,
    VERTICALES_VALIDAS,
    configure_secret_loader,
    get_backend_status,
    infer_pais_from_text,
    infer_vertical_from_text,
    init_db,
    list_oportunidades,
    migrate_pipeline_csv_if_needed,
    normalize_pais,
    normalize_veredicto,
    normalize_vertical,
    sync_sqlite_to_supabase,
    upsert_oportunidad,
)
from drive_gemini_agent import sync_drive_inbox_with_gemini
from scanner_local import (
    DEFAULT_DRIVE_DIR,
    _clean_lot_name,
    _derive_pre_verdict,
    _parse_csv_expediente,
    _parse_json_expediente,
    _parse_pdf_expediente,
    sync_expedientes,
)

# ---------------------------------------------------------------------------
# Configuración general y rutas por defecto
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DEFAULT_UDO_PDF = DATA_DIR / "udo_wake_county_nc.pdf"
DEFAULT_UDO_TXT = DATA_DIR / "udo_wake_county_nc.txt"
DEFAULT_COMPS_CSV = DATA_DIR / "comparables_nc_90d.csv"
RENTCAST_CACHE_CSV = DATA_DIR / "comparables_rentcast.csv"
RENTCAST_USAGE_JSON = DATA_DIR / "rentcast_usage.json"
PIPELINE_CSV = DATA_DIR / "pipeline_lotes.csv"
RENTCAST_MONTHLY_LIMIT = 45
RENTCAST_AVM_URL = "https://api.rentcast.io/v1/avm/value"
BASE_CONSTRUCTION_MONTHS = 7.0
CLOUD_UPLOADS_DIR = DATA_DIR / "uploads"
VERTICALES_REQUERIDAS = [
    "Build-to-Sell",
    "Section 8 / Fourplex",
    "Industrial / Logística",
    "Centros de Datos (Data Centers)",
]
VERTICALES_OPCIONES = list(dict.fromkeys(VERTICALES_REQUERIDAS + list(VERTICALES_VALIDAS)))
VERTICAL_CYCLE_MONTHS = {
    "Build-to-Sell": 7.0,
    "Section 8 / Fourplex": 9.0,
    "Industrial / Logística": 12.0,
    "Centros de Datos (Data Centers)": 18.0,
    "Build-to-Suit": 10.0,
    "Desarrollo POT": 14.0,
    "Rehabilitacion / Cambio de Uso EU": 10.0,
}


def format_vertical_for_country(vertical: str, pais: str) -> str:
    """Adapta la etiqueta normativa/vertical al país real para evitar mostrar POT fuera de Colombia."""
    vert_raw = str(vertical or "").strip()
    pais_norm = normalize_pais(str(pais or ""))
    vert_norm = normalize_vertical(vert_raw)
    if vert_norm == "Desarrollo POT" or "POT" in vert_raw.upper():
        if pais_norm == "USA":
            return "Desarrollo UDO / Zoning"
        if pais_norm == "España":
            return "Desarrollo PGOU / ECUV"
        if pais_norm == "Italia":
            return "Desarrollo PRG / SCIA"
    if vert_norm == "Rehabilitacion / Cambio de Uso EU" and pais_norm == "USA":
        return "Value-Add / Rehab USA"
    return VERTICAL_DISPLAY.get(vert_norm, vert_raw or "Build-to-Sell")


def clean_display_title(text: str) -> str:
    """Limpia comas o guiones colgantes al final de nombres de lotes truncados."""
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    return cleaned.rstrip(" ,;:-")


def build_maps_url(lot_name: str) -> str:
    """Genera enlace directo a Google Maps / Street View a partir de la dirección o nombre del lote."""
    query = clean_display_title(lot_name)
    if " - " in query:
        query = query.split(" - ", 1)[1].strip()
    return f"https://www.google.com/maps/search/?api=1&query={urllib.parse.quote_plus(query)}"


PIPELINE_COLUMNS = [
    "fecha",
    "direccion",
    "modelo",
    "asking_price",
    "site_work",
    "arv_estimado",
    "ppsf_promedio",
    "net_roi",
    "valor_residual",
    "precio_techo_estres",
    "veredicto",
]

st.set_page_config(
    page_title="Terravision — Agente Proactivo Multi-País",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def get_secret(var_name: str, default: str = "") -> str:
    """Lee secretos (RENTCAST_API_KEY, SUPABASE_URL, SUPABASE_KEY) primero desde st.secrets y luego os.getenv / .env."""
    try:
        if var_name in st.secrets:
            val = str(st.secrets[var_name]).strip()
            if val:
                return val
    except Exception:
        pass

    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(BASE_DIR / ".env", override=False)
    except Exception:
        pass

    env_val = os.getenv(var_name, "").strip()
    if env_val:
        return env_val

    env_path = BASE_DIR / ".env"
    if env_path.exists():
        for raw_line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == var_name:
                return v.strip().strip('"').strip("'")
    return default


configure_secret_loader(get_secret)


def is_cloud_mode() -> bool:
    """Detecta si la app corre en Streamlit Cloud o en un entorno sin acceso a G:\\Mi unidad\\TERRAVISION."""
    try:
        if os.name != "nt":
            return True
        if os.getenv("STREAMLIT_SHARING_MODE") or os.getenv("STREAMLIT_RUNTIME_ENV") == "cloud":
            return True
        return not Path(DEFAULT_DRIVE_DIR).exists()
    except Exception:
        return True


CLOUD_MODE = is_cloud_mode()

# Inicialización híbrida (Supabase + respaldo SQLite), migración automática de pipeline_lotes.csv y SQLite -> Supabase
init_db()
migrate_pipeline_csv_if_needed()

if not st.session_state.get("_initial_scan_done"):
    st.session_state["_initial_scan_done"] = True
    st.session_state["_last_sync_summary"] = sync_expedientes("" if CLOUD_MODE else DEFAULT_DRIVE_DIR)

# Aplicar transferencia de lote hacia el Modo Experto ANTES de instanciar widgets
if "_pending_audit_load" in st.session_state:
    _opp = st.session_state.pop("_pending_audit_load")
    st.session_state["_active_audit_opp"] = _opp
    st.session_state["_expand_expert_mode"] = True
    if float(_opp.get("asking_price") or 0.0) > 0:
        st.session_state["asking_price_input"] = float(_opp["asking_price"])
    if str(_opp.get("nombre_lote") or "").strip():
        st.session_state["rentcast_address_input"] = clean_display_title(str(_opp["nombre_lote"]))
    if _opp.get("pais") in PAISES_VALIDOS:
        st.session_state["audit_pais_select"] = _opp["pais"]
    _opp_vert = normalize_vertical(str(_opp.get("vertical") or ""))
    if _opp_vert in VERTICALES_OPCIONES:
        st.session_state["audit_vertical_select"] = _opp_vert
    _mod = str(_opp.get("modelo_financiero") or "")
    if _mod in ("Preventa / CP Loan (Asset-Light)", "Spec Build Tradicional"):
        st.session_state["financing_model_mode"] = _mod
    st.session_state["_audit_loaded_banner"] = (
        f"Proyecto **{clean_display_title(str(_opp.get('nombre_lote')))}** "
        f"({PAIS_DISPLAY.get(str(_opp.get('pais')), _opp.get('pais'))} • "
        f"{format_vertical_for_country(str(_opp.get('vertical')), str(_opp.get('pais')))}) cargado en "
        "**⚙️ Modo Experto y Auditoría Profunda**."
    )


def _clean_html(raw: str) -> str:
    """Elimina sangría inicial por línea para evitar que Markdown interprete bloques HTML/SVG como código."""
    return "\n".join(line.strip() for line in raw.splitlines() if line.strip())


# ---------------------------------------------------------------------------
# Estilos visuales — PropTech Futurista (Neón Eléctrico + Glassmorphism)
# ---------------------------------------------------------------------------
st.markdown(
    _clean_html(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Space+Grotesk:wght@600;700;800&display=swap');

        :root {
            --tv-bg: #070B14;
            --tv-bg-alt: #0D1326;
            --tv-glass: rgba(17, 25, 40, 0.78);
            --tv-glass-strong: rgba(13, 19, 38, 0.88);
            --tv-border: rgba(0, 245, 255, 0.28);
            --tv-border-violet: rgba(168, 85, 247, 0.34);
            --tv-cyan: #00F5FF;
            --tv-violet: #A855F7;
            --tv-violet-deep: #9D4EDD;
            --tv-green: #00FF9D;
            --tv-amber: #FFB703;
            --tv-red: #FF4D6D;
            --tv-text: #F1F5F9;
            --tv-muted: #94A3B8;
        }

        .stApp, [data-testid="stAppViewContainer"] {
            background:
                radial-gradient(circle at 12% 4%, rgba(0, 245, 255, 0.08) 0%, rgba(7, 11, 20, 0) 38%),
                radial-gradient(circle at 88% 8%, rgba(157, 78, 221, 0.11) 0%, rgba(7, 11, 20, 0) 40%),
                linear-gradient(180deg, #070B14 0%, #0A1020 55%, #070B14 100%) !important;
            color: var(--tv-text) !important;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
        }

        header[data-testid="stHeader"] {
            background: rgba(7, 11, 20, 0.72) !important;
            backdrop-filter: blur(12px);
        }

        .block-container {
            padding-top: 1.15rem !important;
            padding-bottom: 2.8rem !important;
            max-width: 1380px;
        }

        h1, h2, h3, h4, p, span, div, label,
        [data-testid="stMetricLabel"],
        [data-testid="stMetricValue"],
        [data-testid="stMetricDelta"] {
            overflow-wrap: break-word;
            word-break: normal;
        }
        [data-testid="stMetricLabel"] > div,
        [data-testid="stMetricValue"] > div,
        [data-testid="stMetricDelta"] > div {
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: unset !important;
        }

        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #090F1E 0%, #0D1326 60%, #080C18 100%) !important;
            border-right: 1px solid rgba(0, 245, 255, 0.18) !important;
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.2rem !important;
        }

        .tv-sb-brand {
            padding: 1.1rem 1rem;
            border-radius: 16px;
            background: linear-gradient(145deg, rgba(17, 25, 40, 0.90), rgba(13, 19, 38, 0.72));
            border: 1px solid rgba(0, 245, 255, 0.30);
            box-shadow: 0 0 26px rgba(0, 245, 255, 0.10);
            margin-bottom: 1rem;
            text-align: left;
        }
        .tv-sb-logo-row {
            display: flex;
            align-items: center;
            gap: 0.65rem;
        }
        .tv-sb-title {
            font-family: 'Space Grotesk', 'Inter', sans-serif;
            font-size: 1.38rem;
            font-weight: 800;
            letter-spacing: 0.04em;
            background: linear-gradient(90deg, #FFFFFF 0%, #00F5FF 65%, #A855F7 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            text-shadow: 0 0 20px rgba(0, 245, 255, 0.22);
            line-height: 1.1;
        }
        .tv-sb-sub {
            font-size: 0.76rem;
            color: #94A3B8;
            margin-top: 0.32rem;
            letter-spacing: 0.02em;
        }

        .tv-status-pill {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            padding: 0.55rem 0.85rem;
            border-radius: 12px;
            background: rgba(0, 255, 157, 0.08);
            border: 1px solid rgba(0, 255, 157, 0.34);
            color: #A7F3D0;
            font-size: 0.84rem;
            font-weight: 600;
            margin-bottom: 1rem;
        }
        .tv-status-pill-local {
            background: rgba(255, 183, 3, 0.09);
            border: 1px solid rgba(255, 183, 3, 0.36);
            color: #FDE68A;
        }

        .tv-sb-stats {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.65rem;
            margin-bottom: 1.1rem;
        }
        .tv-sb-stat-box {
            background: rgba(17, 25, 40, 0.78);
            border: 1px solid rgba(0, 245, 255, 0.24);
            border-radius: 14px;
            padding: 0.82rem 0.75rem;
            text-align: center;
        }
        .tv-sb-stat-box-go {
            border-color: rgba(0, 255, 157, 0.35);
            background: linear-gradient(160deg, rgba(17, 25, 40, 0.84), rgba(0, 255, 157, 0.07));
        }
        .tv-sb-stat-lbl {
            font-size: 0.71rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #94A3B8;
            margin-bottom: 0.2rem;
        }
        .tv-sb-stat-val {
            font-family: 'Space Grotesk', 'Inter', sans-serif;
            font-size: 1.55rem;
            font-weight: 800;
            color: #F8FAFC;
            line-height: 1.15;
        }
        .tv-sb-stat-val-go {
            color: #00FF9D;
            text-shadow: 0 0 14px rgba(0, 255, 157, 0.28);
        }

        .tv-hero {
            position: relative;
            overflow: hidden;
            border-radius: 20px;
            border: 1px solid rgba(0, 245, 255, 0.32);
            background: linear-gradient(125deg, #070B14 0%, #0D1326 52%, #170F2E 100%);
            box-shadow: 0 16px 46px rgba(0, 0, 0, 0.55), 0 0 32px rgba(0, 245, 255, 0.09);
            padding: 1.85rem 2.1rem;
            margin-bottom: 1.35rem;
            min-height: 185px;
            display: flex;
            align-items: center;
        }
        .tv-hero-svg-wrap {
            position: absolute;
            inset: 0;
            z-index: 0;
            pointer-events: none;
            overflow: hidden;
        }
        .tv-hero-svg-wrap svg {
            width: 100%;
            height: 100%;
            display: block;
        }
        .tv-hero-scrim {
            position: absolute;
            inset: 0;
            z-index: 1;
            background: linear-gradient(
                90deg,
                rgba(7, 11, 20, 0.94) 0%,
                rgba(7, 11, 20, 0.80) 44%,
                rgba(13, 19, 38, 0.35) 75%,
                rgba(13, 19, 38, 0.12) 100%
            );
            pointer-events: none;
        }
        .tv-hero-content {
            position: relative;
            z-index: 2;
            max-width: 680px;
        }
        .tv-hero-kicker {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.28rem 0.78rem;
            border-radius: 999px;
            background: rgba(0, 245, 255, 0.10);
            border: 1px solid rgba(0, 245, 255, 0.35);
            color: #00F5FF;
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin-bottom: 0.65rem;
        }
        .tv-hero-title {
            font-family: 'Space Grotesk', 'Inter', sans-serif;
            font-size: 2.2rem;
            font-weight: 800;
            line-height: 1.12;
            margin: 0 0 0.48rem 0;
            background: linear-gradient(90deg, #FFFFFF 0%, #E0F2FE 48%, #00F5FF 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .tv-hero-sub {
            font-size: 1.02rem;
            line-height: 1.5;
            color: #CBD5E1;
            margin: 0 0 0.95rem 0;
            max-width: 590px;
        }
        .tv-hero-chips {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }
        .tv-hero-chip {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.28rem 0.72rem;
            border-radius: 999px;
            background: rgba(17, 25, 40, 0.80);
            border: 1px solid rgba(168, 85, 247, 0.35);
            color: #E2E8F0;
            font-size: 0.78rem;
            font-weight: 600;
        }

        div[data-testid="stTabs"] button[data-baseweb="tab"] {
            background: rgba(17, 25, 40, 0.65) !important;
            border: 1px solid rgba(148, 163, 184, 0.18) !important;
            border-radius: 12px !important;
            padding: 0.65rem 1.35rem !important;
            margin-right: 0.55rem !important;
            color: #CBD5E1 !important;
            font-weight: 700 !important;
            font-size: 0.96rem !important;
            transition: all 0.2s ease !important;
        }
        div[data-testid="stTabs"] button[data-baseweb="tab"]:hover {
            border-color: rgba(0, 245, 255, 0.48) !important;
            color: #FFFFFF !important;
            background: rgba(17, 25, 40, 0.92) !important;
        }
        div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
            background: linear-gradient(135deg, rgba(0, 245, 255, 0.18) 0%, rgba(157, 78, 221, 0.26) 100%) !important;
            border: 1px solid rgba(0, 245, 255, 0.68) !important;
            color: #FFFFFF !important;
            box-shadow: 0 0 22px rgba(0, 245, 255, 0.18) !important;
        }
        div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
            display: none !important;
        }
        div[data-testid="stTabs"] [data-baseweb="tab-list"] {
            gap: 0.35rem;
            border-bottom: 1px solid rgba(0, 245, 255, 0.14);
            padding-bottom: 0.75rem;
            margin-bottom: 1.15rem;
        }

        div.stButton > button[kind="primary"],
        div[data-testid="stFormSubmitButton"] > button[kind="primary"] {
            background: linear-gradient(135deg, #00D4FF 0%, #7C3AED 55%, #9D4EDD 100%) !important;
            color: #FFFFFF !important;
            border: 1px solid rgba(0, 245, 255, 0.62) !important;
            border-radius: 12px !important;
            font-weight: 800 !important;
            font-size: 0.98rem !important;
            padding: 0.68rem 1.3rem !important;
            box-shadow: 0 0 24px rgba(0, 245, 255, 0.24), 0 6px 18px rgba(124, 58, 237, 0.28) !important;
            transition: transform 0.15s ease, box-shadow 0.2s ease !important;
        }
        div.stButton > button[kind="primary"]:hover,
        div[data-testid="stFormSubmitButton"] > button[kind="primary"]:hover {
            transform: translateY(-1px);
            box-shadow: 0 0 32px rgba(0, 245, 255, 0.42), 0 8px 24px rgba(157, 78, 221, 0.40) !important;
        }
        div.stButton > button:not([kind="primary"]),
        div.stDownloadButton > button {
            background: rgba(17, 25, 40, 0.82) !important;
            color: #E2E8F0 !important;
            border: 1px solid rgba(0, 245, 255, 0.28) !important;
            border-radius: 12px !important;
            font-weight: 600 !important;
        }
        div.stButton > button:not([kind="primary"]):hover,
        div.stDownloadButton > button:hover {
            border-color: rgba(0, 245, 255, 0.65) !important;
            color: #FFFFFF !important;
            box-shadow: 0 0 16px rgba(0, 245, 255, 0.18) !important;
        }

        [data-testid="stFileUploaderDropzone"] {
            background: rgba(17, 25, 40, 0.78) !important;
            border: 2px dashed rgba(0, 245, 255, 0.42) !important;
            border-radius: 16px !important;
            padding: 1.75rem 1.35rem !important;
            transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
        }
        [data-testid="stFileUploaderDropzone"]:hover {
            border-color: #00F5FF !important;
            box-shadow: 0 0 24px rgba(0, 245, 255, 0.16) !important;
        }

        div[data-testid="stForm"] {
            background: rgba(17, 25, 40, 0.78) !important;
            backdrop-filter: blur(16px);
            border: 1px solid rgba(0, 245, 255, 0.28) !important;
            border-radius: 18px !important;
            padding: 1.55rem 1.65rem !important;
            box-shadow: 0 12px 36px rgba(0, 0, 0, 0.42) !important;
        }
        div[data-testid="stExpander"] {
            background: rgba(17, 25, 40, 0.72) !important;
            border: 1px solid rgba(168, 85, 247, 0.30) !important;
            border-radius: 16px !important;
            overflow: hidden;
        }
        div[data-testid="stExpander"] summary {
            font-weight: 700 !important;
            color: #E2E8F0 !important;
        }

        .tv-glass {
            background: rgba(17, 25, 40, 0.78);
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border: 1px solid rgba(0, 245, 255, 0.28);
            border-radius: 18px;
            padding: 1.45rem 1.65rem;
            box-shadow: 0 12px 36px rgba(0, 0, 0, 0.42), inset 0 1px 0 rgba(255, 255, 255, 0.05);
            margin-bottom: 1.1rem;
        }
        .tv-glass-winner-go {
            border-color: rgba(0, 255, 157, 0.48);
            box-shadow: 0 14px 40px rgba(0, 0, 0, 0.48), 0 0 32px rgba(0, 255, 157, 0.10);
            background: linear-gradient(140deg, rgba(17, 25, 40, 0.88) 0%, rgba(7, 36, 36, 0.78) 100%);
        }
        .tv-glass-winner-rev {
            border-color: rgba(255, 183, 3, 0.48);
            box-shadow: 0 14px 40px rgba(0, 0, 0, 0.48), 0 0 28px rgba(255, 183, 3, 0.08);
            background: linear-gradient(140deg, rgba(17, 25, 40, 0.88) 0%, rgba(40, 30, 12, 0.78) 100%);
        }
        .tv-glass-winner-nogo {
            border-color: rgba(255, 77, 109, 0.48);
            box-shadow: 0 14px 40px rgba(0, 0, 0, 0.48), 0 0 28px rgba(255, 77, 109, 0.09);
            background: linear-gradient(140deg, rgba(17, 25, 40, 0.88) 0%, rgba(45, 14, 24, 0.78) 100%);
        }
        .tv-glass-violet {
            border-color: rgba(168, 85, 247, 0.34);
            background: linear-gradient(145deg, rgba(17, 25, 40, 0.82) 0%, rgba(28, 17, 48, 0.76) 100%);
        }

        .tv-pill-row {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.5rem;
            margin-bottom: 0.7rem;
        }
        .tv-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.30rem 0.78rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 800;
            letter-spacing: 0.03em;
        }
        .tv-badge-go {
            background: rgba(0, 255, 157, 0.14);
            border: 1px solid rgba(0, 255, 157, 0.58);
            color: #00FF9D;
            box-shadow: 0 0 14px rgba(0, 255, 157, 0.16);
        }
        .tv-badge-rev {
            background: rgba(255, 183, 3, 0.15);
            border: 1px solid rgba(255, 183, 3, 0.55);
            color: #FFD166;
        }
        .tv-badge-nogo {
            background: rgba(255, 77, 109, 0.16);
            border: 1px solid rgba(255, 77, 109, 0.58);
            color: #FF758F;
        }
        .tv-badge-score {
            background: linear-gradient(135deg, rgba(0, 245, 255, 0.18), rgba(168, 85, 247, 0.24));
            border: 1px solid rgba(0, 245, 255, 0.52);
            color: #FFFFFF;
        }
        .tv-badge-meta {
            background: rgba(15, 23, 42, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.28);
            color: #E2E8F0;
            font-weight: 600;
        }
        .tv-map-link {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.30rem 0.78rem;
            border-radius: 999px;
            background: rgba(0, 245, 255, 0.10);
            border: 1px solid rgba(0, 245, 255, 0.42);
            color: #00F5FF !important;
            font-size: 0.80rem;
            font-weight: 700;
            text-decoration: none !important;
        }
        .tv-map-link:hover {
            background: rgba(0, 245, 255, 0.20);
            color: #FFFFFF !important;
        }

        .tv-winner-name {
            font-family: 'Space Grotesk', 'Inter', sans-serif;
            font-size: 1.85rem;
            font-weight: 800;
            color: #FFFFFF;
            line-height: 1.2;
            margin: 0.15rem 0 0.5rem 0;
            white-space: normal;
            overflow-wrap: break-word;
        }
        .tv-winner-summary {
            font-size: 1.0rem;
            color: #CBD5E1;
            line-height: 1.55;
            margin: 0;
        }

        .tv-big-metric {
            background: rgba(17, 25, 40, 0.80);
            backdrop-filter: blur(16px);
            border-radius: 18px;
            padding: 1.35rem 1.45rem;
            border: 1px solid rgba(0, 245, 255, 0.28);
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.38);
            height: 100%;
        }
        .tv-big-metric-cyan {
            border-top: 3px solid #00F5FF;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.38), 0 0 22px rgba(0, 245, 255, 0.09);
        }
        .tv-big-metric-green {
            border-top: 3px solid #00FF9D;
            border-color: rgba(0, 255, 157, 0.34);
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.38), 0 0 24px rgba(0, 255, 157, 0.11);
        }
        .tv-big-metric-violet {
            border-top: 3px solid #A855F7;
            border-color: rgba(168, 85, 247, 0.36);
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.38), 0 0 22px rgba(168, 85, 247, 0.11);
        }
        .tv-big-lbl {
            font-size: 0.86rem;
            font-weight: 700;
            color: #94A3B8;
            letter-spacing: 0.02em;
            margin-bottom: 0.45rem;
        }
        .tv-big-val {
            font-family: 'Space Grotesk', 'Inter', sans-serif;
            font-size: 2.05rem;
            font-weight: 800;
            line-height: 1.15;
            color: #FFFFFF;
            margin-bottom: 0.35rem;
        }
        .tv-big-val-cyan { color: #00F5FF; }
        .tv-big-val-green { color: #00FF9D; }
        .tv-big-val-violet { color: #C084FC; }
        .tv-big-sub {
            font-size: 0.88rem;
            color: #CBD5E1;
            line-height: 1.4;
        }

        .tv-section-heading {
            font-family: 'Space Grotesk', 'Inter', sans-serif;
            font-size: 1.18rem;
            font-weight: 800;
            color: #F8FAFC;
            margin: 0 0 0.7rem 0;
            display: flex;
            align-items: center;
            gap: 0.45rem;
        }
        .tv-advisor-list {
            margin: 0.35rem 0 0 0;
            padding: 0;
            list-style: none;
        }
        .tv-advisor-list li {
            position: relative;
            padding: 0.65rem 0.9rem 0.65rem 1.1rem;
            margin-bottom: 0.55rem;
            border-radius: 12px;
            background: rgba(13, 19, 38, 0.72);
            border: 1px solid rgba(0, 245, 255, 0.16);
            border-left: 3px solid #00F5FF;
            color: #E2E8F0;
            font-size: 0.94rem;
            line-height: 1.5;
        }
        .tv-advisor-list li strong {
            color: #FFFFFF;
        }

        .tv-vs-table {
            width: 100%;
            border-collapse: separate;
            border-spacing: 0;
            font-size: 0.92rem;
            margin: 0.6rem 0 0.9rem 0;
            border-radius: 14px;
            overflow: hidden;
            border: 1px solid rgba(0, 245, 255, 0.22);
            background: rgba(9, 14, 28, 0.75);
        }
        .tv-vs-table th {
            padding: 0.75rem 0.95rem;
            background: rgba(0, 245, 255, 0.09);
            color: #00F5FF;
            font-weight: 700;
            text-align: left;
            border-bottom: 1px solid rgba(0, 245, 255, 0.20);
        }
        .tv-vs-table td {
            padding: 0.72rem 0.95rem;
            border-bottom: 1px solid rgba(148, 163, 184, 0.12);
            color: #E2E8F0;
            vertical-align: middle;
        }
        .tv-vs-table tr:last-child td {
            border-bottom: none;
        }
        .tv-vs-table td.num, .tv-vs-table th.num {
            text-align: right;
            font-variant-numeric: tabular-nums;
        }
        .tv-vs-table td.win {
            color: #00FF9D;
            font-weight: 700;
        }

        .tv-tradeoff-note {
            padding: 0.75rem 0.95rem;
            border-radius: 12px;
            background: rgba(168, 85, 247, 0.10);
            border: 1px solid rgba(168, 85, 247, 0.30);
            color: #E2E8F0;
            font-size: 0.91rem;
            line-height: 1.5;
            margin-top: 0.5rem;
        }

        .tv-detail-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
            gap: 0.75rem;
            margin: 1rem 0 0.85rem 0;
        }
        .tv-detail-box {
            background: rgba(13, 19, 38, 0.78);
            border: 1px solid rgba(0, 245, 255, 0.20);
            border-radius: 12px;
            padding: 0.8rem 0.95rem;
        }
        .tv-detail-lbl {
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #94A3B8;
            margin-bottom: 0.25rem;
        }
        .tv-detail-val {
            font-family: 'Space Grotesk', 'Inter', sans-serif;
            font-size: 1.24rem;
            font-weight: 800;
            color: #F8FAFC;
        }

        .verdict-banner {
            border-radius: 16px;
            padding: 1.35rem 1.6rem;
            margin-bottom: 1.2rem;
            border: 1px solid rgba(0, 245, 255, 0.25);
            border-left: 8px solid;
            backdrop-filter: blur(14px);
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.42);
        }
        .verdict-go {
            background: linear-gradient(135deg, rgba(6, 78, 59, 0.52) 0%, rgba(17, 25, 40, 0.86) 100%);
            border-left-color: #00FF9D;
            border-color: rgba(0, 255, 157, 0.40);
            color: #ECFDF5;
        }
        .verdict-caution {
            background: linear-gradient(135deg, rgba(120, 53, 15, 0.48) 0%, rgba(17, 25, 40, 0.86) 100%);
            border-left-color: #FFB703;
            border-color: rgba(255, 183, 3, 0.42);
            color: #FFFBEB;
        }
        .verdict-nogo {
            background: linear-gradient(135deg, rgba(127, 29, 29, 0.50) 0%, rgba(17, 25, 40, 0.86) 100%);
            border-left-color: #FF4D6D;
            border-color: rgba(255, 77, 109, 0.44);
            color: #FEF2F2;
        }
        .verdict-title {
            font-family: 'Space Grotesk', 'Inter', sans-serif;
            font-size: 1.75rem;
            font-weight: 800;
            letter-spacing: 0.02em;
            margin: 0;
            line-height: 1.2;
        }
        .verdict-subtitle {
            font-size: 0.95rem;
            margin-top: 0.35rem;
            opacity: 0.92;
        }
        .verdict-reasons {
            margin: 0.65rem 0 0 1.2rem;
            padding: 0;
            font-size: 0.91rem;
        }
        .verdict-reasons li {
            margin-bottom: 0.25rem;
        }
        .kpi-card {
            background: rgba(17, 25, 40, 0.78);
            border: 1px solid rgba(0, 245, 255, 0.26);
            border-radius: 14px;
            padding: 0.95rem 1.05rem;
            box-shadow: 0 6px 20px rgba(0, 0, 0, 0.32);
            height: 100%;
        }
        .kpi-label {
            font-size: 0.73rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #94A3B8;
            margin-bottom: 0.28rem;
        }
        .kpi-value {
            font-family: 'Space Grotesk', 'Inter', sans-serif;
            font-size: 1.42rem;
            font-weight: 800;
            color: #F8FAFC;
            line-height: 1.2;
        }
        .kpi-subvalue {
            font-size: 0.85rem;
            font-weight: 700;
            color: #00F5FF;
            margin-top: 0.18rem;
        }
        .kpi-delta-pos {
            font-size: 0.80rem;
            font-weight: 600;
            color: #00FF9D;
            margin-top: 0.3rem;
        }
        .kpi-delta-neg {
            font-size: 0.80rem;
            font-weight: 600;
            color: #FF758F;
            margin-top: 0.3rem;
        }
        .kpi-delta-warn {
            font-size: 0.80rem;
            font-weight: 600;
            color: #FFD166;
            margin-top: 0.3rem;
        }
        .kpi-delta-neutral {
            font-size: 0.80rem;
            color: #CBD5E1;
            margin-top: 0.3rem;
        }
        .evidence-box {
            background: rgba(13, 19, 38, 0.82);
            border-left: 3px solid #00F5FF;
            padding: 0.5rem 0.78rem;
            border-radius: 0 8px 8px 0;
            font-size: 0.83rem;
            color: #CBD5E1;
            margin-bottom: 0.85rem;
        }
        .bim-badge-ok {
            display: inline-block;
            padding: 0.18rem 0.62rem;
            border-radius: 999px;
            background: rgba(0, 255, 157, 0.16);
            border: 1px solid rgba(0, 255, 157, 0.50);
            color: #00FF9D;
            font-weight: 700;
            font-size: 0.78rem;
        }
        .bim-badge-warn {
            display: inline-block;
            padding: 0.18rem 0.62rem;
            border-radius: 999px;
            background: rgba(255, 183, 3, 0.16);
            border: 1px solid rgba(255, 183, 3, 0.50);
            color: #FFD166;
            font-weight: 700;
            font-size: 0.78rem;
        }
        .bim-badge-crit {
            display: inline-block;
            padding: 0.18rem 0.62rem;
            border-radius: 999px;
            background: rgba(255, 77, 109, 0.18);
            border: 1px solid rgba(255, 77, 109, 0.52);
            color: #FF758F;
            font-weight: 700;
            font-size: 0.78rem;
        }
        .ceiling-box {
            background: linear-gradient(135deg, rgba(0, 255, 157, 0.12) 0%, rgba(17, 25, 40, 0.88) 100%);
            border: 1px solid rgba(0, 255, 157, 0.42);
            border-left: 6px solid #00FF9D;
            border-radius: 14px;
            padding: 1rem 1.25rem;
            margin-top: 0.6rem;
            color: #ECFDF5;
        }
        .ceiling-box-warn {
            background: linear-gradient(135deg, rgba(255, 183, 3, 0.14) 0%, rgba(17, 25, 40, 0.88) 100%);
            border: 1px solid rgba(255, 183, 3, 0.45);
            border-left: 6px solid #FFB703;
            border-radius: 14px;
            padding: 1rem 1.25rem;
            margin-top: 0.6rem;
            color: #FFFBEB;
        }
        .ceiling-title {
            font-size: 0.82rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.25rem;
        }
        .ceiling-price {
            font-family: 'Space Grotesk', 'Inter', sans-serif;
            font-size: 1.75rem;
            font-weight: 800;
            line-height: 1.2;
        }
        .ceiling-detail {
            font-size: 0.88rem;
            margin-top: 0.3rem;
            color: #E2E8F0;
        }
        .tv-upload-header {
            text-align: center;
            margin-bottom: 1.2rem;
        }
        .tv-upload-title {
            font-family: 'Space Grotesk', 'Inter', sans-serif;
            font-size: 1.65rem;
            font-weight: 800;
            color: #FFFFFF;
            margin: 0 0 0.35rem 0;
        }
        .tv-upload-sub {
            font-size: 0.96rem;
            color: #94A3B8;
            margin: 0;
        }
        </style>
        """
    ),
    unsafe_allow_html=True,
)


def render_hero_banner() -> None:
    """Renderiza el banner visual PropTech Futurista de Terravision con SVG vectorial embebido."""
    hero_html = _clean_html(
        """
        <div class="tv-hero">
            <div class="tv-hero-svg-wrap" aria-hidden="true">
                <svg viewBox="0 0 1200 260" preserveAspectRatio="xMidYMid slice" xmlns="http://www.w3.org/2000/svg">
                    <defs>
                        <linearGradient id="tvSky" x1="0%" y1="0%" x2="100%" y2="100%">
                            <stop offset="0%" stop-color="#070B14"/>
                            <stop offset="55%" stop-color="#0D1326"/>
                            <stop offset="100%" stop-color="#1B1136"/>
                        </linearGradient>
                        <radialGradient id="tvGlowCyan" cx="76%" cy="32%" r="36%">
                            <stop offset="0%" stop-color="#00F5FF" stop-opacity="0.34"/>
                            <stop offset="60%" stop-color="#00F5FF" stop-opacity="0.07"/>
                            <stop offset="100%" stop-color="#00F5FF" stop-opacity="0"/>
                        </radialGradient>
                        <radialGradient id="tvGlowViolet" cx="92%" cy="65%" r="34%">
                            <stop offset="0%" stop-color="#A855F7" stop-opacity="0.36"/>
                            <stop offset="65%" stop-color="#9D4EDD" stop-opacity="0.08"/>
                            <stop offset="100%" stop-color="#9D4EDD" stop-opacity="0"/>
                        </radialGradient>
                        <linearGradient id="tvGridFade" x1="0%" y1="0%" x2="0%" y2="100%">
                            <stop offset="0%" stop-color="#00F5FF" stop-opacity="0.42"/>
                            <stop offset="100%" stop-color="#9D4EDD" stop-opacity="0.06"/>
                        </linearGradient>
                        <linearGradient id="tvTowerGrad" x1="0%" y1="0%" x2="0%" y2="100%">
                            <stop offset="0%" stop-color="#172544"/>
                            <stop offset="100%" stop-color="#090F1E"/>
                        </linearGradient>
                        <linearGradient id="tvDataCenterGrad" x1="0%" y1="0%" x2="100%" y2="100%">
                            <stop offset="0%" stop-color="#13223F"/>
                            <stop offset="100%" stop-color="#0B1328"/>
                        </linearGradient>
                        <linearGradient id="tvArcGrad" x1="0%" y1="0%" x2="100%" y2="0%">
                            <stop offset="0%" stop-color="#00F5FF" stop-opacity="0.1"/>
                            <stop offset="50%" stop-color="#00F5FF" stop-opacity="0.9"/>
                            <stop offset="100%" stop-color="#00FF9D" stop-opacity="0.85"/>
                        </linearGradient>
                    </defs>

                    <rect width="1200" height="260" fill="url(#tvSky)"/>
                    <rect width="1200" height="260" fill="url(#tvGlowCyan)"/>
                    <rect width="1200" height="260" fill="url(#tvGlowViolet)"/>

                    <line x1="0" y1="196" x2="1200" y2="196" stroke="#00F5FF" stroke-opacity="0.35" stroke-width="1.2"/>
                    <g stroke="url(#tvGridFade)" stroke-width="0.9" opacity="0.72">
                        <line x1="0" y1="208" x2="1200" y2="208"/>
                        <line x1="0" y1="223" x2="1200" y2="223"/>
                        <line x1="0" y1="242" x2="1200" y2="242"/>
                        <line x1="180" y1="196" x2="40" y2="260"/>
                        <line x1="340" y1="196" x2="220" y2="260"/>
                        <line x1="500" y1="196" x2="420" y2="260"/>
                        <line x1="650" y1="196" x2="620" y2="260"/>
                        <line x1="790" y1="196" x2="820" y2="260"/>
                        <line x1="920" y1="196" x2="1010" y2="260"/>
                        <line x1="1040" y1="196" x2="1175" y2="260"/>
                    </g>

                    <g opacity="0.92">
                        <rect x="618" y="102" width="44" height="94" fill="url(#tvTowerGrad)" stroke="#00F5FF" stroke-opacity="0.32" stroke-width="1"/>
                        <line x1="628" y1="112" x2="652" y2="112" stroke="#00F5FF" stroke-opacity="0.55" stroke-width="1.5"/>
                        <line x1="628" y1="124" x2="652" y2="124" stroke="#00F5FF" stroke-opacity="0.38" stroke-width="1.5"/>
                        <line x1="628" y1="136" x2="652" y2="136" stroke="#A855F7" stroke-opacity="0.52" stroke-width="1.5"/>
                        <line x1="628" y1="148" x2="652" y2="148" stroke="#00F5FF" stroke-opacity="0.32" stroke-width="1.5"/>

                        <rect x="680" y="122" width="128" height="74" rx="4" fill="url(#tvDataCenterGrad)" stroke="#00F5FF" stroke-opacity="0.58" stroke-width="1.3"/>
                        <rect x="692" y="134" width="30" height="48" rx="2" fill="#070E1F" stroke="#00F5FF" stroke-opacity="0.38"/>
                        <rect x="729" y="134" width="30" height="48" rx="2" fill="#070E1F" stroke="#00F5FF" stroke-opacity="0.38"/>
                        <rect x="766" y="134" width="30" height="48" rx="2" fill="#070E1F" stroke="#A855F7" stroke-opacity="0.48"/>
                        <line x1="697" y1="143" x2="717" y2="143" stroke="#00FF9D" stroke-width="2.2"/>
                        <line x1="697" y1="152" x2="717" y2="152" stroke="#00F5FF" stroke-width="2.2"/>
                        <line x1="697" y1="161" x2="713" y2="161" stroke="#00FF9D" stroke-width="2.2"/>
                        <line x1="697" y1="170" x2="717" y2="170" stroke="#00F5FF" stroke-width="2.2"/>
                        <line x1="734" y1="143" x2="754" y2="143" stroke="#00F5FF" stroke-width="2.2"/>
                        <line x1="734" y1="152" x2="750" y2="152" stroke="#00FF9D" stroke-width="2.2"/>
                        <line x1="734" y1="161" x2="754" y2="161" stroke="#00F5FF" stroke-width="2.2"/>
                        <line x1="734" y1="170" x2="754" y2="170" stroke="#A855F7" stroke-width="2.2"/>
                        <line x1="771" y1="143" x2="791" y2="143" stroke="#A855F7" stroke-width="2.2"/>
                        <line x1="771" y1="152" x2="791" y2="152" stroke="#00FF9D" stroke-width="2.2"/>
                        <line x1="771" y1="161" x2="787" y2="161" stroke="#00F5FF" stroke-width="2.2"/>
                        <line x1="771" y1="170" x2="791" y2="170" stroke="#00FF9D" stroke-width="2.2"/>

                        <polygon points="834,196 834,54 868,36 902,54 902,196" fill="url(#tvTowerGrad)" stroke="#00F5FF" stroke-opacity="0.72" stroke-width="1.4"/>
                        <line x1="868" y1="16" x2="868" y2="196" stroke="#00F5FF" stroke-opacity="0.65" stroke-width="1.4"/>
                        <line x1="834" y1="78" x2="902" y2="78" stroke="#00F5FF" stroke-opacity="0.34"/>
                        <line x1="834" y1="106" x2="902" y2="106" stroke="#00F5FF" stroke-opacity="0.34"/>
                        <line x1="834" y1="134" x2="902" y2="134" stroke="#A855F7" stroke-opacity="0.45"/>
                        <line x1="834" y1="162" x2="902" y2="162" stroke="#00F5FF" stroke-opacity="0.34"/>
                        <line x1="834" y1="78" x2="902" y2="134" stroke="#00F5FF" stroke-opacity="0.24"/>
                        <line x1="902" y1="78" x2="834" y2="134" stroke="#A855F7" stroke-opacity="0.28"/>
                        <circle cx="868" cy="16" r="3.5" fill="#00FF9D"/>

                        <rect x="922" y="76" width="58" height="120" rx="2" fill="url(#tvTowerGrad)" stroke="#A855F7" stroke-opacity="0.62" stroke-width="1.3"/>
                        <rect x="932" y="88" width="38" height="4" fill="#00F5FF" opacity="0.75"/>
                        <rect x="932" y="102" width="28" height="3" fill="#A855F7" opacity="0.75"/>
                        <rect x="932" y="116" width="38" height="3" fill="#00F5FF" opacity="0.55"/>
                        <rect x="932" y="130" width="34" height="3" fill="#00FF9D" opacity="0.65"/>
                        <rect x="932" y="144" width="38" height="3" fill="#00F5FF" opacity="0.45"/>
                        <rect x="932" y="158" width="24" height="3" fill="#A855F7" opacity="0.65"/>

                        <polygon points="1000,196 1000,136 1054,116 1138,136 1138,196" fill="url(#tvDataCenterGrad)" stroke="#00F5FF" stroke-opacity="0.46" stroke-width="1.2"/>
                        <line x1="1014" y1="152" x2="1124" y2="152" stroke="#00F5FF" stroke-opacity="0.52" stroke-width="2"/>
                        <line x1="1014" y1="168" x2="1124" y2="168" stroke="#00FF9D" stroke-opacity="0.42" stroke-width="2"/>
                        <line x1="1054" y1="116" x2="1054" y2="196" stroke="#A855F7" stroke-opacity="0.38"/>
                    </g>

                    <path d="M 550 175 Q 705 56 868 42 T 1140 120" fill="none" stroke="url(#tvArcGrad)" stroke-width="2" stroke-dasharray="6 5"/>
                    <path d="M 620 112 Q 775 18 952 78 T 1175 154" fill="none" stroke="#A855F7" stroke-opacity="0.62" stroke-width="1.5"/>

                    <g>
                        <circle cx="640" cy="102" r="4.5" fill="#00F5FF"/>
                        <circle cx="640" cy="102" r="10" fill="#00F5FF" fill-opacity="0.18"/>
                        <circle cx="744" cy="122" r="5" fill="#00FF9D"/>
                        <circle cx="744" cy="122" r="12" fill="#00FF9D" fill-opacity="0.18"/>
                        <circle cx="868" cy="38" r="5.5" fill="#00F5FF"/>
                        <circle cx="868" cy="38" r="14" fill="#00F5FF" fill-opacity="0.20"/>
                        <circle cx="951" cy="76" r="4.5" fill="#A855F7"/>
                        <circle cx="951" cy="76" r="11" fill="#A855F7" fill-opacity="0.22"/>
                        <circle cx="1054" cy="116" r="4.5" fill="#00FF9D"/>
                        <circle cx="1054" cy="116" r="10" fill="#00FF9D" fill-opacity="0.18"/>
                    </g>
                </svg>
            </div>
            <div class="tv-hero-scrim" aria-hidden="true"></div>
            <div class="tv-hero-content">
                <div class="tv-hero-kicker">⚡ PROPTECH INTELLIGENCE • SMART INFRASTRUCTURE</div>
                <div class="tv-hero-title">Terravision</div>
                <p class="tv-hero-sub">
                    Tu copiloto financiero para detectar, evaluar y elegir la mejor inversión inmobiliaria
                    en segundos — con claridad total y respaldo en la nube.
                </p>
                <div class="tv-hero-chips">
                    <span class="tv-hero-chip">🧠 Score CFO Automático</span>
                    <span class="tv-hero-chip">🌍 USA · Colombia · España · Italia</span>
                    <span class="tv-hero-chip">🏗️ 4 Verticales Estratégicas</span>
                </div>
            </div>
        </div>
        """
    )
    st.markdown(hero_html, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Utilidades de lectura de PDF / TXT (sin dependencias externas obligatorias)
# ---------------------------------------------------------------------------
def _unescape_pdf_string(raw: str) -> str:
    raw = raw.replace(r"\(", "(").replace(r"\)", ")").replace(r"\\", "\\")
    raw = raw.replace(r"\n", "\n").replace(r"\r", "\r").replace(r"\t", "\t")
    return raw


def _parse_tounicode_cmap(cmap_text: str) -> Dict[int, str]:
    """Parsea tablas beginbfchar y beginbfrange de un flujo ToUnicode PDF."""
    mapping: Dict[int, str] = {}

    def hex_to_unicode(hex_str: str) -> str:
        raw = bytes.fromhex(hex_str)
        if len(raw) >= 2 and len(raw) % 2 == 0:
            return raw.decode("utf-16-be", errors="ignore")
        return raw.decode("latin-1", errors="ignore")

    for block in re.findall(r"beginbfchar(.*?)endbfchar", cmap_text, re.DOTALL):
        for src_h, dst_h in re.findall(r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", block):
            mapping[int(src_h, 16)] = hex_to_unicode(dst_h)

    for block in re.findall(r"beginbfrange(.*?)endbfrange", cmap_text, re.DOTALL):
        for m in re.finditer(
            r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*(?:<([0-9A-Fa-f]+)>|\[(.*?)\])",
            block,
            re.DOTALL,
        ):
            start_code = int(m.group(1), 16)
            end_code = int(m.group(2), 16)
            if m.group(3):
                base_val = int(m.group(3), 16)
                for offset in range(end_code - start_code + 1):
                    try:
                        mapping[start_code + offset] = chr(base_val + offset)
                    except ValueError:
                        pass
            elif m.group(4):
                targets = re.findall(r"<([0-9A-Fa-f]+)>", m.group(4))
                for offset, dst_h in enumerate(targets):
                    if start_code + offset <= end_code:
                        mapping[start_code + offset] = hex_to_unicode(dst_h)
    return mapping


def _decode_pdf_hex_string(hex_str: str, cmap: Optional[Dict[int, str]]) -> str:
    clean = re.sub(r"\s+", "", hex_str)
    if len(clean) % 2 == 1:
        clean += "0"
    if not clean:
        return ""
    if cmap:
        if len(clean) >= 4 and len(clean) % 4 == 0:
            chars_2b = [cmap.get(int(clean[i : i + 4], 16), "") for i in range(0, len(clean), 4)]
            joined = "".join(chars_2b)
            if joined:
                return joined
        chars_1b = [cmap.get(int(clean[i : i + 2], 16), "") for i in range(0, len(clean), 2)]
        return "".join(chars_1b)
    return bytes.fromhex(clean).decode("latin-1", errors="ignore")


def _extract_text_from_pdf_stream(
    stream_text: str, font_cmaps: Optional[Dict[str, Dict[int, str]]] = None
) -> List[str]:
    """Extrae texto de un flujo PDF (soportando cadenas literales, hex CID con ToUnicode y saltos de línea por coordenada Y)."""
    lines: List[str] = []
    current_line: List[str] = []
    active_font: Optional[str] = None
    last_y: Optional[float] = None
    font_cmaps = font_cmaps or {}

    pua_map = str.maketrans({
        "\ue081": "(",
        "\ue082": ")",
        "\ue092": ":",
        "\ue0a3": "~",
        "\ue098": ">",
    })

    token_re = re.compile(
        r"(/F\d+)\s+[0-9.\-]+\s+Tf"
        r"|[0-9.\-]+\s+[0-9.\-]+\s+[0-9.\-]+\s+[0-9.\-]+\s+[0-9.\-]+\s+([0-9.\-]+)\s+Tm"
        r"|\[(.*?)\]\s*TJ"
        r"|\(([^()\\]*(?:\\.[^()\\]*)*)\)\s*Tj"
        r"|<([0-9A-Fa-f\s]+)>\s*Tj"
        r"|\b(T\*|ET)\b",
        re.DOTALL,
    )

    def flush_line() -> None:
        if current_line:
            text = re.sub(r"\s+", " ", "".join(current_line)).translate(pua_map).strip()
            if text:
                for sub in re.split(r"(?=[●○])", text):
                    sub = sub.strip()
                    if sub:
                        lines.append(sub)
            current_line.clear()

    for m in token_re.finditer(stream_text):
        font_name, tm_y, tj_arr, lit_str, hex_str, brk = m.groups()
        if font_name:
            active_font = font_name
        elif tm_y is not None:
            y_val = float(tm_y)
            if last_y is not None and abs(y_val - last_y) > 4.0:
                flush_line()
            last_y = y_val
        elif brk == "T*":
            flush_line()
        elif brk == "ET":
            current_line.append(" ")
        elif lit_str is not None:
            current_line.append(_unescape_pdf_string(lit_str))
        elif hex_str is not None:
            cmap = font_cmaps.get(active_font or "")
            current_line.append(_decode_pdf_hex_string(hex_str, cmap))
        elif tj_arr is not None:
            cmap = font_cmaps.get(active_font or "")
            for part_m in re.finditer(
                r"\(([^()\\]*(?:\\.[^()\\]*)*)\)|<([0-9A-Fa-f\s]+)>|(-?\d+(?:\.\d+)?)",
                tj_arr,
            ):
                p_lit, p_hex, p_kern = part_m.groups()
                if p_lit is not None:
                    current_line.append(_unescape_pdf_string(p_lit))
                elif p_hex is not None:
                    current_line.append(_decode_pdf_hex_string(p_hex, cmap))
                elif p_kern is not None and float(p_kern) <= -180.0:
                    current_line.append(" ")
    flush_line()
    return lines


def extract_pdf_text(file_bytes: bytes) -> str:
    """Extrae texto de un PDF usando pypdf si está disponible o decodificador nativo con ToUnicode."""
    try:
        from pypdf import PdfReader  # type: ignore

        reader = PdfReader(io.BytesIO(file_bytes))
        pages_text = [page.extract_text() or "" for page in reader.pages]
        joined = "\n".join(pages_text).strip()
        if joined:
            return joined
    except Exception:
        pass

    objs: Dict[int, bytes] = {}
    for m in re.finditer(rb"(\d+)\s+0\s+obj\b(.*?)endobj", file_bytes, re.DOTALL):
        objs[int(m.group(1))] = m.group(2)

    def decompress_obj_stream(obj_body: bytes) -> bytes:
        sm = re.search(rb"stream\r?\n(.*?)\r?\nendstream", obj_body, re.DOTALL)
        if not sm:
            return b""
        raw = sm.group(1)
        try:
            return zlib.decompress(raw)
        except Exception:
            return raw

    font_cmaps: Dict[str, Dict[int, str]] = {}
    for body in objs.values():
        for fname_b, fobj_b in re.findall(rb"(/F\d+)\s+(\d+)\s+0\s+R", body):
            fname = fname_b.decode("latin-1")
            fobj = objs.get(int(fobj_b), b"")
            tu_m = re.search(rb"/ToUnicode\s+(\d+)\s+0\s+R", fobj)
            if tu_m:
                tu_stream = decompress_obj_stream(objs.get(int(tu_m.group(1)), b""))
                if tu_stream:
                    font_cmaps[fname] = _parse_tounicode_cmap(
                        tu_stream.decode("latin-1", errors="ignore")
                    )

    extracted: List[str] = []
    for match in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", file_bytes, re.DOTALL):
        chunk = match.group(1)
        decoded_bytes = chunk
        try:
            decoded_bytes = zlib.decompress(chunk)
        except Exception:
            pass
        stream_str = decoded_bytes.decode("latin-1", errors="ignore")
        if "beginbfchar" in stream_str or "beginbfrange" in stream_str:
            continue
        if "Tj" in stream_str or "TJ" in stream_str:
            extracted.extend(_extract_text_from_pdf_stream(stream_str, font_cmaps))

    if extracted:
        return "\n".join(extracted)

    fallback_strings = re.findall(rb"[A-Za-z0-9 ,.;:/()\-%$#]{8,}", file_bytes)
    return "\n".join(s.decode("latin-1", errors="ignore") for s in fallback_strings[:200])


def _find_latest_data_file(
    extensions: Tuple[str, ...],
    preferred_names: Tuple[str, ...] = (),
    exclude_names: Tuple[str, ...] = (),
) -> Optional[Path]:
    """Busca primero nombres preferidos en /data y luego el archivo más reciente con esas extensiones."""
    if not DATA_DIR.exists():
        return None
    excluded_lower = {n.lower() for n in exclude_names}
    for name in preferred_names:
        candidate = DATA_DIR / name
        if candidate.exists() and candidate.name.lower() not in excluded_lower:
            return candidate
    matches = [
        p for p in DATA_DIR.iterdir()
        if p.is_file()
        and p.suffix.lower() in extensions
        and p.name.lower() not in excluded_lower
    ]
    if not matches:
        return None
    matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return matches[0]


def _resolve_override_path(override_path: Optional[str]) -> Optional[Path]:
    if not override_path:
        return None
    if override_path.startswith("cloud_upload::"):
        parts = override_path.split("::")
        if len(parts) >= 2 and parts[1].strip():
            candidate = CLOUD_UPLOADS_DIR / Path(parts[1].strip()).name
            if candidate.exists() and candidate.is_file():
                return candidate
        return None
    ov = Path(override_path)
    return ov if (ov.exists() and ov.is_file()) else None


def load_udo_document(uploaded_file, override_path: Optional[str] = None) -> Tuple[str, str]:
    """Devuelve (nombre_fuente, texto_extraido) desde archivo subido, expediente seleccionado o /data."""
    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        name = uploaded_file.name
        if name.lower().endswith(".pdf"):
            return name, extract_pdf_text(raw_bytes)
        return name, raw_bytes.decode("utf-8", errors="replace")

    ov = _resolve_override_path(override_path)
    if ov is not None and ov.suffix.lower() in (".pdf", ".txt", ".md", ".json"):
        if ov.suffix.lower() == ".pdf":
            return ov.name, extract_pdf_text(ov.read_bytes())
        return ov.name, ov.read_text(encoding="utf-8", errors="replace")

    pdf_file = _find_latest_data_file((".pdf",))
    if pdf_file is not None:
        return pdf_file.name, extract_pdf_text(pdf_file.read_bytes())
    txt_file = _find_latest_data_file((".txt", ".md"))
    if txt_file is not None:
        return txt_file.name, txt_file.read_text(encoding="utf-8", errors="replace")
    return "Sin documento UDO", ""


# ---------------------------------------------------------------------------
# Análisis heurístico del documento UDO para asistir el Checklist Técnico
# ---------------------------------------------------------------------------
CHECKLIST_ITEMS = [
    {
        "key": "uso_udo",
        "label": "1. Uso permitido UDO",
        "desc": "Zonificación permite vivienda unifamiliar (Single-Family Detached) por derecho.",
        "keywords": ["permitted", "zoning", "zonificación", "r-10", "r-20", "single-family", "vivienda unifamiliar", "uso principal", "uso permitido", "udo"],
        "fail_terms": ["prohibited", "not permitted", "commercial only", "industrial only", "no permitido"],
        "pass_terms": ["permitted by right", "compliant", "single-family", "vivienda unifamiliar", "permitido", "aprobado", "residencial"],
    },
    {
        "key": "retiros",
        "label": "2. Retiros (Setbacks)",
        "desc": "Retiros frontal, lateral y posterior permiten la huella edificable proyectada.",
        "keywords": ["setback", "retiro", "front yard", "side yard", "rear yard", "frontal:", "laterales:", "posterior:", "envelope", "huella edificable"],
        "fail_terms": ["insufficient envelope", "variance required", "non-compliant", "no cumple retiro"],
        "pass_terms": ["setback", "retiros", "compliant", "supports a", "envelope", "huella edificable"],
    },
    {
        "key": "servicios",
        "label": "3. Agua / Alcantarillado o Septic",
        "desc": "Disponibilidad verificada de agua y alcantarillado público o suelo apto para septic.",
        "keywords": ["water", "sewer", "septic", "utilities", "servicios públicos", "agua potable", "agua", "alcantarillado", "lcwsd"],
        "fail_terms": ["no water", "no sewer", "perc test failed", "unsuitable soil", "sin agua"],
        "pass_terms": ["municipal water", "sanitary sewer", "septic", "compliant", "available", "agua potable", "red pública", "lcwsd", "a pie de calle"],
    },
    {
        "key": "fema",
        "label": "4. Zona FEMA (Inundación)",
        "desc": "Lote fuera de zona de alto riesgo de inundación (Zone X preferible; sin Zone AE/VE).",
        "keywords": ["fema", "flood", "zone x", "floodplain", "inundable", "inundación", "wetlands"],
        "fail_terms": ["zone ae", "zone ve", "zone a ", "floodway", "high risk flood", "llanura de inundación"],
        "pass_terms": ["zone x", "zona no inundable", "minimal flood hazard", "outside 100-year", "no wetlands", "compliant"],
    },
    {
        "key": "servidumbres",
        "label": "5. Servidumbres (Easements)",
        "desc": "Sin servidumbres de paso, transmisión o drenaje que bloqueen la zona edificable.",
        "keywords": ["easement", "servidumbre", "encumbrance", "right-of-way", "access", "cero hoa", "comités restrictivos", "restrictivos"],
        "fail_terms": ["encroaches", "transmission easement", "pipeline crossing", "landlocked", "bloquea"],
        "pass_terms": ["no drainage", "standard 10 ft", "clear fee-simple", "compliant", "sin servidumbre", "cero hoa", "sin comités restrictivos"],
    },
]


def analyze_udo_for_checklist(udo_text: str) -> Dict[str, Dict[str, str]]:
    """Extrae evidencia textual y estado sugerido para cada ítem del checklist."""
    lines = [ln.strip() for ln in udo_text.splitlines() if ln.strip()]
    results: Dict[str, Dict[str, str]] = {}

    for item in CHECKLIST_ITEMS:
        matched_lines = [
            ln for ln in lines if any(kw in ln.lower() for kw in item["keywords"])
        ]
        snippet_text = (
            " | ".join(matched_lines[:3])
            if matched_lines
            else "Sin referencia directa detectada en el texto cargado."
        )
        lower_block = snippet_text.lower()

        if any(term in lower_block for term in item["fail_terms"]):
            suggested = "Falla"
        elif matched_lines and any(term in lower_block for term in item["pass_terms"]):
            suggested = "Cumple"
        else:
            suggested = "Por verificar"

        results[item["key"]] = {
            "suggested": suggested,
            "evidence": snippet_text[:340] + ("..." if len(snippet_text) > 340 else ""),
        }
    return results


# ---------------------------------------------------------------------------
# Carga y normalización del CSV de comparables (últimos 90 días)
# ---------------------------------------------------------------------------
REDFIN_COLUMN_MAP = {
    "ADDRESS": "address",
    "SOLD DATE": "close_date",
    "PRICE": "sold_price",
    "SQUARE FEET": "sqft",
    "$/SQUARE FEET": "price_per_sqft",
    "DAYS ON MARKET": "dom",
    "STATUS": "status",
    "BEDS": "beds",
    "BATHS": "baths",
    "YEAR BUILT": "year_built",
}


def _normalize_redfin_columns(df: pd.DataFrame) -> Tuple[pd.DataFrame, bool]:
    """Mapea automáticamente columnas crudas de exportación de Redfin al esquema estándar."""
    renamed: Dict[str, str] = {}
    upper_existing = {str(c).strip().upper(): c for c in df.columns}
    redfin_hits = 0
    for rf_col, std_col in REDFIN_COLUMN_MAP.items():
        if rf_col in upper_existing:
            orig_name = upper_existing[rf_col]
            if std_col not in [str(c).strip().lower() for c in df.columns]:
                renamed[orig_name] = std_col
            if rf_col in ("SOLD DATE", "SQUARE FEET", "$/SQUARE FEET", "DAYS ON MARKET"):
                redfin_hits += 1
    out = df.rename(columns=renamed) if renamed else df
    return out, redfin_hits >= 2


def _find_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    norm_map = {re.sub(r"[^a-z0-9]", "", c.lower()): c for c in df.columns}
    for cand in candidates:
        key = re.sub(r"[^a-z0-9]", "", cand.lower())
        if key in norm_map:
            return norm_map[key]
    return None


def load_comparables_csv(uploaded_file, override_path: Optional[str] = None) -> Tuple[str, pd.DataFrame]:
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        return uploaded_file.name, df
    ov = _resolve_override_path(override_path)
    if ov is not None and ov.suffix.lower() == ".csv":
        try:
            return ov.name, pd.read_csv(ov)
        except Exception:
            pass
    csv_file = _find_latest_data_file((".csv",), exclude_names=("pipeline_lotes.csv",))
    if csv_file is not None:
        df = pd.read_csv(csv_file)
        return csv_file.name, df
    return "Sin CSV", pd.DataFrame()


# ---------------------------------------------------------------------------
# Integración segura con RentCast API + Candado mensual anti-cobros (45/mes)
# ---------------------------------------------------------------------------
def _load_env_secret(var_name: str) -> str:
    """Wrapper compatible con el helper unificado st.secrets -> os.getenv -> .env."""
    return get_secret(var_name, "")


def load_rentcast_usage() -> Dict[str, object]:
    """Lee el contador mensual en /data/rentcast_usage.json y reinicia automáticamente cada mes."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    current_month = dt.date.today().strftime("%Y-%m")
    default_state: Dict[str, object] = {
        "month": current_month,
        "count": 0,
        "limit": RENTCAST_MONTHLY_LIMIT,
        "last_call": None,
    }
    if RENTCAST_USAGE_JSON.exists():
        try:
            saved = json.loads(RENTCAST_USAGE_JSON.read_text(encoding="utf-8"))
            if isinstance(saved, dict) and saved.get("month") == current_month:
                saved["count"] = int(saved.get("count", 0))
                saved["limit"] = RENTCAST_MONTHLY_LIMIT
                return saved
        except Exception:
            pass
    RENTCAST_USAGE_JSON.write_text(json.dumps(default_state, indent=2), encoding="utf-8")
    return default_state


def _increment_rentcast_usage(usage: Dict[str, object]) -> Dict[str, object]:
    usage = dict(usage)
    usage["month"] = dt.date.today().strftime("%Y-%m")
    usage["count"] = int(usage.get("count", 0)) + 1
    usage["limit"] = RENTCAST_MONTHLY_LIMIT
    usage["last_call"] = dt.datetime.now().isoformat(timespec="seconds")
    RENTCAST_USAGE_JSON.write_text(json.dumps(usage, indent=2), encoding="utf-8")
    return usage


def fetch_rentcast_comparables(
    api_key: str,
    address: str,
    bedrooms: int,
    bathrooms: float,
    square_footage: float,
) -> Tuple[bool, str, Optional[int]]:
    """
    Consulta GET https://api.rentcast.io/v1/avm/value con candado anti-cobros (45/mes),
    convierte `comparables` al esquema estándar y guarda caché local en /data/comparables_rentcast.csv.
    """
    usage = load_rentcast_usage()
    if int(usage["count"]) >= RENTCAST_MONTHLY_LIMIT:
        return (
            False,
            f"Bloqueado por candado anti-cobros: ya se alcanzó el límite mensual ({RENTCAST_MONTHLY_LIMIT}/{RENTCAST_MONTHLY_LIMIT}).",
            None,
        )

    clean_key = api_key.strip()
    if not clean_key:
        return False, "Ingresa tu RentCast API Key (o configúrala en .env como RENTCAST_API_KEY).", None
    if not address.strip():
        return False, "Ingresa la dirección del lote antes de consultar RentCast.", None

    baths_str = f"{bathrooms:g}"
    params = urllib.parse.urlencode(
        {
            "address": address.strip(),
            "propertyType": "Single Family",
            "bedrooms": int(bedrooms),
            "bathrooms": baths_str,
            "squareFootage": int(round(square_footage)),
            "compCount": 15,
            "daysOld": 90,
        }
    )
    url = f"{RENTCAST_AVM_URL}?{params}"
    req = urllib.request.Request(
        url,
        headers={
            "X-Api-Key": clean_key,
            "Accept": "application/json",
            "User-Agent": "TerravisionNC/1.0",
        },
        method="GET",
    )

    _increment_rentcast_usage(usage)

    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="ignore")[:220]
        except Exception:
            pass
        return False, f"Error HTTP {exc.code} desde RentCast: {detail or exc.reason}", None
    except Exception as exc:
        return False, f"Error de conexión con RentCast: {exc}", None

    comps = payload.get("comparables") or []
    if not comps:
        return False, "RentCast respondió correctamente pero no devolvió comparables en los últimos 90 días.", 0

    rows = []
    for c in comps:
        addr = c.get("formattedAddress") or c.get("addressLine1") or "Sin dirección"
        raw_date = (
            c.get("removedDate")
            or c.get("soldDate")
            or c.get("lastSaleDate")
            or c.get("lastSeenDate")
            or c.get("listedDate")
            or ""
        )
        close_date = str(raw_date)[:10] if raw_date else ""
        sold_price = c.get("price") or c.get("lastSalePrice")
        list_price = c.get("listPrice") or sold_price
        sqft_val = c.get("squareFootage")
        dom_val = c.get("daysOnMarket")
        try:
            sold_num = float(sold_price) if sold_price is not None else None
            sqft_num = float(sqft_val) if sqft_val is not None else None
        except (TypeError, ValueError):
            sold_num, sqft_num = None, None
        if not sold_num or not sqft_num or sold_num <= 0 or sqft_num <= 0:
            continue
        ppsf_val = round(sold_num / sqft_num, 2)
        rows.append(
            {
                "address": addr,
                "close_date": close_date,
                "list_price": list_price if list_price is not None else sold_num,
                "sold_price": sold_num,
                "sqft": sqft_num,
                "price_per_sqft": ppsf_val,
                "dom": dom_val if dom_val is not None else 0,
                "beds": c.get("bedrooms", ""),
                "baths": c.get("bathrooms", ""),
                "year_built": c.get("yearBuilt", ""),
                "msi": "",
            }
        )

    if not rows:
        return False, "Los comparables devueltos por RentCast no contenían precio y sqft válidos.", 0

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rc_df = pd.DataFrame(rows)
    rc_df["_has_yb"] = pd.to_numeric(rc_df["year_built"], errors="coerce").notna()
    rc_df = (
        rc_df.sort_values(by="_has_yb", ascending=False, kind="mergesort")
        .drop_duplicates(subset=["sold_price", "sqft"], keep="first")
        .drop(columns=["_has_yb"])
        .reset_index(drop=True)
    )
    rc_df.to_csv(RENTCAST_CACHE_CSV, index=False, encoding="utf-8")
    avm_est = payload.get("price")
    avm_note = f" (AVM RentCast: ${float(avm_est):,.0f})" if avm_est else ""
    return True, f"Se guardaron {len(rc_df)} comparables depurados en /data/comparables_rentcast.csv{avm_note}.", len(rc_df)


def compute_market_metrics(
    raw_df: pd.DataFrame,
    sqft_buildable: float,
    fallback_active_listings: int,
    only_new_build: bool = False,
    min_year_built: int = 2022,
    exclude_units: bool = True,
    excluded_indices: Optional[set] = None,
) -> Dict[str, object]:
    """Calcula KPIs de Mercadeo y Liquidez desde el CSV (Redfin/RentCast, deduplicador, filtro Unit/#, Obra Nueva y selección manual)."""
    empty_result: Dict[str, object] = {
        "sold_df": pd.DataFrame(),
        "included_df": pd.DataFrame(),
        "sold_count": 0,
        "visible_count": 0,
        "removed_dups": 0,
        "removed_units": 0,
        "active_count": fallback_active_listings,
        "active_source": "Manual",
        "avg_dom": 0.0,
        "msi": 0.0,
        "sale_to_list_pct": 0.0,
        "avg_price_per_sqft": 0.0,
        "arv": 0.0,
        "latest_comp_date": None,
        "latest_comp_age_days": None,
        "is_redfin": False,
        "has_year_built": False,
        "filter_warnings": [],
        "error": "El archivo CSV no contiene registros.",
    }
    if raw_df.empty:
        return empty_result

    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df, is_redfin = _normalize_redfin_columns(df)

    col_address = _find_col(df, ["address", "direccion", "property", "street"])
    col_status = _find_col(df, ["status", "estado"])
    col_list = _find_col(df, ["list_price", "listprice", "asking_price", "precio_lista"])
    col_sale = _find_col(df, ["sold_price", "sale_price", "saleprice", "close_price", "price", "precio_venta"])
    col_sqft = _find_col(df, ["sqft", "sq_ft", "square_feet", "living_area", "area_sqft", "gla"])
    col_ppsf = _find_col(df, ["price_per_sqft", "pricepersqft", "squarefeet", "ppsf", "usd_sqft", "precio_sqft"])
    col_dom = _find_col(df, ["dom", "days_on_market", "dias_mercado"])
    col_msi = _find_col(df, ["msi", "months_of_inventory", "meses_inventario", "months_supply"])
    col_close = _find_col(df, ["close_date", "sold_date", "fecha_cierre"])
    col_beds = _find_col(df, ["beds", "bedrooms", "habitaciones"])
    col_baths = _find_col(df, ["baths", "bathrooms", "banos"])
    col_year = _find_col(df, ["year_built", "yearbuilt", "year", "anio_construccion", "built"])
    col_active_col = _find_col(df, ["active_inventory", "active_listings", "inventario_activo"])

    missing = []
    if not col_sale:
        missing.append("sold_price / PRICE")
    if not col_sqft:
        missing.append("sqft / SQUARE FEET")
    if not col_dom:
        missing.append("dom / DAYS ON MARKET")
    if missing:
        empty_result["is_redfin"] = is_redfin
        empty_result["error"] = f"Faltan columnas obligatorias en el CSV: {', '.join(missing)}"
        return empty_result

    for num_col in [col_list, col_sale, col_sqft, col_ppsf, col_dom, col_msi, col_year]:
        if num_col:
            df[num_col] = pd.to_numeric(
                df[num_col].astype(str).str.replace(r"[$,%\s]", "", regex=True),
                errors="coerce",
            )

    active_count = fallback_active_listings
    active_source = "Parámetro manual"

    if col_status:
        status_norm = df[col_status].astype(str).str.strip().str.lower()
        sold_mask = status_norm.isin(["sold", "closed", "vendido", "cerrado"])
        active_mask = status_norm.isin(["active", "activo", "pending", "for sale"])
        if col_close:
            has_close_date = df[col_close].notna() & df[col_close].astype(str).str.strip().ne("")
            sold_mask = sold_mask | ((status_norm.isin(["", "nan", "none"])) & has_close_date)
        sold_df = df[sold_mask].copy()
        if active_mask.sum() > 0:
            active_count = int(active_mask.sum())
            active_source = "CSV (filas Active)"
    else:
        sold_df = df[df[col_sale].notna() & (df[col_sale] > 0)].copy()

    if col_active_col and active_source == "Parámetro manual":
        vals = pd.to_numeric(df[col_active_col], errors="coerce").dropna()
        if not vals.empty:
            active_count = int(round(vals.median()))
            active_source = f"CSV ({col_active_col})"

    sold_df = sold_df[sold_df[col_sale].notna() & (sold_df[col_sale] > 0) & (sold_df[col_sqft] > 0)].copy()
    if sold_df.empty:
        empty_result["active_count"] = active_count
        empty_result["active_source"] = active_source
        empty_result["is_redfin"] = is_redfin
        empty_result["error"] = "No se encontraron comparables vendidos válidos (sold_price > 0 y sqft > 0)."
        return empty_result

    filter_warnings: List[str] = []

    before_dedup = len(sold_df)
    sold_df["_has_valid_year"] = sold_df[col_year].notna() if col_year else False
    sold_df = (
        sold_df.sort_values(by="_has_valid_year", ascending=False, kind="mergesort")
        .drop_duplicates(subset=[col_sale, col_sqft], keep="first")
        .drop(columns=["_has_valid_year"])
        .copy()
    )
    removed_dups = before_dedup - len(sold_df)

    removed_units = 0
    if exclude_units and col_address:
        unit_pattern = r"(?:#|\bunit\b|\bapt\b|\bsuite\b)"
        is_unit = sold_df[col_address].astype(str).str.contains(unit_pattern, case=False, regex=True, na=False)
        if is_unit.any():
            filtered_units = sold_df[~is_unit].copy()
            if filtered_units.empty:
                filter_warnings.append(
                    "El filtro de Townhomes/Unidades (`#`, `Unit`, `Apt`, `Suite`) dejó 0 comparables. "
                    "Se mantienen los comparables disponibles para no romper el cálculo."
                )
            else:
                removed_units = int(is_unit.sum())
                sold_df = filtered_units

    has_year_built = bool(col_year and sold_df[col_year].notna().any())

    if only_new_build:
        if not has_year_built:
            filter_warnings.append(
                "El CSV actual no contiene datos válidos en la columna `year_built`. "
                "Se mantienen todos los comparables para no interrumpir el cálculo."
            )
        else:
            filtered_yb = sold_df[sold_df[col_year] >= float(min_year_built)].copy()
            if filtered_yb.empty:
                filter_warnings.append(
                    f"El filtro Obra Nueva (`year_built ≥ {min_year_built}`) dejó 0 comparables. "
                    f"Se mantienen los {len(sold_df)} comparables disponibles para no romper el cálculo."
                )
            else:
                sold_df = filtered_yb

    sold_df = sold_df.reset_index(drop=True)

    computed_ppsf = sold_df[col_sale] / sold_df[col_sqft]
    if col_ppsf and sold_df[col_ppsf].notna().any():
        sold_df["_price_per_sqft"] = sold_df[col_ppsf].where(sold_df[col_ppsf] > 0, computed_ppsf)
    else:
        sold_df["_price_per_sqft"] = computed_ppsf

    if col_list and sold_df[col_list].notna().any():
        valid_list = sold_df[col_list].where(sold_df[col_list] > 0)
        sold_df["_sale_to_list_pct"] = (sold_df[col_sale] / valid_list) * 100.0
    else:
        sold_df["_sale_to_list_pct"] = 100.0

    excluded_set = excluded_indices or set()
    included_mask = np.asarray(~sold_df.index.isin(excluded_set), dtype=bool)
    if int(included_mask.sum()) == 0:
        filter_warnings.append(
            "Todos los comparables fueron desmarcados manualmente. "
            "Se mantienen todos los comparables visibles en el cálculo hasta que marques al menos uno en `Incluir`."
        )
        calc_df = sold_df
        effective_included_mask = np.ones(len(sold_df), dtype=bool)
    else:
        calc_df = sold_df.loc[included_mask].copy()
        effective_included_mask = included_mask

    sale_to_list_series = calc_df["_sale_to_list_pct"].dropna()
    sale_to_list_avg = float(sale_to_list_series.mean()) if not sale_to_list_series.empty else 100.0

    sold_count = len(calc_df)
    visible_count = len(sold_df)
    monthly_absorption = sold_count / 3.0
    if col_msi and calc_df[col_msi].dropna().gt(0).any():
        msi = float(calc_df[col_msi].dropna().mean())
        active_source = "CSV (columna msi)"
    else:
        msi = (active_count / monthly_absorption) if monthly_absorption > 0 else 0.0

    dom_series = calc_df[col_dom].dropna()
    avg_dom = float(dom_series.mean()) if not dom_series.empty else 0.0
    avg_ppsf = float(calc_df["_price_per_sqft"].mean())
    arv = sqft_buildable * avg_ppsf

    latest_comp_date: Optional[dt.date] = None
    latest_comp_age_days: Optional[int] = None
    if col_close:
        parsed_dates = pd.to_datetime(calc_df[col_close], errors="coerce").dropna()
        if not parsed_dates.empty:
            latest_ts = parsed_dates.max()
            latest_comp_date = latest_ts.date()
            latest_comp_age_days = (dt.date.today() - latest_comp_date).days

    display_cols: Dict[str, object] = {"Incluir": [True] * visible_count}
    if col_address:
        display_cols["Dirección"] = sold_df[col_address]
    if col_year:
        display_cols["Año"] = sold_df[col_year]
    if col_close:
        display_cols["Fecha Cierre"] = sold_df[col_close]
    if col_list:
        display_cols["Precio Lista ($)"] = sold_df[col_list]
    display_cols["Precio Venta ($)"] = sold_df[col_sale]
    display_cols["SqFt"] = sold_df[col_sqft]
    display_cols["$/SqFt"] = sold_df["_price_per_sqft"]
    display_cols["Sale/List (%)"] = sold_df["_sale_to_list_pct"]
    display_cols["DOM"] = sold_df[col_dom]
    if col_msi:
        display_cols["MSI"] = sold_df[col_msi]
    if col_beds:
        display_cols["Beds"] = sold_df[col_beds]
    if col_baths:
        display_cols["Baths"] = sold_df[col_baths]

    clean_display_df = pd.DataFrame(display_cols).reset_index(drop=True)
    included_display_df = clean_display_df.loc[np.asarray(effective_included_mask, dtype=bool)].drop(columns=["Incluir"]).reset_index(drop=True)

    return {
        "sold_df": clean_display_df,
        "included_df": included_display_df,
        "sold_count": sold_count,
        "visible_count": visible_count,
        "removed_dups": removed_dups,
        "removed_units": removed_units,
        "active_count": active_count,
        "active_source": active_source,
        "avg_dom": avg_dom,
        "msi": msi,
        "sale_to_list_pct": sale_to_list_avg,
        "avg_price_per_sqft": avg_ppsf,
        "arv": arv,
        "latest_comp_date": latest_comp_date,
        "latest_comp_age_days": latest_comp_age_days,
        "is_redfin": is_redfin,
        "has_year_built": has_year_built,
        "filter_warnings": filter_warnings,
        "error": None,
    }


# ---------------------------------------------------------------------------
# Motor Financiero Build-to-Sell + Ciclo de Capital
# ---------------------------------------------------------------------------
def compute_financials(
    arv: float,
    asking_price: float,
    sqft_buildable: float,
    hard_cost_per_sqft: float,
    soft_costs_pct: float,
    financing_pct: float,
    closing_sales_pct: float,
    min_net_roi_pct: float,
    construction_months: float = BASE_CONSTRUCTION_MONTHS,
    avg_dom: float = 0.0,
    site_work_costs: float = 0.0,
) -> Dict[str, float]:
    """
    Calcula estructura de costos (incluyendo Site Work / Impact Fees / Séptico),
    utilidad neta, Net ROI %, Valor Residual del Suelo, Ciclo Total de Capital y ROI Anualizado.
    """
    s_rate = soft_costs_pct / 100.0
    effective_financing_pct = financing_pct * (construction_months / BASE_CONSTRUCTION_MONTHS)
    f_rate = effective_financing_pct / 100.0
    c_rate = closing_sales_pct / 100.0
    r_min = min_net_roi_pct / 100.0

    hard_costs = sqft_buildable * hard_cost_per_sqft
    soft_costs = hard_costs * s_rate
    financing_costs = (asking_price + hard_costs + site_work_costs + soft_costs) * f_rate
    closing_sales_costs = arv * c_rate

    total_cost = (
        asking_price
        + hard_costs
        + site_work_costs
        + soft_costs
        + financing_costs
        + closing_sales_costs
    )
    net_profit = arv - total_cost
    net_roi_pct = (net_profit / total_cost * 100.0) if total_cost > 0 else 0.0

    dom_months = avg_dom / 30.0
    capital_cycle_months = construction_months + dom_months
    annualized_roi_pct = (
        net_roi_pct * (12.0 / capital_cycle_months) if capital_cycle_months > 0 else 0.0
    )
    monthly_financing_cost = (
        financing_costs / construction_months if construction_months > 0 else 0.0
    )

    max_total_cost = arv / (1.0 + r_min) if (1.0 + r_min) > 0 else 0.0
    residual_land_value = ((max_total_cost - closing_sales_costs) / (1.0 + f_rate)) - (
        hard_costs + site_work_costs + soft_costs
    )
    land_spread = residual_land_value - asking_price

    return {
        "arv": arv,
        "asking_price": asking_price,
        "hard_costs": hard_costs,
        "site_work_costs": site_work_costs,
        "soft_costs": soft_costs,
        "financing_pct_base": financing_pct,
        "effective_financing_pct": effective_financing_pct,
        "financing_costs": financing_costs,
        "monthly_financing_cost": monthly_financing_cost,
        "closing_sales_costs": closing_sales_costs,
        "total_cost": total_cost,
        "net_profit": net_profit,
        "net_roi_pct": net_roi_pct,
        "construction_months": construction_months,
        "dom_months": dom_months,
        "capital_cycle_months": capital_cycle_months,
        "annualized_roi_pct": annualized_roi_pct,
        "residual_land_value": residual_land_value,
        "land_spread": land_spread,
    }


# ---------------------------------------------------------------------------
# Pipeline de Lotes Evaluados (/data/pipeline_lotes.csv) y Ficha Ejecutiva
# ---------------------------------------------------------------------------
def load_pipeline_df() -> pd.DataFrame:
    if PIPELINE_CSV.exists():
        try:
            df = pd.read_csv(PIPELINE_CSV)
            for col in PIPELINE_COLUMNS:
                if col not in df.columns:
                    df[col] = None
            return df[PIPELINE_COLUMNS]
        except Exception:
            pass
    return pd.DataFrame(columns=PIPELINE_COLUMNS)


def save_lot_to_pipeline(record: Dict[str, object]) -> pd.DataFrame:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = load_pipeline_df()
    new_row = pd.DataFrame([{col: record.get(col) for col in PIPELINE_COLUMNS}])
    updated = pd.concat([df, new_row], ignore_index=True)
    updated.to_csv(PIPELINE_CSV, index=False, encoding="utf-8")
    return updated


def clear_pipeline() -> None:
    if PIPELINE_CSV.exists():
        PIPELINE_CSV.unlink()


def build_executive_sheet_md(
    *,
    lot_address: str,
    udo_source: str,
    csv_source: str,
    financing_model: str,
    verdict: str,
    reasons: List[str],
    fin: Dict[str, float],
    market: Dict[str, object],
    bim: Dict[str, object],
    checklist_states: Dict[str, str],
    fin_rows: List[Dict[str, object]],
    stress_records: List[Dict[str, object]],
    selected_stress_sc: str,
    ceiling_val: float,
    target_roi_floor: float,
    sqft_buildable: float,
    hard_cost_per_sqft: float,
    rc_beds: int,
    rc_baths: float,
) -> str:
    today_str = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        f"# Ficha Ejecutiva Terravision — {lot_address}",
        f"- **Fecha de emisión:** {today_str}",
        f"- **Veredicto Automático:** **{verdict}**",
        f"- **Modelo Financiero:** {financing_model}",
        f"- **Documento UDO / Ficha:** `{udo_source}` | **Comparables:** `{csv_source}`",
        f"- **Especificación del proyecto:** {sqft_buildable:,.0f} sqft • {rc_beds} hab / {rc_baths:g} baños • Hard Cost ${hard_cost_per_sqft:,.2f}/sqft • Obra {fin['construction_months']:.1f} meses (Ciclo {fin['capital_cycle_months']:.2f} meses)",
        "",
        "## 1. Motivos del Veredicto",
    ]
    for r in reasons:
        lines.append(f"- {r}")

    lines.extend(
        [
            "",
            "## 2. Resumen Financiero y Retorno",
            "| Indicador | Valor |",
            "| :--- | ---: |",
            f"| ARV Estimado | ${fin['arv']:,.0f} |",
            f"| $/SqFt Promedio (depurado) | ${float(market['avg_price_per_sqft']):,.2f} |",
            f"| Asking Price del Lote | ${fin['asking_price']:,.0f} |",
            f"| Site Work / Impact Fees / Séptico | ${fin['site_work_costs']:,.0f} |",
            f"| Costo Total del Proyecto | ${fin['total_cost']:,.0f} |",
            f"| Utilidad Neta Proyectada | ${fin['net_profit']:,.0f} |",
            f"| **Net ROI** | **{fin['net_roi_pct']:.2f}%** |",
            f"| **ROI Anualizado** | **{fin['annualized_roi_pct']:.2f}%** |",
            f"| **Valor Residual del Suelo** | **${fin['residual_land_value']:,.0f}** |",
            f"| **Precio Techo bajo estrés ({selected_stress_sc}, ROI ≥ {target_roi_floor:.0f}%)** | **${max(ceiling_val, 0.0):,.0f}** |",
            f"| DOM Promedio / MSI / Sale-to-List | {float(market['avg_dom']):.1f} d / {float(market['msi']):.2f} m / {float(market['sale_to_list_pct']):.1f}% |",
            "",
            "## 3. Desglose Detallado de Costos",
            "| Concepto | Monto (USD) | % del ARV |",
            "| :--- | ---: | ---: |",
        ]
    )
    for row in fin_rows:
        lines.append(
            f"| {row['Concepto']} | ${float(row['Monto (USD)']):,.0f} | {float(row['% del ARV']):.1f}% |"
        )

    lines.extend(
        [
            "",
            "## 4. Simulador de Estrés y Plan B",
            "| Escenario | ARV ($) | Costo Total ($) | Utilidad Neta ($) | Net ROI (%) | Precio Techo Lote ($) | Veredicto |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | :---: |",
        ]
    )
    for sc in stress_records:
        lines.append(
            f"| {sc['Escenario']} | ${float(sc['ARV ($)']):,.0f} | ${float(sc['Costo Total ($)']):,.0f} | "
            f"${float(sc['Utilidad Neta ($)']):,.0f} | {float(sc['Net ROI (%)']):.1f}% | "
            f"${float(sc['Precio Techo Lote ($)']):,.0f} | {sc['Veredicto']} |"
        )

    lines.extend(["", "## 5. Checklist Técnico Eliminatorio & Gobernanza BIM"])
    for item in CHECKLIST_ITEMS:
        lines.append(f"- **{item['label']}:** {checklist_states.get(item['key'], 'Por verificar')}")
    lines.append(
        f"- **Salud BIM (ISO 19650 / 4D-5D):** {bim['status']} ({bim['score']:.0f}/100) • "
        f"{bim['lod_target']} • SPI {float(bim['spi']):.2f} • CPI {float(bim['cpi']):.2f} • "
        f"Clash {float(bim['clash_resolved_pct']):.0f}% • 360° {bim['visual_360_weekly']}"
    )

    inc_df: pd.DataFrame = market.get("included_df", pd.DataFrame())  # type: ignore[assignment]
    lines.extend(["", f"## 6. Comparables Depurados Usados en el Cálculo ({len(inc_df)})"])
    if not inc_df.empty:
        cols = list(inc_df.columns)
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
        for _, r in inc_df.iterrows():
            vals = []
            for c in cols:
                v = r[c]
                if pd.isna(v):
                    vals.append("—")
                elif c in ("Precio Lista ($)", "Precio Venta ($)"):
                    vals.append(f"${float(v):,.0f}")
                elif c == "$/SqFt":
                    vals.append(f"${float(v):,.2f}")
                elif c == "Sale/List (%)":
                    vals.append(f"{float(v):.1f}%")
                elif c in ("Año", "DOM", "SqFt"):
                    vals.append(f"{float(v):,.0f}")
                else:
                    vals.append(str(v))
            lines.append("| " + " | ".join(vals) + " |")
    else:
        lines.append("_Sin comparables disponibles._")

    return "\n".join(lines) + "\n"


def build_executive_sheet_html(
    *,
    lot_address: str,
    udo_source: str,
    csv_source: str,
    financing_model: str,
    verdict: str,
    reasons: List[str],
    fin: Dict[str, float],
    market: Dict[str, object],
    bim: Dict[str, object],
    checklist_states: Dict[str, str],
    fin_rows: List[Dict[str, object]],
    stress_records: List[Dict[str, object]],
    selected_stress_sc: str,
    ceiling_val: float,
    target_roi_floor: float,
    sqft_buildable: float,
    hard_cost_per_sqft: float,
    rc_beds: int,
    rc_baths: float,
) -> str:
    today_str = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    banner_bg = {"GO": "#d1fae5", "PRECAUCIÓN": "#fef3c7", "NO-GO": "#fee2e2"}.get(verdict, "#f1f5f9")
    banner_fg = {"GO": "#065f46", "PRECAUCIÓN": "#92400e", "NO-GO": "#991b1b"}.get(verdict, "#0f172a")
    banner_bd = {"GO": "#059669", "PRECAUCIÓN": "#d97706", "NO-GO": "#dc2626"}.get(verdict, "#64748b")

    reasons_li = "".join(f"<li>{html.escape(str(r))}</li>" for r in reasons)
    fin_trs = "".join(
        f"<tr><td>{html.escape(str(row['Concepto']))}</td>"
        f"<td class='num'>${float(row['Monto (USD)']):,.0f}</td>"
        f"<td class='num'>{float(row['% del ARV']):.1f}%</td></tr>"
        for row in fin_rows
    )
    stress_trs = "".join(
        f"<tr><td>{html.escape(str(sc['Escenario']))}</td>"
        f"<td class='num'>${float(sc['ARV ($)']):,.0f}</td>"
        f"<td class='num'>${float(sc['Costo Total ($)']):,.0f}</td>"
        f"<td class='num'>${float(sc['Utilidad Neta ($)']):,.0f}</td>"
        f"<td class='num'>{float(sc['Net ROI (%)']):.1f}%</td>"
        f"<td class='num'>${float(sc['Precio Techo Lote ($)']):,.0f}</td>"
        f"<td class='ctr'>{html.escape(str(sc['Veredicto']))}</td></tr>"
        for sc in stress_records
    )
    chk_li = "".join(
        f"<li><strong>{html.escape(item['label'])}:</strong> {html.escape(checklist_states.get(item['key'], 'Por verificar'))}</li>"
        for item in CHECKLIST_ITEMS
    )

    inc_df: pd.DataFrame = market.get("included_df", pd.DataFrame())  # type: ignore[assignment]
    if not inc_df.empty:
        comp_headers = "".join(f"<th>{html.escape(str(c))}</th>" for c in inc_df.columns)
        comp_rows_html = []
        for _, r in inc_df.iterrows():
            tds = []
            for c in inc_df.columns:
                v = r[c]
                if pd.isna(v):
                    txt = "—"
                elif c in ("Precio Lista ($)", "Precio Venta ($)"):
                    txt = f"${float(v):,.0f}"
                elif c == "$/SqFt":
                    txt = f"${float(v):,.2f}"
                elif c == "Sale/List (%)":
                    txt = f"{float(v):.1f}%"
                elif c in ("Año", "DOM", "SqFt"):
                    txt = f"{float(v):,.0f}"
                else:
                    txt = str(v)
                cls = "num" if c not in ("Dirección", "Fecha Cierre") else ""
                tds.append(f"<td class='{cls}'>{html.escape(txt)}</td>")
            comp_rows_html.append("<tr>" + "".join(tds) + "</tr>")
        comps_table = f"<table><thead><tr>{comp_headers}</tr></thead><tbody>{''.join(comp_rows_html)}</tbody></table>"
    else:
        comps_table = "<p><em>Sin comparables disponibles.</em></p>"

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8" />
<title>Ficha Ejecutiva Terravision — {html.escape(lot_address)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; color: #0f172a; margin: 28px; line-height: 1.45; }}
  h1 {{ margin: 0 0 4px 0; font-size: 22px; }}
  h2 {{ margin: 22px 0 8px 0; font-size: 15px; border-bottom: 2px solid #e2e8f0; padding-bottom: 4px; color: #0f766e; text-transform: uppercase; letter-spacing: 0.04em; }}
  .meta {{ font-size: 12.5px; color: #475569; margin-bottom: 14px; }}
  .banner {{ background: {banner_bg}; color: {banner_fg}; border-left: 8px solid {banner_bd}; padding: 14px 18px; border-radius: 8px; margin-bottom: 16px; }}
  .banner-title {{ font-size: 20px; font-weight: 800; margin: 0 0 6px 0; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 14px; }}
  .kpi {{ border: 1px solid #cbd5e1; border-radius: 8px; padding: 10px 12px; background: #f8fafc; }}
  .kpi-lbl {{ font-size: 11px; text-transform: uppercase; color: #64748b; font-weight: 700; }}
  .kpi-val {{ font-size: 18px; font-weight: 800; margin-top: 2px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; margin-top: 6px; }}
  th, td {{ border: 1px solid #e2e8f0; padding: 6px 8px; text-align: left; }}
  th {{ background: #f1f5f9; font-weight: 700; }}
  td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  td.ctr {{ text-align: center; }}
  @media print {{ body {{ margin: 12mm; }} .no-print {{ display: none; }} }}
</style>
</head>
<body>
  <div class="no-print" style="margin-bottom:12px;">
    <button onclick="window.print()" style="padding:7px 14px;font-weight:700;cursor:pointer;">🖨️ Imprimir / Guardar como PDF</button>
  </div>
  <h1>Ficha Ejecutiva Terravision — {html.escape(lot_address)}</h1>
  <div class="meta">
    Emitido: {today_str} • Modelo: <strong>{html.escape(financing_model)}</strong> •
    Proyecto: {sqft_buildable:,.0f} sqft ({rc_beds} hab / {rc_baths:g} baños) • Hard Cost ${hard_cost_per_sqft:,.2f}/sqft •
    Obra {fin['construction_months']:.1f}m (Ciclo {fin['capital_cycle_months']:.2f}m) •
    UDO: {html.escape(udo_source)} • CSV: {html.escape(csv_source)}
  </div>
  <div class="banner">
    <div class="banner-title">VEREDICTO: {html.escape(verdict)}</div>
    <ul style="margin:4px 0 0 18px;padding:0;font-size:13px;">{reasons_li}</ul>
  </div>
  <div class="kpis">
    <div class="kpi"><div class="kpi-lbl">ARV Estimado</div><div class="kpi-val">${fin['arv']:,.0f}</div><div class="meta" style="margin:0;">${float(market['avg_price_per_sqft']):,.2f}/sqft</div></div>
    <div class="kpi"><div class="kpi-lbl">Net ROI / Anualizado</div><div class="kpi-val">{fin['net_roi_pct']:.1f}%</div><div class="meta" style="margin:0;">Anualizado: {fin['annualized_roi_pct']:.1f}%</div></div>
    <div class="kpi"><div class="kpi-lbl">Valor Residual Suelo</div><div class="kpi-val">${fin['residual_land_value']:,.0f}</div><div class="meta" style="margin:0;">Asking: ${fin['asking_price']:,.0f}</div></div>
    <div class="kpi"><div class="kpi-lbl">Precio Techo Estrés</div><div class="kpi-val">${max(ceiling_val, 0.0):,.0f}</div><div class="meta" style="margin:0;">{html.escape(selected_stress_sc)} (≥{target_roi_floor:.0f}%)</div></div>
  </div>
  <h2>Desglose Financiero (incluyendo Site Work / Impact Fees)</h2>
  <table><thead><tr><th>Concepto</th><th>Monto (USD)</th><th>% del ARV</th></tr></thead><tbody>{fin_trs}</tbody></table>
  <h2>Simulador de Estrés y Plan B</h2>
  <table><thead><tr><th>Escenario</th><th>ARV ($)</th><th>Costo Total ($)</th><th>Utilidad Neta ($)</th><th>Net ROI (%)</th><th>Precio Techo ($)</th><th>Veredicto</th></tr></thead><tbody>{stress_trs}</tbody></table>
  <h2>Checklist Técnico Eliminatorio y Gobernanza BIM</h2>
  <ul style="font-size:13px;margin:4px 0 0 18px;">
    {chk_li}
    <li><strong>Salud BIM (ISO 19650 / 4D-5D):</strong> {html.escape(str(bim['status']))} ({float(bim['score']):.0f}/100) • {html.escape(str(bim['lod_target']))} • SPI {float(bim['spi']):.2f} • CPI {float(bim['cpi']):.2f} • Clash {float(bim['clash_resolved_pct']):.0f}% • 360° {html.escape(str(bim['visual_360_weekly']))}</li>
  </ul>
  <h2>Comparables Depurados Usados en el Cálculo ({len(inc_df)})</h2>
  {comps_table}
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Motor de Gobernanza y Salud BIM (ISO 19650 / 4D-5D)
# ---------------------------------------------------------------------------
def evaluate_bim_health(
    lod_target: str,
    spi: float,
    cpi: float,
    clash_resolved_pct: float,
    visual_360_weekly: str,
) -> Dict[str, object]:
    """Evalúa la salud BIM 4D/5D y genera alertas/bloqueos para el semáforo."""
    nogo_reasons: List[str] = []
    caution_reasons: List[str] = []

    if spi < 0.85:
        nogo_reasons.append(
            f"BIM 4D crítico: SPI = {spi:.2f} (< 0.85) indica atraso severo de cronograma (>15%)."
        )
    elif spi < 0.90:
        caution_reasons.append(
            f"Alerta crítica BIM 4D: SPI = {spi:.2f} (< 0.90) — riesgo alto de extensión de obra y sobrecosto financiero."
        )
    elif spi < 0.95:
        caution_reasons.append(
            f"Alerta BIM 4D: SPI = {spi:.2f} (< 0.95) — desviación temprana de cronograma."
        )

    if cpi < 0.85:
        nogo_reasons.append(
            f"BIM 5D crítico: CPI = {cpi:.2f} (< 0.85) indica sobrecosto severo de obra (>15%)."
        )
    elif cpi < 0.90:
        caution_reasons.append(
            f"Alerta crítica BIM 5D: CPI = {cpi:.2f} (< 0.90) — erosión crítica de presupuesto y margen."
        )
    elif cpi < 0.95:
        caution_reasons.append(
            f"Alerta BIM 5D: CPI = {cpi:.2f} (< 0.95) — desviación presupuestal bajo seguimiento."
        )

    if spi < 0.90 and cpi < 0.90 and not nogo_reasons:
        nogo_reasons.append(
            f"Doble desviación crítica BIM 4D/5D: SPI ({spi:.2f}) y CPI ({cpi:.2f}) ambos < 0.90 (NO-GO)."
        )

    if clash_resolved_pct < 80:
        nogo_reasons.append(
            f"Clash Detection insuficiente ({clash_resolved_pct:.0f}% < 80%): alto riesgo de retrabajos en campo."
        )
    elif clash_resolved_pct < 95:
        caution_reasons.append(
            f"Clash Detection incompleto ({clash_resolved_pct:.0f}% < 95%): resolver interferencias antes de obra."
        )

    if visual_360_weekly != "Sí":
        caution_reasons.append(
            "Seguimiento visual de obra 360° semanal desactivado (menor trazabilidad ISO 19650)."
        )

    if lod_target in ("LOD 200", "LOD 300"):
        caution_reasons.append(
            f"LOD contractual ({lod_target}) inferior al recomendado (LOD 350/400) para control 5D preciso."
        )

    spi_score = min(max(spi, 0.0), 1.0) * 35.0
    cpi_score = min(max(cpi, 0.0), 1.0) * 35.0
    clash_score = (min(max(clash_resolved_pct, 0.0), 100.0) / 100.0) * 15.0
    vis_score = 10.0 if visual_360_weekly == "Sí" else 0.0
    lod_score = 5.0 if lod_target in ("LOD 350", "LOD 350/400", "LOD 400", "LOD 500") else 2.0
    score = round(spi_score + cpi_score + clash_score + vis_score + lod_score, 1)

    if nogo_reasons or spi < 0.90 or cpi < 0.90:
        status = "CRÍTICA"
        badge_class = "bim-badge-crit"
        kpi_delta_cls = "kpi-delta-neg"
    elif caution_reasons:
        status = "ALERTA"
        badge_class = "bim-badge-warn"
        kpi_delta_cls = "kpi-delta-warn"
    else:
        status = "ÓPTIMA"
        badge_class = "bim-badge-ok"
        kpi_delta_cls = "kpi-delta-pos"

    return {
        "lod_target": lod_target,
        "spi": spi,
        "cpi": cpi,
        "clash_resolved_pct": clash_resolved_pct,
        "visual_360_weekly": visual_360_weekly,
        "status": status,
        "score": score,
        "badge_class": badge_class,
        "kpi_delta_cls": kpi_delta_cls,
        "nogo_reasons": nogo_reasons,
        "caution_reasons": caution_reasons,
    }


# ---------------------------------------------------------------------------
# Motor de Veredicto Automático (GO / PRECAUCIÓN / NO-GO)
# ---------------------------------------------------------------------------
def evaluate_verdict(
    checklist_states: Dict[str, str],
    market: Dict[str, object],
    fin: Dict[str, float],
    bim: Dict[str, object],
    min_net_roi_pct: float,
    max_dom: int,
) -> Tuple[str, str, List[str]]:
    """Devuelve (veredicto, css_class, lista_de_motivos)."""
    failed_items = [
        item["label"]
        for item in CHECKLIST_ITEMS
        if checklist_states.get(item["key"]) == "Falla"
    ]
    pending_items = [
        item["label"]
        for item in CHECKLIST_ITEMS
        if checklist_states.get(item["key"]) == "Por verificar"
    ]

    nogo_reasons: List[str] = []
    caution_reasons: List[str] = []

    if failed_items:
        nogo_reasons.append(
            f"Checklist Técnico Eliminatorio fallido: {', '.join(failed_items)} (NO-GO automático)."
        )

    if market.get("error"):
        nogo_reasons.append(f"Datos de comparables inválidos: {market['error']}")
    else:
        avg_dom = float(market["avg_dom"])
        msi = float(market["msi"])
        stl = float(market["sale_to_list_pct"])

        if avg_dom > max_dom * 1.5:
            nogo_reasons.append(
                f"DOM promedio ({avg_dom:.1f} días) supera críticamente el límite máximo ({max_dom} días)."
            )
        elif avg_dom > max_dom:
            caution_reasons.append(
                f"DOM promedio ({avg_dom:.1f} días) excede el objetivo máximo ({max_dom} días)."
            )

        if msi > 6.0:
            caution_reasons.append(
                f"Meses de Inventario elevados (MSI = {msi:.1f} meses; mercado lento > 6.0 meses)."
            )
        if stl < 96.0:
            caution_reasons.append(
                f"Sale-to-List Ratio bajo ({stl:.1f}%; descuentos relevantes en cierre < 96%)."
            )

    net_roi = fin["net_roi_pct"]
    residual = fin["residual_land_value"]
    asking = fin["asking_price"]

    if fin["net_profit"] <= 0:
        nogo_reasons.append(
            f"Proyecto con pérdida proyectada (Utilidad Neta: ${fin['net_profit']:,.0f}, Net ROI: {net_roi:.1f}%)."
        )
    elif net_roi < (min_net_roi_pct - 5.0):
        nogo_reasons.append(
            f"Net ROI ({net_roi:.1f}%) está más de 5 puntos por debajo del mínimo requerido ({min_net_roi_pct:.1f}%)."
        )
    elif net_roi < min_net_roi_pct:
        caution_reasons.append(
            f"Net ROI ({net_roi:.1f}%) por debajo del mínimo objetivo ({min_net_roi_pct:.1f}%) "
            f"con {fin['construction_months']:.1f} meses de obra. Negociar lote a ≤ ${max(residual, 0):,.0f}."
        )

    if asking > residual and net_roi >= (min_net_roi_pct - 5.0) and fin["net_profit"] > 0:
        msg = (
            f"Asking Price (${asking:,.0f}) excede el Valor Residual del Suelo (${residual:,.0f}) "
            f"en ${asking - residual:,.0f}."
        )
        if msg not in caution_reasons:
            caution_reasons.append(msg)

    if pending_items:
        caution_reasons.append(
            f"Ítems técnicos pendientes de verificación final: {', '.join(pending_items)}."
        )

    nogo_reasons.extend(bim["nogo_reasons"])  # type: ignore[arg-type]
    caution_reasons.extend(bim["caution_reasons"])  # type: ignore[arg-type]

    if nogo_reasons:
        return "NO-GO", "verdict-nogo", nogo_reasons + caution_reasons
    if caution_reasons:
        return "PRECAUCIÓN", "verdict-caution", caution_reasons

    go_reasons = [
        "Los 5 criterios técnicos eliminatorios (UDO, retiros, servicios, FEMA y servidumbres) están aprobados.",
        (
            f"Net ROI de {net_roi:.1f}% (ROI Anualizado {fin['annualized_roi_pct']:.1f}% en ciclo de "
            f"{fin['capital_cycle_months']:.1f} meses) supera el mínimo de {min_net_roi_pct:.1f}% "
            f"con margen de ${fin['land_spread']:,.0f} frente al Asking Price."
        ),
        (
            f"Liquidez y gobernanza BIM óptimas: DOM {market['avg_dom']:.1f} d (≤ {max_dom} d), "
            f"MSI {market['msi']:.1f}m, S/L {market['sale_to_list_pct']:.1f}% | "
            f"BIM {bim['status']} (SPI {bim['spi']:.2f}, CPI {bim['cpi']:.2f}, Clash {bim['clash_resolved_pct']:.0f}%)."
        ),
    ]
    return "GO", "verdict-go", go_reasons


# ---------------------------------------------------------------------------
# Ingesta directa desde navegador (Modo Nube -> Supabase)
# ---------------------------------------------------------------------------
def _parse_batch_lots_csv(file_path: Path, safe_name: str) -> List[Dict[str, object]]:
    """Si el CSV subido contiene filas de lotes/oportunidades, parsea cada fila para Supabase."""
    try:
        df = pd.read_csv(file_path)
    except Exception:
        return []
    if df.empty:
        return []

    norm_cols = {re.sub(r"[^a-z0-9]", "", str(c).lower()): c for c in df.columns}
    name_col = next(
        (norm_cols[k] for k in ["nombrelote", "lote", "proyecto", "direccion", "oportunidad", "title"] if k in norm_cols),
        None,
    )
    fin_hits = [
        k
        for k in [
            "askingprice",
            "capitalrequerido",
            "rentabilidadprincipal",
            "netroi",
            "roi",
            "valorresidual",
            "preciotecho",
            "veredicto",
            "vertical",
        ]
        if k in norm_cols
    ]
    if not name_col or not fin_hits:
        return []

    def _num(row_obj, keys: List[str], default: float = 0.0) -> float:
        for k in keys:
            col = norm_cols.get(k)
            if col is not None and pd.notna(row_obj.get(col)):
                raw = re.sub(r"[$,%\s€]", "", str(row_obj.get(col)))
                try:
                    return float(raw)
                except ValueError:
                    pass
        return default

    def _txt(row_obj, keys: List[str], default: str = "") -> str:
        for k in keys:
            col = norm_cols.get(k)
            if col is not None and pd.notna(row_obj.get(col)):
                val = str(row_obj.get(col)).strip()
                if val:
                    return val
        return default

    now_stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    records: List[Dict[str, object]] = []
    for idx, row in df.iterrows():
        nombre = clean_display_title(str(row.get(name_col) or ""))
        if not nombre:
            continue
        modelo = _txt(row, ["modelofinanciero", "modelo"], "Preventa / CP Loan (Asset-Light)")
        pais_raw = _txt(row, ["pais", "country"], "")
        pais = normalize_pais(pais_raw) if pais_raw else infer_pais_from_text(f"{nombre} {safe_name}")
        vert_raw = _txt(row, ["vertical"], "")
        vertical = normalize_vertical(vert_raw) if vert_raw else infer_vertical_from_text(f"{nombre} {modelo}", pais)
        if normalize_pais(pais) != "Colombia" and normalize_vertical(vertical) == "Desarrollo POT":
            vertical = "Build-to-Sell" if normalize_pais(pais) == "USA" else "Rehabilitacion / Cambio de Uso EU"
        asking = _num(row, ["askingprice", "preciolote", "precio"])
        site_work = _num(row, ["sitework"], 0.0)
        capital_req = _num(row, ["capitalrequerido", "equity", "inversioninicial"])
        if capital_req <= 0 and asking > 0:
            capital_req = asking + site_work
        rent = _num(row, ["rentabilidadprincipal", "netroi", "roi", "tir", "irr", "caprate"])
        dom = _num(row, ["dom", "daysonmarket"])
        val_res = _num(row, ["valorresidual", "residuallandvalue"], asking)
        techo = _num(row, ["preciotecho", "preciotechoestres", "maxoffer"], val_res)
        verd_raw = _txt(row, ["veredicto", "verdict"], "")
        if verd_raw:
            veredicto = normalize_veredicto(verd_raw)
            notes = [f"Cargado desde navegador (CSV: {safe_name})."]
        else:
            veredicto, notes = _derive_pre_verdict(f"{nombre} {modelo}".lower(), rent, asking, techo, dom)
            notes.insert(0, f"Cargado desde navegador (CSV: {safe_name}).")

        records.append(
            {
                "fecha_ingesta": _txt(row, ["fechaingesta", "fecha"], now_stamp),
                "nombre_lote": nombre,
                "pais": pais,
                "vertical": vertical,
                "modelo_financiero": modelo,
                "asking_price": round(asking, 2),
                "capital_requerido": round(capital_req, 2),
                "rentabilidad_principal": round(rent, 2),
                "dom": round(dom, 1),
                "valor_residual": round(val_res, 2),
                "precio_techo": round(techo, 2),
                "veredicto": veredicto,
                "ruta_expediente": f"cloud_upload::{safe_name}::row_{idx + 1}",
                "notas_agente": _txt(row, ["notasagente", "notas"], " ".join(notes)),
            }
        )
    return records


def ingest_uploaded_expedientes(
    uploaded_files: List[object],
    pais_override: str = "Auto-detectar",
    vertical_override: str = "Auto-detectar",
    nombre_override: str = "",
    asking_override: float = 0.0,
) -> Tuple[int, List[str], List[str]]:
    """Procesa expedientes PDF/CSV/JSON subidos desde el navegador y los guarda directo en Supabase."""
    saved_names: List[str] = []
    warnings: List[str] = []

    for up_file in uploaded_files:
        orig_name = str(getattr(up_file, "name", "expediente.pdf")).strip()
        safe_name = re.sub(r"[^A-Za-z0-9._ \-()]+", "_", Path(orig_name).name).strip() or "expediente.pdf"
        ext = Path(safe_name).suffix.lower()
        raw_bytes = up_file.getvalue()

        tmp_ctx = None
        try:
            CLOUD_UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
            saved_path = CLOUD_UPLOADS_DIR / safe_name
            saved_path.write_bytes(raw_bytes)
        except Exception:
            tmp_ctx = tempfile.TemporaryDirectory()
            saved_path = Path(tmp_ctx.name) / safe_name
            saved_path.write_bytes(raw_bytes)

        try:
            records: List[Dict[str, object]] = []
            if ext == ".pdf":
                rec = _parse_pdf_expediente(saved_path)
                rec["ruta_expediente"] = f"cloud_upload::{safe_name}"
                records = [rec]
            elif ext == ".csv":
                batch = _parse_batch_lots_csv(saved_path, safe_name)
                if batch:
                    records = batch
                else:
                    rec = _parse_csv_expediente(saved_path)
                    if rec is not None:
                        rec["ruta_expediente"] = f"cloud_upload::{safe_name}"
                        records = [rec]
            elif ext == ".json":
                rec = _parse_json_expediente(saved_path)
                if rec is not None:
                    rec["ruta_expediente"] = f"cloud_upload::{safe_name}"
                    records = [rec]
            else:
                warnings.append(f"Formato no soportado: `{orig_name}` (usa PDF, CSV o JSON).")
                continue

            if not records:
                warnings.append(f"No se pudieron extraer datos válidos de `{orig_name}`.")
                continue

            for idx, rec in enumerate(records):
                if nombre_override.strip() and len(records) == 1 and len(uploaded_files) == 1:
                    rec["nombre_lote"] = nombre_override.strip()
                if pais_override != "Auto-detectar":
                    rec["pais"] = normalize_pais(pais_override)
                if vertical_override != "Auto-detectar":
                    rec["vertical"] = normalize_vertical(vertical_override)
                else:
                    rec["vertical"] = normalize_vertical(str(rec.get("vertical") or "Build-to-Sell"))
                    if normalize_pais(str(rec.get("pais") or "")) != "Colombia" and rec["vertical"] == "Desarrollo POT":
                        rec["vertical"] = (
                            "Build-to-Sell"
                            if normalize_pais(str(rec.get("pais") or "")) == "USA"
                            else "Rehabilitacion / Cambio de Uso EU"
                        )
                if asking_override > 0 and len(records) == 1:
                    rec["asking_price"] = round(float(asking_override), 2)
                    if float(rec.get("capital_requerido") or 0.0) <= 0:
                        rec["capital_requerido"] = round(float(asking_override), 2)
                if not str(rec.get("nombre_lote") or "").strip():
                    rec["nombre_lote"] = _clean_lot_name(saved_path)
                rec["nombre_lote"] = clean_display_title(str(rec["nombre_lote"]))
                note = str(rec.get("notas_agente") or "").strip()
                if "navegador" not in note.lower():
                    rec["notas_agente"] = (f"Subido vía Modo Nube ({safe_name}). " + note).strip()
                if len(records) > 1 and not str(rec.get("ruta_expediente", "")).endswith(f"::row_{idx + 1}"):
                    rec["ruta_expediente"] = f"cloud_upload::{safe_name}::row_{idx + 1}"

                upsert_oportunidad(rec)
                saved_names.append(str(rec["nombre_lote"]))
        except Exception as exc:
            warnings.append(f"Error procesando `{orig_name}`: {exc}")
        finally:
            if tmp_ctx is not None:
                tmp_ctx.cleanup()

    return len(saved_names), saved_names, warnings


# ---------------------------------------------------------------------------
# Módulo 🧠 Asesor Financiero (Score CFO: ROE 40%, ROI 30%, Velocidad 30%, GO)
# ---------------------------------------------------------------------------
def _estimate_cfo_roe(row: pd.Series) -> float:
    """Estima ROE (%) priorizando ROE explícito, luego ARV/Capital en notas y finalmente apalancamiento del modelo."""
    roi = float(row.get("rentabilidad_principal") or 0.0)
    cap_req = float(row.get("capital_requerido") or 0.0)
    asking = float(row.get("asking_price") or 0.0)
    modelo = str(row.get("modelo_financiero") or "").lower()
    notas = str(row.get("notas_agente") or "")

    roe_m = re.search(r"\bROE\s*[:=]?\s*([\d]+(?:[.,]\d+)?)\s*%", notas, re.IGNORECASE)
    if roe_m:
        try:
            return float(roe_m.group(1).replace(",", "."))
        except ValueError:
            pass

    arv_m = re.search(r"\bARV\s*\$?\s*([\d,]+(?:\.\d+)?)", notas, re.IGNORECASE)
    if arv_m and cap_req > 0 and roi > -95.0:
        try:
            arv_val = float(arv_m.group(1).replace(",", ""))
            if arv_val > 0:
                total_cost_est = arv_val / (1.0 + roi / 100.0)
                net_profit_est = arv_val - total_cost_est
                return float(np.clip((net_profit_est / cap_req) * 100.0, -100.0, 450.0))
        except (ValueError, ZeroDivisionError):
            pass

    if roi <= 0.0:
        return round(roi, 2)

    if any(k in modelo for k in ["cp loan", "preventa", "asset-light"]):
        base_mult = 4.5
    elif "spec" in modelo or "tradicional" in modelo:
        base_mult = 2.6
    else:
        base_mult = 3.0

    if asking > 0 and cap_req > 0:
        equity_adj = float(np.clip(asking / cap_req, 0.65, 1.35))
    else:
        equity_adj = 1.0

    return round(float(np.clip(roi * base_mult * equity_adj, 0.0, 450.0)), 2)


def compute_cfo_ranking(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula el Score CFO (0-100) con pesos:
    - ROE: 40%
    - ROI: 30%
    - Velocidad / Tiempo: 30%
    Priorizando estrictamente oportunidades con veredicto GO.
    """
    if df.empty:
        return df.copy()

    out = df.copy()
    out["cfo_roi"] = pd.to_numeric(out["rentabilidad_principal"], errors="coerce").fillna(0.0)
    out["cfo_roe"] = out.apply(_estimate_cfo_roe, axis=1)

    dom_vals = pd.to_numeric(out["dom"], errors="coerce").fillna(0.0)
    positive_doms = dom_vals[dom_vals > 0]
    fallback_dom = float(positive_doms.median()) if not positive_doms.empty else 45.0
    out["cfo_dom_eff"] = dom_vals.where(dom_vals > 0, fallback_dom)
    out["cfo_dom_is_est"] = dom_vals <= 0

    def _effective_cycle_base(row_obj: pd.Series) -> float:
        vert_norm = normalize_vertical(str(row_obj.get("vertical") or ""))
        pais_norm = normalize_pais(str(row_obj.get("pais") or ""))
        if vert_norm == "Desarrollo POT" and pais_norm != "Colombia":
            vert_norm = "Build-to-Sell" if pais_norm == "USA" else "Rehabilitacion / Cambio de Uso EU"
        return float(VERTICAL_CYCLE_MONTHS.get(vert_norm, 8.0))

    base_months = out.apply(_effective_cycle_base, axis=1)
    default_cycle = (base_months + (out["cfo_dom_eff"] / 30.0)).round(2)

    def _extract_explicit_months(notas_val: object) -> Optional[float]:
        m = re.search(r"Tiempo estimado\s*:\s*([\d]+(?:[.,]\d+)?)\s*mes", str(notas_val or ""), re.IGNORECASE)
        if m:
            try:
                val = float(m.group(1).replace(",", "."))
                if val > 0:
                    return round(val, 2)
            except ValueError:
                pass
        return None

    explicit_cycle = out["notas_agente"].map(_extract_explicit_months) if "notas_agente" in out.columns else pd.Series([None] * len(out))
    out["cfo_cycle_months"] = explicit_cycle.combine_first(default_cycle).astype(float).round(2)

    roe_cap = max(120.0, float(out["cfo_roe"].max()))
    roi_cap = max(30.0, float(out["cfo_roi"].max()))
    out["cfo_roe_score"] = np.clip((out["cfo_roe"] / roe_cap) * 100.0, 0.0, 100.0)
    out["cfo_roi_score"] = np.clip((out["cfo_roi"] / roi_cap) * 100.0, 0.0, 100.0)
    out["cfo_speed_score"] = np.clip(100.0 * (1.0 - (out["cfo_cycle_months"] - 6.0) / 18.0), 10.0, 100.0)

    raw_score = (
        0.40 * out["cfo_roe_score"]
        + 0.30 * out["cfo_roi_score"]
        + 0.30 * out["cfo_speed_score"]
    )

    verdict_mult_map = {"GO": 1.00, "REVISAR": 0.78, "NO-GO": 0.45}
    verdict_tier_map = {"GO": 0, "REVISAR": 1, "NO-GO": 2}
    out["_verdict_mult"] = out["veredicto"].map(lambda v: verdict_mult_map.get(str(v), 0.78))
    out["_verdict_tier"] = out["veredicto"].map(lambda v: verdict_tier_map.get(str(v), 1))
    out["score_cfo"] = (raw_score * out["_verdict_mult"]).round(1)

    out = out.sort_values(
        by=["_verdict_tier", "score_cfo", "cfo_roe", "cfo_roi", "cfo_cycle_months"],
        ascending=[True, False, False, False, True],
    ).reset_index(drop=True)
    return out


# ---------------------------------------------------------------------------
# Helpers de UI ejecutiva (Badges, Sidebar limpio y 3 Pestañas principales)
# ---------------------------------------------------------------------------
def _verdict_badge_html(veredicto: str) -> str:
    v = str(veredicto).upper().strip()
    if v == "GO":
        return '<span class="tv-badge tv-badge-go">🟢 GO</span>'
    if v in ("REVISAR", "PRECAUCIÓN"):
        return f'<span class="tv-badge tv-badge-rev">🟡 {html.escape(v)}</span>'
    return f'<span class="tv-badge tv-badge-nogo">🔴 {html.escape(v or "NO-GO")}</span>'


def render_clean_sidebar(all_opps_df: pd.DataFrame) -> None:
    """Sidebar minimalista PropTech: marca Terravision, estado nube, resumen breve y botón refrescar."""
    total_count = len(all_opps_df)
    go_count = int((all_opps_df["veredicto"] == "GO").sum()) if total_count else 0
    sb_status = get_backend_status()
    is_cloud_db = sb_status.get("mode") == "Supabase"

    with st.sidebar:
        st.markdown(
            _clean_html(
                """
                <div class="tv-sb-brand">
                    <div class="tv-sb-logo-row">
                        <svg width="34" height="34" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg">
                            <rect x="1.5" y="1.5" width="33" height="33" rx="9" fill="#0B1328" stroke="#00F5FF" stroke-opacity="0.65" stroke-width="1.5"/>
                            <path d="M9 24L18 9L27 24H22.2L18 16.8L13.8 24H9Z" fill="url(#sbLogoGrad)"/>
                            <circle cx="18" cy="24.5" r="2.6" fill="#00FF9D"/>
                            <defs>
                                <linearGradient id="sbLogoGrad" x1="9" y1="9" x2="27" y2="24" gradientUnits="userSpaceOnUse">
                                    <stop stop-color="#00F5FF"/>
                                    <stop offset="1" stop-color="#A855F7"/>
                                </linearGradient>
                            </defs>
                        </svg>
                        <div>
                            <div class="tv-sb-title">TERRAVISION</div>
                            <div class="tv-sb-sub">PropTech Investment Radar</div>
                        </div>
                    </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        status_cls = "tv-status-pill" if is_cloud_db else "tv-status-pill tv-status-pill-local"
        status_txt = "🟢 Conectado a la Nube" if is_cloud_db else "🟡 Respaldo Local (SQLite)"
        st.markdown(
            _clean_html(
                f"""
                <div class="{status_cls}">
                    <span>{status_txt}</span>
                </div>
                <div class="tv-sb-stats">
                    <div class="tv-sb-stat-box">
                        <div class="tv-sb-stat-lbl">Total lotes</div>
                        <div class="tv-sb-stat-val">{total_count}</div>
                    </div>
                    <div class="tv-sb-stat-box tv-sb-stat-box-go">
                        <div class="tv-sb-stat-lbl">Total GO</div>
                        <div class="tv-sb-stat-val tv-sb-stat-val-go">{go_count}</div>
                    </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        if st.button("🤖 Sincronizar Drive", type="primary", width="stretch", key="sidebar_sync_drive_ai_btn"):
            with st.spinner("🤖 Leyendo TERRAVISION-INBOX y analizando con Gemini..."):
                st.session_state["_drive_ai_sync_feedback"] = sync_drive_inbox_with_gemini()
            st.rerun()

        if st.button("🔄 Refrescar datos", width="stretch", key="sidebar_refresh_data_btn"):
            migrate_pipeline_csv_if_needed()
            drive_dir = "" if CLOUD_MODE else str(st.session_state.get("drive_sync_folder_input", DEFAULT_DRIVE_DIR))
            st.session_state["_last_sync_summary"] = sync_expedientes(drive_dir)
            st.rerun()

        drive_fb = st.session_state.get("_drive_ai_sync_feedback")
        if isinstance(drive_fb, dict):
            if drive_fb.get("error"):
                st.error(f"⚠️ {drive_fb['error']}")
            else:
                files_read = int(drive_fb.get("files_read", 0))
                lots_saved = int(drive_fb.get("lots_saved", 0))
                files_skipped = int(drive_fb.get("files_skipped", 0))
                total_in_folder = int(drive_fb.get("total_in_folder", 0))
                backend_used = str(drive_fb.get("backend") or "Supabase")

                if lots_saved > 0:
                    st.success(
                        f"✅ **Drive sincronizado:** leídos **{files_read}** archivo(s) nuevo(s) y guardados "
                        f"**{lots_saved}** lote(s) en **{backend_used}** "
                        f"({files_skipped} omitido(s) por ya existir)."
                    )
                    saved_items = drive_fb.get("saved_lots") or []
                    if saved_items:
                        preview_lines = [
                            f"• **{clean_display_title(str(it['nombre']))}** — {it['veredicto']} (Score {float(it['score_cfo']):.1f})"
                            for it in saved_items[:5]
                        ]
                        if len(saved_items) > 5:
                            preview_lines.append(f"• …y {len(saved_items) - 5} lote(s) más")
                        st.caption("\n".join(preview_lines))
                elif files_read == 0:
                    st.info(
                        f"ℹ️ Sin archivos nuevos en **TERRAVISION-INBOX** "
                        f"({total_in_folder} archivo(s) en carpeta, {files_skipped} ya sincronizado(s))."
                    )
                else:
                    st.warning(
                        f"⚠️ Se leyeron **{files_read}** archivo(s) nuevo(s), pero no se guardaron lotes nuevos."
                    )

                for warn in (drive_fb.get("warnings") or [])[:3]:
                    st.warning(f"⚠️ {warn}")

                visible_files = drive_fb.get("visible_files") or []
                used_fallback = bool(drive_fb.get("used_fallback_query", False))
                folder_err = drive_fb.get("folder_query_error")
                sa_email = str(drive_fb.get("service_account_email") or "")

                if used_fallback or total_in_folder == 0 or visible_files:
                    with st.expander(
                        f"🛠️ Diagnóstico Drive ({len(visible_files)} archivo(s))",
                        expanded=False,
                    ):
                        if used_fallback and folder_err:
                            st.caption("🔎 Consulta por carpeta falló; se usó búsqueda general `trashed = false`.")
                        if not visible_files:
                            st.caption(
                                "La cuenta de servicio no ve archivos en Google Drive. "
                                f"Verifica haber compartido la carpeta con `{sa_email or 'la service account'}`."
                            )
                        else:
                            for vf in visible_files[:20]:
                                in_f = "✅ En carpeta" if vf.get("in_target_folder") else "📁 Otra ubicación"
                                parents_str = ", ".join(vf.get("parents") or []) or "sin parent"
                                st.caption(
                                    f"• **{vf.get('name')}** ({in_f}) — `{vf.get('mimeType')}` | parents: `{parents_str}`"
                                )
                            if len(visible_files) > 20:
                                st.caption(f"…y {len(visible_files) - 20} archivo(s) más.")


# ---------------------------------------------------------------------------
# Pestaña 1: 🏆 Mejor Inversión (Vista Ejecutiva y Humana)
# ---------------------------------------------------------------------------
def render_best_investment_tab(all_opps_df: pd.DataFrame, cfo_df: pd.DataFrame) -> None:
    if cfo_df.empty:
        st.markdown(
            _clean_html(
                """
                <div class="tv-glass" style="text-align:center;padding:2.4rem 1.8rem;">
                    <div style="font-size:2.2rem;margin-bottom:0.5rem;">🚀</div>
                    <div class="tv-winner-name" style="font-size:1.5rem;">Tu radar de inversiones está listo</div>
                    <p class="tv-winner-summary" style="max-width:560px;margin:0.4rem auto 0 auto;">
                        Todavía no tienes proyectos registrados en la nube. Ve a la pestaña
                        <strong>➕ Subir Nuevo Lote</strong> para cargar tu primer archivo PDF, CSV o JSON
                        y ver aquí tu mejor oportunidad al instante.
                    </p>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
        return

    top1 = cfo_df.iloc[0]
    top1_verd = str(top1["veredicto"])
    top1_name = clean_display_title(str(top1["nombre_lote"]))
    top1_pais = PAIS_DISPLAY.get(str(top1["pais"]), str(top1["pais"]))
    top1_vert = format_vertical_for_country(str(top1["vertical"]), str(top1["pais"]))
    top1_maps_url = build_maps_url(top1_name)
    top1_score = float(top1["score_cfo"])
    top1_cap = float(top1["capital_requerido"])
    top1_asking = float(top1["asking_price"])
    top1_roi = float(top1["cfo_roi"])
    top1_roe = float(top1["cfo_roe"])
    top1_cycle = float(top1["cfo_cycle_months"])
    top1_dom = float(top1["cfo_dom_eff"])
    top1_dom_est = bool(top1["cfo_dom_is_est"])

    avg_roe = float(cfo_df["cfo_roe"].mean())
    avg_roi = float(cfo_df["cfo_roi"].mean())
    avg_cycle = float(cfo_df["cfo_cycle_months"].mean())

    d_roe = top1_roe - avg_roe
    d_roi = top1_roi - avg_roi
    d_cycle = avg_cycle - top1_cycle

    winner_cls = {
        "GO": "tv-glass-winner-go",
        "REVISAR": "tv-glass-winner-rev",
        "NO-GO": "tv-glass-winner-nogo",
    }.get(top1_verd, "tv-glass-winner-rev")

    if top1_verd == "GO":
        human_takeaway = (
            f"Es la oportunidad #1 de tu portafolio ({top1_score:.1f}/100): cuenta con luz verde operativa (GO), "
            f"combina una rentabilidad proyectada de {top1_roi:.1f}% (con {top1_roe:.1f}% sobre tu capital propio) "
            f"y recupera tu inversión en aproximadamente {top1_cycle:.1f} meses."
        )
    else:
        human_takeaway = (
            f"Encabeza actualmente tu portafolio ({top1_score:.1f}/100), aunque figura en estado {top1_verd}. "
            f"Conviene validar los detalles pendientes antes de cerrar la compra para pasarla a luz verde (GO)."
        )

    st.markdown(
        _clean_html(
            f"""
            <div class="tv-glass {winner_cls}">
                <div class="tv-pill-row">
                    <span class="tv-badge tv-badge-score">🏆 Oportunidad #1 • Score CFO {top1_score:.1f} / 100</span>
                    {_verdict_badge_html(top1_verd)}
                    <span class="tv-badge tv-badge-meta">🌍 {html.escape(top1_pais)}</span>
                    <span class="tv-badge tv-badge-meta">🏗️ {html.escape(top1_vert)}</span>
                    <a class="tv-map-link" href="{html.escape(top1_maps_url)}" target="_blank" rel="noopener">📍 Street View / Mapa</a>
                </div>
                <div class="tv-winner-name">{html.escape(top1_name)}</div>
                <p class="tv-winner-summary">{html.escape(human_takeaway)}</p>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    dom_note = f"~{top1_dom:.0f} días estimados de venta" if top1_dom_est else f"{top1_dom:.0f} días promedio de venta"
    cap_sub = (
        f"Precio del terreno: ${top1_asking:,.0f} USD • Modelo: {html.escape(str(top1.get('modelo_financiero') or 'Estándar'))}"
        if top1_asking > 0
        else f"Modelo financiero: {html.escape(str(top1.get('modelo_financiero') or 'Estándar'))}"
    )
    ret_delta_txt = (
        f"Retorno sobre tu capital (ROE): <strong>{top1_roe:.1f}%</strong> ({d_roe:+.1f} pp vs promedio)"
        if len(cfo_df) > 1
        else f"Retorno sobre tu capital propio (ROE): <strong>{top1_roe:.1f}%</strong>"
    )
    time_delta_txt = (
        f"Incluye obra + {dom_note} • {abs(d_cycle):.1f} meses más rápido que el promedio"
        if len(cfo_df) > 1 and d_cycle >= 0.1
        else f"Incluye obra + {dom_note}"
    )

    mc1, mc2, mc3 = st.columns(3, gap="medium")
    with mc1:
        st.markdown(
            _clean_html(
                f"""
                <div class="tv-big-metric tv-big-metric-cyan">
                    <div class="tv-big-lbl">💵 Capital Necesario</div>
                    <div class="tv-big-val tv-big-val-cyan">${top1_cap:,.0f}</div>
                    <div class="tv-big-sub">{cap_sub}</div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
    with mc2:
        st.markdown(
            _clean_html(
                f"""
                <div class="tv-big-metric tv-big-metric-green">
                    <div class="tv-big-lbl">📈 Rentabilidad Estimada (ROI / ROE)</div>
                    <div class="tv-big-val tv-big-val-green">{top1_roi:.1f}% ROI</div>
                    <div class="tv-big-sub">{ret_delta_txt}</div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
    with mc3:
        st.markdown(
            _clean_html(
                f"""
                <div class="tv-big-metric tv-big-metric-violet">
                    <div class="tv-big-lbl">⏱️ Tiempo Estimado</div>
                    <div class="tv-big-val tv-big-val-violet">{top1_cycle:.1f} meses</div>
                    <div class="tv-big-sub">{html.escape(time_delta_txt)}</div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    advisor_points: List[str] = []
    if top1_verd == "GO":
        advisor_points.append(
            "<strong>Seguridad operativa (Luz verde GO):</strong> Este proyecto aprueba los controles clave de viabilidad, por eso tiene prioridad sobre opciones que aún requieren revisión."
        )
    else:
        advisor_points.append(
            f"<strong>Estado actual ({html.escape(top1_verd)}):</strong> Hoy no hay lotes con luz verde GO en el portafolio; este lidera el puntaje y es el mejor candidato para revisar primero."
        )

    if len(cfo_df) > 1:
        advisor_points.append(
            f"<strong>Tu dinero rinde más (ROE {top1_roe:.1f}%):</strong> Supera en <strong>{d_roe:+.1f} puntos</strong> el promedio del portafolio ({avg_roe:.1f}%), maximizando la ganancia por cada dólar propio invertido."
        )
        advisor_points.append(
            f"<strong>Margen sólido del proyecto (ROI {top1_roi:.1f}%):</strong> Frente a un promedio general de {avg_roi:.1f}% ({d_roi:+.1f} puntos), deja un colchón saludable ante imprevistos."
        )
        if d_cycle >= 0.1:
            speed_phrase = f"recuperas tu capital <strong>{abs(d_cycle):.1f} meses antes</strong> que el promedio ({avg_cycle:.1f} meses)"
        elif d_cycle <= -0.1:
            speed_phrase = f"toma <strong>{abs(d_cycle):.1f} meses más</strong> que el promedio ({avg_cycle:.1f} meses), pero su mayor rentabilidad compensa la espera"
        else:
            speed_phrase = f"se mantiene en línea con el tiempo promedio del portafolio ({avg_cycle:.1f} meses)"
        advisor_points.append(
            f"<strong>Velocidad de retorno ({top1_cycle:.1f} meses):</strong> Con un ciclo completo de construcción y venta, {speed_phrase}."
        )
    else:
        advisor_points.append(
            f"<strong>Balance financiero completo:</strong> El Score CFO ({top1_score:.1f}/100) pondera 40% retorno sobre tu capital propio (ROE {top1_roe:.1f}%), 30% rentabilidad neta (ROI {top1_roi:.1f}%) y 30% velocidad de retorno ({top1_cycle:.1f} meses)."
        )

    advisor_li = "".join(f"<li>{pt}</li>" for pt in advisor_points)

    col_adv, col_cmp = st.columns([1.05, 1.15], gap="large")
    with col_adv:
        st.markdown(
            _clean_html(
                f"""
                <div class="tv-glass">
                    <div class="tv-section-heading">🧠 Explicación del Asesor Financiero</div>
                    <p style="font-size:0.88rem;color:#94A3B8;margin:0 0 0.75rem 0;">
                        Cómo decide el Score CFO: 40% Retorno sobre Capital (ROE) · 30% Rentabilidad (ROI) · 30% Velocidad · Prioridad absoluta a proyectos GO.
                    </p>
                    <ul class="tv-advisor-list">{advisor_li}</ul>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

    with col_cmp:
        if len(cfo_df) >= 2:
            top2 = cfo_df.iloc[1]
            top2_name = clean_display_title(str(top2["nombre_lote"]))
            top2_verd = str(top2["veredicto"])
            top2_pais = PAIS_DISPLAY.get(str(top2["pais"]), str(top2["pais"]))
            top2_vert = format_vertical_for_country(str(top2["vertical"]), str(top2["pais"]))
            top2_score = float(top2["score_cfo"])
            top2_cap = float(top2["capital_requerido"])
            top2_roi = float(top2["cfo_roi"])
            top2_roe = float(top2["cfo_roe"])
            top2_cycle = float(top2["cfo_cycle_months"])

            gap_roe = top1_roe - top2_roe
            gap_roi = top1_roi - top2_roi
            gap_cycle = top2_cycle - top1_cycle
            gap_cap = top1_cap - top2_cap

            gains: List[str] = []
            consider: List[str] = []
            if top1_verd == "GO" and top2_verd != "GO":
                gains.append(f"luz verde operativa <strong>GO</strong> (frente a {html.escape(top2_verd)} en #2)")
            if gap_roe >= 0.5:
                gains.append(f"<strong>+{gap_roe:.1f} pp</strong> más de retorno sobre tu capital (ROE)")
            elif gap_roe <= -0.5:
                consider.append(f"#2 ofrece <strong>+{abs(gap_roe):.1f} pp</strong> más de ROE")
            if gap_roi >= 0.3:
                gains.append(f"<strong>+{gap_roi:.1f} pp</strong> más de rentabilidad (ROI)")
            elif gap_roi <= -0.3:
                consider.append(f"#2 proyecta <strong>+{abs(gap_roi):.1f} pp</strong> más de ROI")
            if gap_cycle >= 0.2:
                gains.append(f"recuperas tu dinero <strong>{gap_cycle:.1f} meses antes</strong>")
            elif gap_cycle <= -0.2:
                consider.append(f"#2 termina <strong>{abs(gap_cycle):.1f} meses más rápido</strong>")
            if gap_cap < -1000:
                gains.append(f"necesitas <strong>${abs(gap_cap):,.0f} menos</strong> de capital inicial")
            elif gap_cap > 1000:
                consider.append(f"#2 requiere <strong>${gap_cap:,.0f} menos</strong> de capital inicial")

            gains_sentence = (
                "Con <strong>#1 ganas</strong> " + ", ".join(gains) + "."
                if gains
                else "<strong>#1</strong> mantiene la mejor combinación global de seguridad, retorno y velocidad."
            )
            consider_sentence = (
                "<strong>A considerar de #2:</strong> " + "; ".join(consider) + "."
                if consider
                else "<strong>Ventaja clara:</strong> #1 supera o iguala a #2 en todos los frentes clave sin concesiones importantes."
            )

            cls_score_1 = "num win" if top1_score >= top2_score else "num"
            cls_score_2 = "num win" if top2_score > top1_score else "num"
            cls_cap_1 = "num win" if top1_cap <= top2_cap else "num"
            cls_cap_2 = "num win" if top2_cap < top1_cap else "num"
            cls_roi_1 = "num win" if top1_roi >= top2_roi else "num"
            cls_roi_2 = "num win" if top2_roi > top1_roi else "num"
            cls_roe_1 = "num win" if top1_roe >= top2_roe else "num"
            cls_roe_2 = "num win" if top2_roe > top1_roe else "num"
            cls_cyc_1 = "num win" if top1_cycle <= top2_cycle else "num"
            cls_cyc_2 = "num win" if top2_cycle < top1_cycle else "num"

            st.markdown(
                _clean_html(
                    f"""
                    <div class="tv-glass tv-glass-violet">
                        <div class="tv-section-heading">⚖️ Comparación Directa: #1 vs #2</div>
                        <table class="tv-vs-table">
                            <thead>
                                <tr>
                                    <th>Criterio</th>
                                    <th class="num">#1 {html.escape(top1_name)}</th>
                                    <th class="num">#2 {html.escape(top2_name)}</th>
                                </tr>
                            </thead>
                            <tbody>
                                <tr>
                                    <td>Veredicto</td>
                                    <td class="num">{_verdict_badge_html(top1_verd)}</td>
                                    <td class="num">{_verdict_badge_html(top2_verd)}</td>
                                </tr>
                                <tr>
                                    <td>Score CFO</td>
                                    <td class="{cls_score_1}">{top1_score:.1f} / 100</td>
                                    <td class="{cls_score_2}">{top2_score:.1f} / 100</td>
                                </tr>
                                <tr>
                                    <td>País y Tipo</td>
                                    <td class="num">{html.escape(top1_pais)} · {html.escape(top1_vert)}</td>
                                    <td class="num">{html.escape(top2_pais)} · {html.escape(top2_vert)}</td>
                                </tr>
                                <tr>
                                    <td>💵 Capital Necesario</td>
                                    <td class="{cls_cap_1}">${top1_cap:,.0f}</td>
                                    <td class="{cls_cap_2}">${top2_cap:,.0f}</td>
                                </tr>
                                <tr>
                                    <td>📈 Rentabilidad (ROI)</td>
                                    <td class="{cls_roi_1}">{top1_roi:.1f}%</td>
                                    <td class="{cls_roi_2}">{top2_roi:.1f}%</td>
                                </tr>
                                <tr>
                                    <td>🚀 Retorno Capital (ROE)</td>
                                    <td class="{cls_roe_1}">{top1_roe:.1f}%</td>
                                    <td class="{cls_roe_2}">{top2_roe:.1f}%</td>
                                </tr>
                                <tr>
                                    <td>⏱️ Tiempo Estimado</td>
                                    <td class="{cls_cyc_1}">{top1_cycle:.1f} meses</td>
                                    <td class="{cls_cyc_2}">{top2_cycle:.1f} meses</td>
                                </tr>
                            </tbody>
                        </table>
                        <div class="tv-tradeoff-note">
                            <div>✅ {gains_sentence}</div>
                            <div style="margin-top:0.35rem;">🔀 {consider_sentence}</div>
                        </div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                _clean_html(
                    """
                    <div class="tv-glass tv-glass-violet">
                        <div class="tv-section-heading">⚖️ Comparación Directa: #1 vs #2</div>
                        <p style="font-size:0.95rem;color:#CBD5E1;line-height:1.55;margin:0.4rem 0 0 0;">
                            Actualmente tienes <strong>1 proyecto</strong> registrado en tu portafolio.
                            Sube una segunda oportunidad en la pestaña <strong>➕ Subir Nuevo Lote</strong>
                            para ver aquí la tabla comparativa directa #1 vs #2.
                        </p>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Pestaña 2: ➕ Subir Nuevo Lote (Pantalla Dedicada, Centrada y Sin Ruido)
# ---------------------------------------------------------------------------
def render_upload_tab() -> None:
    _, col_center, _ = st.columns([0.85, 2.3, 0.85])
    with col_center:
        if "_cloud_upload_feedback" in st.session_state:
            fb = st.session_state.pop("_cloud_upload_feedback")
            if int(fb.get("count", 0)) > 0:
                saved_list = fb.get("names", [])
                preview = ", ".join(saved_list[:5])
                extra = f" (+{len(saved_list) - 5} más)" if len(saved_list) > 5 else ""
                st.success(
                    f"✅ ¡Listo! Se analizaron y guardaron **{fb['count']}** lote(s) en la nube: **{preview}{extra}**. "
                    "El Score CFO y el ranking ya se actualizaron al instante."
                )
            for w in fb.get("warnings", []):
                st.warning(f"⚠️ {w}")

        st.markdown(
            _clean_html(
                """
                <div class="tv-upload-header">
                    <div class="tv-upload-title">➕ Subir Nuevo Lote</div>
                    <p class="tv-upload-sub">
                        Sube la ficha del proyecto en <strong>PDF</strong>, comparables o listado en <strong>CSV</strong>,
                        o un expediente <strong>JSON</strong>. Terravision extrae los números y actualiza tu ranking automáticamente.
                    </p>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        with st.form("upload_new_lot_form", clear_on_submit=True):
            up_files = st.file_uploader(
                "Arrastra o selecciona tus archivos (PDF, CSV o JSON)",
                type=["pdf", "csv", "json"],
                accept_multiple_files=True,
                key="tab2_cloud_uploader",
            )

            st.markdown("<div style='height: 0.45rem;'></div>", unsafe_allow_html=True)
            c_pais, c_tipo = st.columns(2, gap="medium")
            with c_pais:
                up_pais = st.selectbox(
                    "País",
                    options=["Auto-detectar"] + PAISES_VALIDOS,
                    index=0,
                    format_func=lambda p: "Auto-detectar país" if p == "Auto-detectar" else PAIS_DISPLAY.get(p, p),
                    key="tab2_pais_select",
                )
            with c_tipo:
                up_tipo = st.selectbox(
                    "Tipo de Proyecto",
                    options=["Auto-detectar"] + VERTICALES_REQUERIDAS,
                    index=0,
                    format_func=lambda v: "Auto-detectar tipo" if v == "Auto-detectar" else VERTICAL_DISPLAY.get(v, v),
                    key="tab2_tipo_select",
                )

            st.markdown("<div style='height: 0.55rem;'></div>", unsafe_allow_html=True)
            submitted = st.form_submit_button(
                "Analizar y Guardar en la Nube",
                type="primary",
                width="stretch",
            )

            if submitted:
                if not up_files:
                    st.warning("Selecciona al menos un archivo PDF, CSV o JSON antes de analizar.")
                else:
                    n_saved, names, warns = ingest_uploaded_expedientes(
                        uploaded_files=list(up_files),
                        pais_override=str(up_pais),
                        vertical_override=str(up_tipo),
                    )
                    st.session_state["_cloud_upload_feedback"] = {
                        "count": n_saved,
                        "names": names,
                        "warnings": warns,
                    }
                    st.rerun()

        st.markdown(
            _clean_html(
                """
                <div class="tv-glass" style="margin-top:1.15rem;padding:1rem 1.25rem;">
                    <div style="font-size:0.86rem;font-weight:700;color:#00F5FF;margin-bottom:0.35rem;">
                        ✨ Verticales estratégicas soportadas
                    </div>
                    <div style="font-size:0.88rem;color:#CBD5E1;line-height:1.55;">
                        <strong>Build-to-Sell</strong> · <strong>Section 8 / Fourplex</strong> ·
                        <strong>Industrial / Logística</strong> · <strong>Centros de Datos (Data Centers)</strong>
                    </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Modo Experto y Auditoría Profunda (Encapsulado dentro de Expander en Pestaña 3)
# ---------------------------------------------------------------------------
def render_expert_audit_section() -> None:
    active_audit_opp = st.session_state.get("_active_audit_opp")
    override_exp_path = (
        str(active_audit_opp.get("ruta_expediente"))
        if isinstance(active_audit_opp, dict) and active_audit_opp.get("ruta_expediente")
        else None
    )

    if isinstance(active_audit_opp, dict):
        b_col1, b_col2 = st.columns([3.4, 1.1])
        with b_col1:
            st.info(
                f"🔬 **Auditando proyecto seleccionado:** `{clean_display_title(str(active_audit_opp.get('nombre_lote')))}` "
                f"({PAIS_DISPLAY.get(str(active_audit_opp.get('pais')), active_audit_opp.get('pais'))} • "
                f"{format_vertical_for_country(str(active_audit_opp.get('vertical')), str(active_audit_opp.get('pais')))})"
            )
        with b_col2:
            if st.button("↩️ Usar archivo /data", width="stretch", key="reset_active_audit_btn"):
                st.session_state.pop("_active_audit_opp", None)
                st.rerun()

    st.markdown("#### 1. Archivos de Auditoría, Higiene de Comparables y Parámetros Manuales")

    cfg_col1, cfg_col2, cfg_col3 = st.columns(3, gap="medium")
    with cfg_col1:
        st.markdown("**📂 Fuentes y Filtros de Comparables**")
        uploaded_udo = st.file_uploader(
            "PDF / Texto UDO o Ficha del Predio",
            type=["pdf", "txt", "md"],
            key="expert_udo_uploader",
            help="Si no subes un archivo, se usa automáticamente el expediente seleccionado o `/data`.",
        )
        uploaded_csv = st.file_uploader(
            "CSV de Comparables Vendidos (90 días)",
            type=["csv"],
            key="expert_csv_uploader",
            help="Acepta formato estándar o exportación cruda de Redfin.",
        )
        udo_source_name, udo_text = load_udo_document(uploaded_udo, override_path=override_exp_path)
        csv_source_name, comps_raw_df = load_comparables_csv(uploaded_csv, override_path=override_exp_path)
        st.caption(f"📄 UDO activo: `{udo_source_name}`")
        st.caption(f"📊 CSV activo: `{csv_source_name}`")

        only_new_build = st.checkbox(
            "🏗️ Solo Obra Nueva / Reciente",
            value=False,
            key="filter_only_new_build",
            help="Filtra comparables por año de construcción (`year_built`).",
        )
        min_year_built = st.number_input(
            "Año mínimo de construcción (`year_built`)",
            min_value=1950,
            max_value=2030,
            value=2022,
            step=1,
            disabled=not only_new_build,
            key="filter_min_year_built",
        )
        exclude_units = st.checkbox(
            "🧹 Excluir Townhomes / Unidades (#, Unit, Apt)",
            value=True,
            key="filter_exclude_units",
            help="Filtra direcciones con #, Unit, Apt o Suite antes de calcular ARV y $/sqft.",
        )
        if not CLOUD_MODE:
            drive_folder_path = st.text_input(
                "📁 Carpeta sincronizada Google Drive",
                value=DEFAULT_DRIVE_DIR,
                key="drive_sync_folder_input",
            )
            if st.button("🔄 Sincronizar carpeta Drive", width="stretch", key="expert_drive_sync_btn"):
                migrate_pipeline_csv_if_needed()
                st.session_state["_last_sync_summary"] = sync_expedientes(drive_folder_path)
                st.rerun()

    with cfg_col2:
        st.markdown("**🧮 Calculadora Manual del Proyecto (USD)**")
        geo_c1, geo_c2 = st.columns(2)
        with geo_c1:
            audit_pais = st.selectbox(
                "País",
                options=PAISES_VALIDOS,
                index=0,
                format_func=lambda p: PAIS_DISPLAY.get(p, p),
                key="audit_pais_select",
            )
        with geo_c2:
            audit_vertical = st.selectbox(
                "Tipo de Proyecto",
                options=VERTICALES_OPCIONES,
                index=0,
                format_func=lambda v: format_vertical_for_country(v, audit_pais),
                key="audit_vertical_select",
            )
        asking_price = st.number_input(
            "Asking Price del lote ($)",
            min_value=0.0,
            max_value=5_000_000.0,
            value=60_000.0,
            step=2_500.0,
            format="%.0f",
            key="asking_price_input",
        )
        sqft_buildable = st.number_input(
            "Área construible (sqft)",
            min_value=500.0,
            max_value=15_000.0,
            value=3_000.0,
            step=50.0,
            format="%.0f",
            key="expert_sqft_input",
        )
        hard_cost_per_sqft = st.number_input(
            "Hard Cost por sqft ($/sqft)",
            min_value=50.0,
            max_value=500.0,
            value=132.0,
            step=5.0,
            format="%.2f",
            key="expert_hard_cost_input",
        )
        site_work_costs = st.number_input(
            "Site Work / Impact Fees / Séptico (USD)",
            min_value=0.0,
            max_value=500_000.0,
            value=15_000.0,
            step=1_000.0,
            format="%.0f",
            key="site_work_costs_input",
        )
        financing_model = st.radio(
            "Esquema financiero",
            options=["Preventa / CP Loan (Asset-Light)", "Spec Build Tradicional"],
            index=0,
            key="financing_model_mode",
        )
        is_cp_loan = financing_model == "Preventa / CP Loan (Asset-Light)"
        if is_cp_loan:
            financing_pct = 0.0
            soft_costs_pct = 0.0
            st.caption("Financing Costs: **0.0%** (CP Loan a cargo del comprador final).")
            closing_sales_pct = st.number_input(
                "Soft Costs / Cierre desarrollador (% ARV)",
                min_value=0.0,
                max_value=30.0,
                value=8.0,
                step=0.5,
                format="%.1f",
                key="cp_dev_soft_closing_pct",
            )
        else:
            soft_costs_pct = st.number_input(
                "Soft Costs (% de Hard Costs)",
                min_value=0.0,
                max_value=40.0,
                value=10.0,
                step=0.5,
                format="%.1f",
                key="spec_soft_costs_pct",
            )
            financing_pct = st.number_input(
                "Financing Costs base (% para 7 meses)",
                min_value=0.0,
                max_value=30.0,
                value=6.0,
                step=0.5,
                format="%.1f",
                key="spec_financing_pct",
            )
            closing_sales_pct = st.number_input(
                "Closing & Sales Costs (% del ARV)",
                min_value=0.0,
                max_value=20.0,
                value=7.0,
                step=0.5,
                format="%.1f",
                key="spec_closing_sales_pct",
            )

    with cfg_col3:
        st.markdown("**⏱️ Plazos, Umbrales, RentCast & BIM**")
        use_phase_breakdown = st.checkbox(
            "Calcular desde desglose de fases",
            value=False,
            key="expert_use_phases_chk",
        )
        if use_phase_breakdown:
            ph1, ph2, ph3 = st.columns(3)
            with ph1:
                phase_permits_design = st.number_input(
                    "Permisos (m)", min_value=0.0, max_value=18.0, value=1.5, step=0.5, format="%.1f", key="expert_ph_permits"
                )
            with ph2:
                phase_shell = st.number_input(
                    "Obra Gris (m)", min_value=0.5, max_value=24.0, value=3.0, step=0.5, format="%.1f", key="expert_ph_shell"
                )
            with ph3:
                phase_finishes = st.number_input(
                    "Acabados (m)", min_value=0.5, max_value=18.0, value=2.5, step=0.5, format="%.1f", key="expert_ph_finishes"
                )
            construction_months = phase_permits_design + phase_shell + phase_finishes
            st.caption(f"Tiempo total de construcción: **{construction_months:.1f} meses**")
        else:
            construction_months = st.number_input(
                "Tiempo de construcción (meses)",
                min_value=1.0,
                max_value=36.0,
                value=7.0,
                step=0.5,
                format="%.1f",
                key="construction_months_input",
            )
            phase_permits_design = round(construction_months * (1.5 / 7.0), 1)
            phase_shell = round(construction_months * (3.0 / 7.0), 1)
            phase_finishes = round(max(construction_months - phase_permits_design - phase_shell, 0.0), 1)

        um1, um2 = st.columns(2)
        with um1:
            min_net_roi_pct = st.number_input(
                "Net ROI mínimo (%)",
                min_value=0.0,
                max_value=60.0,
                value=18.0,
                step=1.0,
                format="%.1f",
                key="expert_min_roi_input",
            )
        with um2:
            max_dom = st.number_input(
                "DOM máximo (días)",
                min_value=5,
                max_value=365,
                value=60,
                step=5,
                key="expert_max_dom_input",
            )
        fallback_active_listings = st.number_input(
            "Inventario activo de respaldo",
            min_value=0,
            max_value=500,
            value=6,
            step=1,
            key="expert_fallback_active_input",
        )

        bim_c1, bim_c2 = st.columns(2)
        with bim_c1:
            lod_target = st.selectbox(
                "LOD objetivo BIM",
                options=["LOD 200", "LOD 300", "LOD 350", "LOD 350/400", "LOD 400", "LOD 500"],
                index=3,
                key="bim_lod_target",
            )
            spi = st.number_input(
                "SPI (4D)", min_value=0.50, max_value=1.50, value=1.00, step=0.01, format="%.2f", key="bim_spi"
            )
        with bim_c2:
            visual_360_weekly = st.radio(
                "Seguimiento 360°", options=["Sí", "No"], index=0, horizontal=True, key="bim_visual_360"
            )
            cpi = st.number_input(
                "CPI (5D)", min_value=0.50, max_value=1.50, value=1.00, step=0.01, format="%.2f", key="bim_cpi"
            )
        clash_resolved_pct = st.slider(
            "Clash Detection resuelto (%)", min_value=0, max_value=100, value=100, step=1, key="bim_clash_pct"
        )

    st.markdown("---")
    st.markdown("#### 🌐 Actualizar Comparables en Vivo (RentCast API)")
    rc_usage = load_rentcast_usage()
    rc_used = int(rc_usage["count"])
    rc_limit = int(rc_usage["limit"])
    rc_blocked = rc_used >= rc_limit
    st.caption(f"🛡️ **Cuota RentCast usada este mes: {rc_used} / {rc_limit}**")
    if rc_blocked:
        st.error(f"Límite mensual alcanzado ({rc_used}/{rc_limit}). Botón bloqueado para evitar cobros.")

    rc_r1, rc_r2, rc_r3, rc_r4, rc_r5 = st.columns([1.4, 1.8, 0.7, 0.7, 1.2])
    with rc_r1:
        default_rc_key = _load_env_secret("RENTCAST_API_KEY")
        rc_api_key = st.text_input(
            "RentCast API Key",
            value=default_rc_key,
            type="password",
            key="rentcast_api_key_input",
        )
    with rc_r2:
        rc_address = st.text_input(
            "Dirección del lote",
            value="10336 Lakeshore Dr, Lancaster, SC 29720",
            key="rentcast_address_input",
        )
    with rc_r3:
        rc_beds = st.number_input("Hab.", min_value=1, max_value=12, value=4, step=1, key="rentcast_beds_input")
    with rc_r4:
        rc_baths = st.number_input(
            "Baños", min_value=1.0, max_value=10.0, value=3.5, step=0.5, format="%.1f", key="rentcast_baths_input"
        )
    with rc_r5:
        st.markdown("<div style='height: 1.65rem;'></div>", unsafe_allow_html=True)
        if st.button(
            "🔄 Consultar RentCast",
            disabled=rc_blocked,
            width="stretch",
            key="rentcast_fetch_btn",
        ):
            with st.spinner("Consultando RentCast AVM (últimos 90 días)..."):
                ok, msg, _ = fetch_rentcast_comparables(
                    api_key=rc_api_key,
                    address=rc_address,
                    bedrooms=int(rc_beds),
                    bathrooms=float(rc_baths),
                    square_footage=float(sqft_buildable),
                )
            st.session_state["_rentcast_feedback"] = (ok, msg)
            st.rerun()

    if "_rentcast_feedback" in st.session_state:
        fb_ok, fb_msg = st.session_state["_rentcast_feedback"]
        if fb_ok:
            st.success(fb_msg)
        else:
            st.error(fb_msg)

    udo_analysis = analyze_udo_for_checklist(udo_text)
    _editor_sig = re.sub(
        r"[^A-Za-z0-9_]",
        "_",
        f"{csv_source_name}_{len(comps_raw_df)}_{int(only_new_build)}_{int(min_year_built)}_{int(exclude_units)}",
    )
    comps_editor_key = f"comps_editor_{_editor_sig}"
    _edited_rows = st.session_state.get(comps_editor_key, {}).get("edited_rows", {})
    excluded_comp_indices = {
        int(row_idx)
        for row_idx, changes in _edited_rows.items()
        if isinstance(changes, dict) and changes.get("Incluir") is False
    }

    market = compute_market_metrics(
        comps_raw_df,
        float(sqft_buildable),
        int(fallback_active_listings),
        only_new_build=bool(only_new_build),
        min_year_built=int(min_year_built),
        exclude_units=bool(exclude_units),
        excluded_indices=excluded_comp_indices,
    )
    fin = compute_financials(
        arv=float(market["arv"]),
        asking_price=float(asking_price),
        sqft_buildable=float(sqft_buildable),
        hard_cost_per_sqft=float(hard_cost_per_sqft),
        soft_costs_pct=float(soft_costs_pct),
        financing_pct=float(financing_pct),
        closing_sales_pct=float(closing_sales_pct),
        min_net_roi_pct=float(min_net_roi_pct),
        construction_months=float(construction_months),
        avg_dom=float(market["avg_dom"]),
        site_work_costs=float(site_work_costs),
    )
    bim = evaluate_bim_health(
        lod_target=str(lod_target),
        spi=float(spi),
        cpi=float(cpi),
        clash_resolved_pct=float(clash_resolved_pct),
        visual_360_weekly=str(visual_360_weekly),
    )

    if st.session_state.get("_last_udo_source") != udo_source_name:
        st.session_state["_last_udo_source"] = udo_source_name
        for item in CHECKLIST_ITEMS:
            st.session_state[f"chk_{item['key']}"] = udo_analysis[item["key"]]["suggested"]

    checklist_states = {
        item["key"]: st.session_state.get(f"chk_{item['key']}", udo_analysis[item["key"]]["suggested"])
        for item in CHECKLIST_ITEMS
    }

    st.markdown("---")
    latest_comp_date = market.get("latest_comp_date")
    latest_comp_age = market.get("latest_comp_age_days")
    redfin_tag = " • Mapeo automático **Redfin CSV** activo" if market.get("is_redfin") else ""
    if isinstance(latest_comp_date, dt.date) and isinstance(latest_comp_age, int):
        age_txt = (
            "hoy"
            if latest_comp_age == 0
            else (f"hace {latest_comp_age} días" if latest_comp_age > 0 else f"en {abs(latest_comp_age)} días")
        )
        st.caption(
            f"📅 **Fecha del comparable más reciente:** `{latest_comp_date.isoformat()}` ({age_txt}){redfin_tag}"
        )
        if latest_comp_age > 30:
            st.warning(
                f"⚠️ **Alerta de frescura de comparables:** El comparable más reciente (`{latest_comp_date.isoformat()}`) "
                f"tiene **{latest_comp_age} días** de antigüedad (> 30 días respecto a hoy `{dt.date.today().isoformat()}`)."
            )
    else:
        st.caption(f"📅 **Fecha del comparable más reciente:** No disponible en el CSV cargado{redfin_tag}")

    verdict_container = st.container()
    kpi_container = st.container()
    actions_container = st.container()

    st.markdown("---")
    col_left, col_right = st.columns([1.0, 1.35], gap="large")

    with col_left:
        st.subheader("🛡️ Checklist Técnico Eliminatorio")
        st.caption(
            "Cualquier criterio en **Falla** dispara un veredicto **NO-GO automático**. "
            "Evidencias extraídas del documento UDO cargado."
        )

        status_options = ["Cumple", "Por verificar", "Falla"]
        for item in CHECKLIST_ITEMS:
            key = item["key"]
            widget_key = f"chk_{key}"
            analysis = udo_analysis[key]

            c_label, c_sel = st.columns([1.6, 1.0])
            with c_label:
                st.markdown(f"**{item['label']}**")
                st.caption(item["desc"])
            with c_sel:
                selected = st.selectbox(
                    label=item["label"],
                    options=status_options,
                    key=widget_key,
                    label_visibility="collapsed",
                )
                checklist_states[key] = selected

            st.markdown(
                f"<div class='evidence-box'><strong>Evidencia UDO ({html.escape(udo_source_name)}):</strong> {html.escape(analysis['evidence'])}</div>",
                unsafe_allow_html=True,
            )

        with st.expander(f"📄 Ver texto extraído del documento UDO ({udo_source_name})", expanded=False):
            if udo_text.strip():
                st.text_area(
                    "Contenido UDO",
                    value=udo_text,
                    height=220,
                    disabled=True,
                    label_visibility="collapsed",
                )
            else:
                st.warning("No se encontró texto legible en el documento UDO cargado.")

        st.markdown("---")
        st.subheader("📐 Gobernanza y Seguimiento BIM (ISO 19650)")
        st.markdown(
            f"Estado integral: <span class='{bim['badge_class']}'>{bim['status']} ({bim['score']:.0f}/100)</span> "
            f"&nbsp;•&nbsp; Contractual: **{bim['lod_target']}**",
            unsafe_allow_html=True,
        )

        b1, b2, b3 = st.columns(3)
        b1.metric(
            "SPI (4D)",
            f"{bim['spi']:.2f}",
            delta="OK" if bim["spi"] >= 0.95 else ("Alerta" if bim["spi"] >= 0.90 else "Crítico"),
            delta_color="normal" if bim["spi"] >= 0.95 else "inverse",
        )
        b2.metric(
            "CPI (5D)",
            f"{bim['cpi']:.2f}",
            delta="OK" if bim["cpi"] >= 0.95 else ("Alerta" if bim["cpi"] >= 0.90 else "Crítico"),
            delta_color="normal" if bim["cpi"] >= 0.95 else "inverse",
        )
        b3.metric(
            "Seguimiento 360°",
            str(bim["visual_360_weekly"]),
            delta="Semanal activo" if bim["visual_360_weekly"] == "Sí" else "Sin captura",
            delta_color="off",
        )

        st.caption(f"Clash Detection resuelto: **{bim['clash_resolved_pct']:.0f}%**")
        st.progress(int(bim["clash_resolved_pct"]))

        bim_alerts = list(bim["nogo_reasons"]) + list(bim["caution_reasons"])  # type: ignore[arg-type]
        if bim_alerts:
            for alert in bim_alerts:
                if alert in bim["nogo_reasons"]:  # type: ignore[operator]
                    st.error(alert)
                else:
                    st.warning(alert)
        else:
            st.success("Control 4D/5D, Clash Detection y seguimiento visual 360° dentro de estándares ISO 19650.")

    with col_right:
        st.subheader("💵 Desglose Financiero y Ciclo de Capital")
        st.caption(f"Modelo activo: **{financing_model}**")

        if is_cp_loan:
            fin_rows = [
                {"Concepto": "Terreno (Asking Price)", "Monto (USD)": fin["asking_price"], "% del ARV": (fin["asking_price"] / fin["arv"] * 100) if fin["arv"] else 0.0},
                {"Concepto": f"Hard Costs ({sqft_buildable:,.0f} sqft × ${hard_cost_per_sqft:,.2f})", "Monto (USD)": fin["hard_costs"], "% del ARV": (fin["hard_costs"] / fin["arv"] * 100) if fin["arv"] else 0.0},
                {"Concepto": "Site Work / Impact Fees / Séptico", "Monto (USD)": fin["site_work_costs"], "% del ARV": (fin["site_work_costs"] / fin["arv"] * 100) if fin["arv"] else 0.0},
                {"Concepto": f"Soft Costs / Cierre Desarrollador ({closing_sales_pct:.1f}% de ARV)", "Monto (USD)": fin["closing_sales_costs"], "% del ARV": (fin["closing_sales_costs"] / fin["arv"] * 100) if fin["arv"] else 0.0},
                {"Concepto": "Financing Costs (0.0% — CP Loan Comprador)", "Monto (USD)": 0.0, "% del ARV": 0.0},
                {"Concepto": "COSTO TOTAL DEL PROYECTO", "Monto (USD)": fin["total_cost"], "% del ARV": (fin["total_cost"] / fin["arv"] * 100) if fin["arv"] else 0.0},
                {"Concepto": "ARV Estimado (Ingreso Bruto)", "Monto (USD)": fin["arv"], "% del ARV": 100.0 if fin["arv"] else 0.0},
                {"Concepto": "UTILIDAD NETA PROYECTADA", "Monto (USD)": fin["net_profit"], "% del ARV": (fin["net_profit"] / fin["arv"] * 100) if fin["arv"] else 0.0},
            ]
        else:
            fin_label = (
                f"Financing Costs ({financing_pct:.1f}% base × {construction_months:.1f}/7m = "
                f"{fin['effective_financing_pct']:.2f}% efect.)"
            )
            fin_rows = [
                {"Concepto": "Terreno (Asking Price)", "Monto (USD)": fin["asking_price"], "% del ARV": (fin["asking_price"] / fin["arv"] * 100) if fin["arv"] else 0.0},
                {"Concepto": f"Hard Costs ({sqft_buildable:,.0f} sqft × ${hard_cost_per_sqft:,.2f})", "Monto (USD)": fin["hard_costs"], "% del ARV": (fin["hard_costs"] / fin["arv"] * 100) if fin["arv"] else 0.0},
                {"Concepto": "Site Work / Impact Fees / Séptico", "Monto (USD)": fin["site_work_costs"], "% del ARV": (fin["site_work_costs"] / fin["arv"] * 100) if fin["arv"] else 0.0},
                {"Concepto": f"Soft Costs ({soft_costs_pct:.1f}% de Hard)", "Monto (USD)": fin["soft_costs"], "% del ARV": (fin["soft_costs"] / fin["arv"] * 100) if fin["arv"] else 0.0},
                {"Concepto": fin_label, "Monto (USD)": fin["financing_costs"], "% del ARV": (fin["financing_costs"] / fin["arv"] * 100) if fin["arv"] else 0.0},
                {"Concepto": f"Closing & Sales Costs ({closing_sales_pct:.1f}% de ARV)", "Monto (USD)": fin["closing_sales_costs"], "% del ARV": (fin["closing_sales_costs"] / fin["arv"] * 100) if fin["arv"] else 0.0},
                {"Concepto": "COSTO TOTAL DEL PROYECTO", "Monto (USD)": fin["total_cost"], "% del ARV": (fin["total_cost"] / fin["arv"] * 100) if fin["arv"] else 0.0},
                {"Concepto": "ARV Estimado (Ingreso Bruto)", "Monto (USD)": fin["arv"], "% del ARV": 100.0 if fin["arv"] else 0.0},
                {"Concepto": "UTILIDAD NETA PROYECTADA", "Monto (USD)": fin["net_profit"], "% del ARV": (fin["net_profit"] / fin["arv"] * 100) if fin["arv"] else 0.0},
            ]
        fin_df = pd.DataFrame(fin_rows)
        st.dataframe(
            fin_df.style.format({"Monto (USD)": "${:,.0f}", "% del ARV": "{:.1f}%"}),
            width="stretch",
            hide_index=True,
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Costo Total", f"${fin['total_cost']:,.0f}", delta=f"Financ. ${fin['monthly_financing_cost']:,.0f}/mes", delta_color="off")
        m2.metric("Utilidad Neta", f"${fin['net_profit']:,.0f}", delta=f"Net ROI {fin['net_roi_pct']:.1f}%")
        m3.metric("Valor Residual del Suelo", f"${fin['residual_land_value']:,.0f}", delta=f"{fin['land_spread']:+,.0f} vs Asking")

        c1, c2, c3 = st.columns(3)
        c1.metric(
            "Tiempo Construcción",
            f"{fin['construction_months']:.1f} meses",
            delta=f"Fases: {phase_permits_design:.1f}m / {phase_shell:.1f}m / {phase_finishes:.1f}m",
            delta_color="off",
        )
        c2.metric(
            "Ciclo Total Capital",
            f"{fin['capital_cycle_months']:.2f} meses",
            delta=f"{fin['construction_months']:.1f}m obra + {fin['dom_months']:.2f}m DOM",
            delta_color="off",
        )
        c3.metric(
            "ROI Anualizado",
            f"{fin['annualized_roi_pct']:.1f}%",
            delta=f"Net ROI × (12 / {fin['capital_cycle_months']:.2f})",
            delta_color="off",
        )

        chart_df = pd.DataFrame(
            {
                "Rubro": ["Terreno", "Hard Costs", "Site Work", "Soft Costs", "Financiación", "Cierre/Venta", "Utilidad Neta"],
                "USD": [
                    fin["asking_price"],
                    fin["hard_costs"],
                    fin["site_work_costs"],
                    fin["soft_costs"],
                    fin["financing_costs"],
                    fin["closing_sales_costs"],
                    max(fin["net_profit"], 0.0),
                ],
            }
        ).set_index("Rubro")
        st.bar_chart(chart_df, height=200)

        st.markdown("---")
        st.subheader("🧪 Simulador de Estrés y Plan B")
        st.caption(
            f"Sensibilidad simultánea bajo **{financing_model}** (incluyendo Site Work ${site_work_costs:,.0f})."
        )

        stress_specs = [
            ("a) Caso Base (actual)", 1.00, 1.00, 0.0),
            ("b) Sobrecosto de obra (+10% Hard Costs)", 1.00, 1.10, 0.0),
            ("c) Retraso de obra (+2 meses)", 1.00, 1.00, 2.0),
            ("d) Caída de mercado (-5% ARV)", 0.95, 1.00, 0.0),
        ]
        verdict_badge_map = {"GO": "🟢 GO", "PRECAUCIÓN": "🟡 PRECAUCIÓN", "NO-GO": "🔴 NO-GO"}
        stress_records = []
        stress_map: Dict[str, Dict[str, object]] = {}

        for sc_name, arv_mult, hard_mult, extra_months in stress_specs:
            sc_fin = compute_financials(
                arv=float(market["arv"]) * arv_mult,
                asking_price=float(asking_price),
                sqft_buildable=float(sqft_buildable),
                hard_cost_per_sqft=float(hard_cost_per_sqft) * hard_mult,
                soft_costs_pct=float(soft_costs_pct),
                financing_pct=float(financing_pct),
                closing_sales_pct=float(closing_sales_pct),
                min_net_roi_pct=float(min_net_roi_pct),
                construction_months=float(construction_months) + extra_months,
                avg_dom=float(market["avg_dom"]),
                site_work_costs=float(site_work_costs),
            )
            sc_fin_18 = compute_financials(
                arv=float(market["arv"]) * arv_mult,
                asking_price=float(asking_price),
                sqft_buildable=float(sqft_buildable),
                hard_cost_per_sqft=float(hard_cost_per_sqft) * hard_mult,
                soft_costs_pct=float(soft_costs_pct),
                financing_pct=float(financing_pct),
                closing_sales_pct=float(closing_sales_pct),
                min_net_roi_pct=max(float(min_net_roi_pct), 18.0),
                construction_months=float(construction_months) + extra_months,
                avg_dom=float(market["avg_dom"]),
                site_work_costs=float(site_work_costs),
            )
            sc_verdict, _, _ = evaluate_verdict(
                checklist_states=checklist_states,
                market=market,
                fin=sc_fin,
                bim=bim,
                min_net_roi_pct=float(min_net_roi_pct),
                max_dom=int(max_dom),
            )
            stress_records.append(
                {
                    "Escenario": sc_name,
                    "ARV ($)": sc_fin["arv"],
                    "Costo Total ($)": sc_fin["total_cost"],
                    "Utilidad Neta ($)": sc_fin["net_profit"],
                    "Net ROI (%)": sc_fin["net_roi_pct"],
                    "ROI Anual. (%)": sc_fin["annualized_roi_pct"],
                    "Precio Techo Lote ($)": sc_fin_18["residual_land_value"],
                    "Veredicto": verdict_badge_map[sc_verdict],
                }
            )
            stress_map[sc_name] = {
                "fin": sc_fin,
                "ceiling_price": sc_fin_18["residual_land_value"],
                "verdict": sc_verdict,
            }

        stress_df = pd.DataFrame(stress_records)
        st.dataframe(
            stress_df.style.format(
                {
                    "ARV ($)": "${:,.0f}",
                    "Costo Total ($)": "${:,.0f}",
                    "Utilidad Neta ($)": "${:,.0f}",
                    "Net ROI (%)": "{:.1f}%",
                    "ROI Anual. (%)": "{:.1f}%",
                    "Precio Techo Lote ($)": "${:,.0f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )

        selected_stress_sc = st.selectbox(
            "Escenario de referencia para Precio Techo de Oferta (Plan B)",
            options=[s[0] for s in stress_specs],
            index=0,
            key="stress_ceiling_scenario",
        )
        sel_info = stress_map[selected_stress_sc]
        ceiling_val = float(sel_info["ceiling_price"])
        target_roi_floor = max(float(min_net_roi_pct), 18.0)
        diff_vs_asking = ceiling_val - float(asking_price)
        box_cls = "ceiling-box" if diff_vs_asking >= 0 else "ceiling-box-warn"
        if ceiling_val <= 0:
            action_note = (
                f"Incluso a $0 por el lote, este escenario no alcanza Net ROI ≥ {target_roi_floor:.0f}% "
                "(requiere reducir Hard Costs o cambiar a Preventa / CP Loan)."
            )
        elif diff_vs_asking >= 0:
            action_note = (
                f"Asking Price (${asking_price:,.0f}) está dentro del techo permitido con un colchón de negociación de "
                f"<strong>+${diff_vs_asking:,.0f}</strong>."
            )
        else:
            discount_pct = (abs(diff_vs_asking) / asking_price * 100.0) if asking_price > 0 else 0.0
            action_note = (
                f"Para sostener Net ROI ≥ {target_roi_floor:.0f}% en este escenario, negocia un descuento mínimo de "
                f"<strong>${abs(diff_vs_asking):,.0f} ({discount_pct:.1f}%)</strong> sobre el Asking Price actual (${asking_price:,.0f})."
            )

        st.markdown(
            _clean_html(
                f"""
                <div class="{box_cls}">
                    <div class="ceiling-title">🎯 Precio Techo de Oferta — {html.escape(selected_stress_sc)} (Net ROI ≥ {target_roi_floor:.0f}%)</div>
                    <div class="ceiling-price">${max(ceiling_val, 0.0):,.0f} USD</div>
                    <div class="ceiling-detail">{action_note}</div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        st.markdown("---")
        st.subheader("📊 Mercadeo, Liquidez y Comparables (90 días)")

        if market["error"]:
            st.error(str(market["error"]))
        else:
            for fw in market.get("filter_warnings", []):
                st.warning(f"⚠️ {fw}")

            filter_label = (
                f"Filtro activo: **Obra Nueva (`year_built ≥ {int(min_year_built)}`)**"
                if only_new_build and market.get("has_year_built")
                else "Mostrando todos los años de construcción"
            )
            hygiene_parts = []
            if int(market.get("removed_dups", 0)) > 0:
                hygiene_parts.append(f"{market['removed_dups']} duplicado(s) depurado(s)")
            if int(market.get("removed_units", 0)) > 0:
                hygiene_parts.append(f"{market['removed_units']} townhome/unidad(es) excluida(s)")
            hygiene_txt = (" • 🧹 Higiene: " + ", ".join(hygiene_parts)) if hygiene_parts else ""
            st.caption(
                f"{filter_label}{hygiene_txt} • Seleccionados: **{market['sold_count']} de {market['visible_count']}** comparables "
                "(desmarca filas en `Incluir` para recalcular ARV, Net ROI y Valor Residual al instante)."
            )

            liq1, liq2, liq3, liq4 = st.columns(4)
            liq1.metric("DOM Promedio", f"{market['avg_dom']:.1f} días", delta=f"Máx {max_dom} d", delta_color="off")
            liq2.metric(
                "Meses de Inventario (MSI)",
                f"{market['msi']:.2f}",
                delta=str(market["active_source"]) if market["active_source"] == "CSV (columna msi)" else f"{market['active_count']} activos",
                delta_color="off",
            )
            liq3.metric("Sale-to-List Ratio", f"{market['sale_to_list_pct']:.1f}%")
            liq4.metric(
                "$/SqFt Promedio",
                f"${market['avg_price_per_sqft']:,.2f}",
                delta=f"{market['sold_count']}/{market['visible_count']} comps",
                delta_color="off",
            )

            sold_display_df: pd.DataFrame = market["sold_df"]  # type: ignore[assignment]
            col_cfg = {
                "Incluir": st.column_config.CheckboxColumn(
                    "Incluir",
                    help="Desmarca para excluir este comparable del cálculo de ARV, Net ROI y Valor Residual.",
                    default=True,
                ),
                "Año": st.column_config.NumberColumn("Año", format="%d"),
                "Precio Lista ($)": st.column_config.NumberColumn("Precio Lista ($)", format="$%,.0f"),
                "Precio Venta ($)": st.column_config.NumberColumn("Precio Venta ($)", format="$%,.0f"),
                "SqFt": st.column_config.NumberColumn("SqFt", format="%,.0f"),
                "$/SqFt": st.column_config.NumberColumn("$/SqFt", format="$%.2f"),
                "Sale/List (%)": st.column_config.NumberColumn("Sale/List (%)", format="%.1f%%"),
                "DOM": st.column_config.NumberColumn("DOM", format="%d"),
                "MSI": st.column_config.NumberColumn("MSI", format="%.2f"),
            }
            applicable_cfg = {k: v for k, v in col_cfg.items() if k in sold_display_df.columns}
            readonly_cols = [c for c in sold_display_df.columns if c != "Incluir"]

            st.data_editor(
                sold_display_df,
                column_config=applicable_cfg,
                disabled=readonly_cols,
                hide_index=True,
                width="stretch",
                key=comps_editor_key,
            )

    verdict, css_class, reasons = evaluate_verdict(
        checklist_states=checklist_states,
        market=market,
        fin=fin,
        bim=bim,
        min_net_roi_pct=float(min_net_roi_pct),
        max_dom=int(max_dom),
    )

    verdict_icons = {"GO": "🟢", "PRECAUCIÓN": "🟡", "NO-GO": "🔴"}
    verdict_subtitles = {
        "GO": "Oportunidad viable bajo criterios técnicos, financieros, de liquidez y gobernanza BIM (ISO 19650).",
        "PRECAUCIÓN": "Sin bloqueos eliminatorios absolutos, pero presenta alertas en precio, plazo, mercado o control BIM 4D/5D.",
        "NO-GO": "Descartar lote o reestructurar completamente: incumple criterio técnico eliminatorio, umbral financiero o desviación BIM crítica.",
    }

    with verdict_container:
        reasons_html = "".join(f"<li>{html.escape(str(r))}</li>" for r in reasons)
        st.markdown(
            _clean_html(
                f"""
                <div class="verdict-banner {css_class}">
                    <div class="verdict-title">{verdict_icons[verdict]} VEREDICTO AUDITORÍA: {verdict}</div>
                    <div class="verdict-subtitle">{verdict_subtitles[verdict]}</div>
                    <ul class="verdict-reasons">{reasons_html}</ul>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

    with kpi_container:
        k1, k2, k3, k4, k5 = st.columns(5)

        with k1:
            st.markdown(
                _clean_html(
                    f"""
                    <div class="kpi-card">
                        <div class="kpi-label">ARV Estimado</div>
                        <div class="kpi-value">${fin['arv']:,.0f}</div>
                        <div class="kpi-delta-neutral">{sqft_buildable:,.0f} sqft × ${market['avg_price_per_sqft']:,.2f}/sqft</div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )

        roi_diff = fin["net_roi_pct"] - min_net_roi_pct
        roi_cls = "kpi-delta-pos" if roi_diff >= 0 else ("kpi-delta-warn" if roi_diff >= -5 else "kpi-delta-neg")
        with k2:
            st.markdown(
                _clean_html(
                    f"""
                    <div class="kpi-card">
                        <div class="kpi-label">Net ROI / Anualizado</div>
                        <div class="kpi-value">{fin['net_roi_pct']:.1f}%</div>
                        <div class="kpi-subvalue">Anualizado: {fin['annualized_roi_pct']:.1f}%</div>
                        <div class="{roi_cls}">{roi_diff:+.1f} pp vs mín ({min_net_roi_pct:.1f}%)</div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )

        spread = fin["land_spread"]
        spread_cls = "kpi-delta-pos" if spread >= 0 else "kpi-delta-neg"
        spread_label = f"Margen +${spread:,.0f}" if spread >= 0 else f"Sobreprecio ${abs(spread):,.0f}"
        with k3:
            st.markdown(
                _clean_html(
                    f"""
                    <div class="kpi-card">
                        <div class="kpi-label">Valor Residual vs. Asking</div>
                        <div class="kpi-value">${fin['residual_land_value']:,.0f}</div>
                        <div class="{spread_cls}">Asking ${asking_price:,.0f} • {spread_label}</div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )

        avg_dom_val = float(market["avg_dom"])
        dom_diff = avg_dom_val - max_dom
        dom_cls = "kpi-delta-pos" if dom_diff <= 0 else ("kpi-delta-warn" if avg_dom_val <= max_dom * 1.5 else "kpi-delta-neg")
        with k4:
            st.markdown(
                _clean_html(
                    f"""
                    <div class="kpi-card">
                        <div class="kpi-label">Ciclo Capital &amp; DOM</div>
                        <div class="kpi-value">{fin['capital_cycle_months']:.1f} meses</div>
                        <div class="kpi-subvalue">DOM: {avg_dom_val:.1f} d (máx {max_dom} d)</div>
                        <div class="{dom_cls}">Obra {fin['construction_months']:.1f}m • MSI {market['msi']:.1f}m • S/L {market['sale_to_list_pct']:.1f}%</div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )

        with k5:
            st.markdown(
                _clean_html(
                    f"""
                    <div class="kpi-card">
                        <div class="kpi-label">Salud BIM (4D/5D)</div>
                        <div class="kpi-value">{bim['status']}</div>
                        <div class="kpi-subvalue">{bim['lod_target']} • 360°: {bim['visual_360_weekly']}</div>
                        <div class="{bim['kpi_delta_cls']}">SPI {bim['spi']:.2f} • CPI {bim['cpi']:.2f} • Clash {bim['clash_resolved_pct']:.0f}%</div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )

    lot_label_clean = clean_display_title(rc_address.strip() if rc_address.strip() else udo_source_name)
    slug_name = re.sub(r"[^A-Za-z0-9]+", "_", lot_label_clean).strip("_").lower()[:45] or "lote_terravision"
    today_tag = dt.date.today().isoformat()

    exec_md = build_executive_sheet_md(
        lot_address=lot_label_clean,
        udo_source=udo_source_name,
        csv_source=csv_source_name,
        financing_model=financing_model,
        verdict=verdict,
        reasons=reasons,
        fin=fin,
        market=market,
        bim=bim,
        checklist_states=checklist_states,
        fin_rows=fin_rows,
        stress_records=stress_records,
        selected_stress_sc=selected_stress_sc,
        ceiling_val=ceiling_val,
        target_roi_floor=target_roi_floor,
        sqft_buildable=float(sqft_buildable),
        hard_cost_per_sqft=float(hard_cost_per_sqft),
        rc_beds=int(rc_beds),
        rc_baths=float(rc_baths),
    )
    exec_html = build_executive_sheet_html(
        lot_address=lot_label_clean,
        udo_source=udo_source_name,
        csv_source=csv_source_name,
        financing_model=financing_model,
        verdict=verdict,
        reasons=reasons,
        fin=fin,
        market=market,
        bim=bim,
        checklist_states=checklist_states,
        fin_rows=fin_rows,
        stress_records=stress_records,
        selected_stress_sc=selected_stress_sc,
        ceiling_val=ceiling_val,
        target_roi_floor=target_roi_floor,
        sqft_buildable=float(sqft_buildable),
        hard_cost_per_sqft=float(hard_cost_per_sqft),
        rc_beds=int(rc_beds),
        rc_baths=float(rc_baths),
    )

    with actions_container:
        st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)
        act1, act2, act3 = st.columns(3)
        with act1:
            if st.button("💾 Guardar en Pipeline y Nube", width="stretch", type="primary", key="save_pipeline_btn"):
                now_stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
                save_lot_to_pipeline(
                    {
                        "fecha": now_stamp,
                        "direccion": lot_label_clean,
                        "modelo": financing_model,
                        "asking_price": round(float(asking_price), 2),
                        "site_work": round(float(site_work_costs), 2),
                        "arv_estimado": round(float(fin["arv"]), 2),
                        "ppsf_promedio": round(float(market["avg_price_per_sqft"]), 2),
                        "net_roi": round(float(fin["net_roi_pct"]), 2),
                        "valor_residual": round(float(fin["residual_land_value"]), 2),
                        "precio_techo_estres": round(max(float(ceiling_val), 0.0), 2),
                        "veredicto": verdict,
                    }
                )
                cap_req = (
                    float(asking_price) + float(site_work_costs)
                    if is_cp_loan
                    else float(asking_price) + float(site_work_costs) + 0.20 * float(fin["hard_costs"])
                )
                upsert_oportunidad(
                    {
                        "fecha_ingesta": now_stamp,
                        "nombre_lote": lot_label_clean,
                        "pais": audit_pais,
                        "vertical": audit_vertical,
                        "modelo_financiero": financing_model,
                        "asking_price": round(float(asking_price), 2),
                        "capital_requerido": round(cap_req, 2),
                        "rentabilidad_principal": round(float(fin["net_roi_pct"]), 2),
                        "dom": round(float(market["avg_dom"]), 1),
                        "valor_residual": round(float(fin["residual_land_value"]), 2),
                        "precio_techo": round(max(float(ceiling_val), 0.0), 2),
                        "veredicto": normalize_veredicto(verdict),
                        "ruta_expediente": override_exp_path or f"auditoria::{lot_label_clean}::{financing_model}",
                        "notas_agente": (
                            f"Auditado en Modo Experto • ARV ${fin['arv']:,.0f} • Site Work ${site_work_costs:,.0f} • "
                            f"ROI Anual {fin['annualized_roi_pct']:.1f}% • BIM {bim['status']}."
                        ),
                    }
                )
                st.session_state["_pipeline_saved_msg"] = (
                    f"✅ Lote '{lot_label_clean}' guardado en la nube y en /data/pipeline_lotes.csv."
                )
                st.rerun()
        with act2:
            st.download_button(
                "📄 Descargar Ficha Ejecutiva (.md)",
                data=exec_md.encode("utf-8"),
                file_name=f"ficha_ejecutiva_{slug_name}_{today_tag}.md",
                mime="text/markdown",
                width="stretch",
                key="download_exec_md_btn",
            )
        with act3:
            st.download_button(
                "🖨️ Descargar Ficha Ejecutiva (.html / PDF)",
                data=exec_html.encode("utf-8"),
                file_name=f"ficha_ejecutiva_{slug_name}_{today_tag}.html",
                mime="text/html",
                width="stretch",
                key="download_exec_html_btn",
                help="Abre el archivo en tu navegador y usa Imprimir / Guardar como PDF.",
            )
        if "_pipeline_saved_msg" in st.session_state:
            st.success(st.session_state.pop("_pipeline_saved_msg"))

    st.markdown("---")
    st.subheader("📂 Historial de Pipeline Manual")
    pipeline_df = load_pipeline_df()
    if pipeline_df.empty:
        st.info("Aún no has guardado simulaciones manuales en el pipeline local.")
    else:
        pipeline_sorted = pipeline_df.copy()
        pipeline_sorted["net_roi"] = pd.to_numeric(pipeline_sorted["net_roi"], errors="coerce")
        pipeline_sorted = pipeline_sorted.sort_values(by="net_roi", ascending=False, na_position="last").reset_index(drop=True)

        pipe_fmt = {
            "asking_price": "${:,.0f}",
            "site_work": "${:,.0f}",
            "arv_estimado": "${:,.0f}",
            "ppsf_promedio": "${:,.2f}",
            "net_roi": "{:.2f}%",
            "valor_residual": "${:,.0f}",
            "precio_techo_estres": "${:,.0f}",
        }
        st.dataframe(
            pipeline_sorted.style.format(pipe_fmt, na_rep="—"),
            width="stretch",
            hide_index=True,
        )

        p_col1, p_col2, _ = st.columns([1.2, 1.2, 2.0])
        with p_col1:
            st.download_button(
                "⬇️ Descargar Pipeline (.csv)",
                data=pipeline_sorted.to_csv(index=False).encode("utf-8"),
                file_name=f"pipeline_lotes_{today_tag}.csv",
                mime="text/csv",
                width="stretch",
                key="download_pipeline_csv_btn",
            )
        with p_col2:
            if st.button("🗑️ Limpiar / Reiniciar historial", width="stretch", key="clear_pipeline_btn"):
                clear_pipeline()
                st.rerun()


# ---------------------------------------------------------------------------
# Pestaña 3: 📂 Portafolio y Radar
# ---------------------------------------------------------------------------
def render_portfolio_and_radar_tab(all_opps_df: pd.DataFrame, cfo_df: pd.DataFrame) -> None:
    if "_audit_loaded_banner" in st.session_state:
        st.success(st.session_state.pop("_audit_loaded_banner"))

    f1, f2, f3 = st.columns([1.0, 1.45, 1.0], gap="medium")
    with f1:
        sel_paises = st.multiselect(
            "🌍 País",
            options=PAISES_VALIDOS,
            default=PAISES_VALIDOS,
            format_func=lambda p: PAIS_DISPLAY.get(p, p),
            key="portfolio_filter_pais",
        )
    with f2:
        sel_tipos = st.multiselect(
            "🏗️ Tipo de Proyecto",
            options=VERTICALES_OPCIONES,
            default=VERTICALES_OPCIONES,
            format_func=lambda v: VERTICAL_DISPLAY.get(v, v),
            key="portfolio_filter_tipo",
        )
    with f3:
        sel_veredictos = st.multiselect(
            "🚦 Veredicto",
            options=VEREDICTOS_VALIDOS,
            default=VEREDICTOS_VALIDOS,
        )

    if cfo_df.empty:
        filtered_df = cfo_df.copy()
    else:
        norm_verts = cfo_df["vertical"].map(lambda v: normalize_vertical(str(v)))
        mask = (
            cfo_df["pais"].isin(sel_paises)
            & norm_verts.isin(sel_tipos)
            & cfo_df["veredicto"].isin(sel_veredictos)
        )
        filtered_df = cfo_df.loc[mask].reset_index(drop=True)

    badge_map = {"GO": "🟢 GO", "REVISAR": "🟡 REVISAR", "NO-GO": "🔴 NO-GO"}

    if filtered_df.empty:
        st.info(
            "No hay proyectos que coincidan con los filtros seleccionados. "
            "Ajusta los filtros de arriba o sube nuevos lotes en **➕ Subir Nuevo Lote**."
        )
    else:
        st.caption(f"Mostrando **{len(filtered_df)}** proyecto(s) ordenados por Score CFO y prioridad GO.")

        table_df = pd.DataFrame(
            {
                "Veredicto": filtered_df["veredicto"].map(lambda v: badge_map.get(str(v), str(v))),
                "Score CFO": pd.to_numeric(filtered_df["score_cfo"], errors="coerce"),
                "Proyecto": filtered_df["nombre_lote"].map(lambda n: clean_display_title(str(n))),
                "País": filtered_df["pais"].map(lambda p: PAIS_DISPLAY.get(str(p), str(p))),
                "Tipo": [
                    format_vertical_for_country(str(r["vertical"]), str(r["pais"]))
                    for _, r in filtered_df.iterrows()
                ],
                "Capital": pd.to_numeric(filtered_df["capital_requerido"], errors="coerce"),
                "Rentabilidad": pd.to_numeric(filtered_df["rentabilidad_principal"], errors="coerce"),
            }
        )

        st.dataframe(
            table_df,
            column_config={
                "Veredicto": st.column_config.TextColumn("Veredicto", width="small"),
                "Score CFO": st.column_config.NumberColumn("Score CFO", format="%.1f", width="small"),
                "Proyecto": st.column_config.TextColumn("Proyecto", width="large"),
                "País": st.column_config.TextColumn("País", width="small"),
                "Tipo": st.column_config.TextColumn("Tipo", width="medium"),
                "Capital": st.column_config.NumberColumn("Capital", format="$%,.0f", width="small"),
                "Rentabilidad": st.column_config.NumberColumn("Rentabilidad", format="%.1f%%", width="small"),
            },
            width="stretch",
            hide_index=True,
        )

        st.markdown("<div style='height: 0.65rem;'></div>", unsafe_allow_html=True)
        opp_records = filtered_df.to_dict("records")
        opp_labels = [
            f"{badge_map.get(str(r['veredicto']), r['veredicto'])}  |  Score {float(r['score_cfo']):.1f}  —  "
            f"{clean_display_title(str(r['nombre_lote']))} ({PAIS_DISPLAY.get(str(r['pais']), r['pais'])} · "
            f"{format_vertical_for_country(str(r['vertical']), str(r['pais']))})"
            for r in opp_records
        ]
        sel_idx = st.selectbox(
            "🔎 Selecciona un proyecto para ver su ficha detallada",
            options=list(range(len(opp_records))),
            format_func=lambda i: opp_labels[i],
            key="portfolio_selected_idx",
        )
        sel_opp = opp_records[sel_idx]
        sel_name = clean_display_title(str(sel_opp["nombre_lote"]))
        sel_pais = PAIS_DISPLAY.get(str(sel_opp["pais"]), str(sel_opp["pais"]))
        sel_tipo = format_vertical_for_country(str(sel_opp["vertical"]), str(sel_opp["pais"]))
        sel_maps_url = build_maps_url(sel_name)
        sel_verd = str(sel_opp["veredicto"])
        sel_notes = str(sel_opp.get("notas_agente") or "").strip() or "Sin notas adicionales registradas."
        sel_source = str(sel_opp.get("ruta_expediente") or "Registro en la nube")

        st.markdown(
            _clean_html(
                f"""
                <div class="tv-glass">
                    <div class="tv-pill-row">
                        {_verdict_badge_html(sel_verd)}
                        <span class="tv-badge tv-badge-score">Score CFO: {float(sel_opp['score_cfo']):.1f} / 100</span>
                        <span class="tv-badge tv-badge-meta">🌍 {html.escape(sel_pais)}</span>
                        <span class="tv-badge tv-badge-meta">🏗️ {html.escape(sel_tipo)}</span>
                        <a class="tv-map-link" href="{html.escape(sel_maps_url)}" target="_blank" rel="noopener">📍 Street View / Mapa</a>
                    </div>
                    <div class="tv-winner-name" style="font-size:1.45rem;">{html.escape(sel_name)}</div>
                    <div style="font-size:0.88rem;color:#94A3B8;margin-bottom:0.4rem;">
                        Modelo: <strong style="color:#E2E8F0;">{html.escape(str(sel_opp.get('modelo_financiero') or 'Estándar'))}</strong>
                        &nbsp;·&nbsp; Ingreso: {html.escape(str(sel_opp.get('fecha_ingesta') or '—'))}
                    </div>
                    <div class="tv-detail-grid">
                        <div class="tv-detail-box">
                            <div class="tv-detail-lbl">💵 Capital Necesario</div>
                            <div class="tv-detail-val" style="color:#00F5FF;">${float(sel_opp['capital_requerido']):,.0f}</div>
                        </div>
                        <div class="tv-detail-box">
                            <div class="tv-detail-lbl">🏷️ Precio Terreno (Asking)</div>
                            <div class="tv-detail-val">${float(sel_opp['asking_price']):,.0f}</div>
                        </div>
                        <div class="tv-detail-box">
                            <div class="tv-detail-lbl">📈 Rentabilidad (ROI)</div>
                            <div class="tv-detail-val" style="color:#00FF9D;">{float(sel_opp['cfo_roi']):.1f}%</div>
                        </div>
                        <div class="tv-detail-box">
                            <div class="tv-detail-lbl">🚀 Retorno Capital (ROE)</div>
                            <div class="tv-detail-val" style="color:#00FF9D;">{float(sel_opp['cfo_roe']):.1f}%</div>
                        </div>
                        <div class="tv-detail-box">
                            <div class="tv-detail-lbl">⏱️ Tiempo Estimado</div>
                            <div class="tv-detail-val" style="color:#C084FC;">{float(sel_opp['cfo_cycle_months']):.1f} meses</div>
                        </div>
                        <div class="tv-detail-box">
                            <div class="tv-detail-lbl">🎯 Precio Techo Oferta</div>
                            <div class="tv-detail-val">${float(sel_opp['precio_techo']):,.0f}</div>
                        </div>
                    </div>
                    <div style="font-size:0.9rem;color:#E2E8F0;line-height:1.5;margin-top:0.5rem;">
                        <strong style="color:#00F5FF;">🤖 Resumen del Agente:</strong> {html.escape(sel_notes)}
                    </div>
                    <div style="font-size:0.8rem;color:#94A3B8;margin-top:0.35rem;">
                        📁 Fuente: <code>{html.escape(sel_source)}</code>
                    </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        act_l, act_r = st.columns([1.4, 2.6])
        with act_l:
            if st.button(
                "⚙️ Cargar en Modo Experto y Auditoría",
                width="stretch",
                key="portfolio_load_expert_btn",
            ):
                st.session_state["_pending_audit_load"] = sel_opp
                st.rerun()

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)
    expand_expert = bool(st.session_state.pop("_expand_expert_mode", False))
    with st.expander("⚙️ Modo Experto y Auditoría Profunda", expanded=expand_expert):
        render_expert_audit_section()


# ---------------------------------------------------------------------------
# Ensamblaje Principal de la Aplicación
# ---------------------------------------------------------------------------
all_opps_df = list_oportunidades()
cfo_ranked_df = compute_cfo_ranking(all_opps_df)

render_clean_sidebar(all_opps_df)
render_hero_banner()

tab_best, tab_upload, tab_portfolio = st.tabs(
    ["🏆 Mejor Inversión", "➕ Subir Nuevo Lote", "📂 Portafolio y Radar"]
)

with tab_best:
    render_best_investment_tab(all_opps_df, cfo_ranked_df)

with tab_upload:
    render_upload_tab()

with tab_portfolio:
    render_portfolio_and_radar_tab(all_opps_df, cfo_ranked_df)