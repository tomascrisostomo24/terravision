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

# Aplicar transferencia de lote desde Pestaña 1 ("🎯 Ranking Proactivo") ANTES de instanciar widgets
if "_pending_audit_load" in st.session_state:
    _opp = st.session_state.pop("_pending_audit_load")
    st.session_state["_active_audit_opp"] = _opp
    if float(_opp.get("asking_price") or 0.0) > 0:
        st.session_state["asking_price_input"] = float(_opp["asking_price"])
    if str(_opp.get("nombre_lote") or "").strip():
        st.session_state["rentcast_address_input"] = str(_opp["nombre_lote"]).strip()
    if _opp.get("pais") in PAISES_VALIDOS:
        st.session_state["audit_pais_select"] = _opp["pais"]
    _opp_vert = normalize_vertical(str(_opp.get("vertical") or ""))
    if _opp_vert in VERTICALES_OPCIONES:
        st.session_state["audit_vertical_select"] = _opp_vert
    _mod = str(_opp.get("modelo_financiero") or "")
    if _mod in ("Preventa / CP Loan (Asset-Light)", "Spec Build Tradicional"):
        st.session_state["financing_model_mode"] = _mod
    st.session_state["_audit_loaded_banner"] = (
        f"Lote **{_opp.get('nombre_lote')}** ({_opp.get('pais')} • {_opp.get('vertical')}) cargado en "
        "**🔬 Auditoría Profunda**. Haz clic en la pestaña 2 arriba para auditarlo."
    )

# ---------------------------------------------------------------------------
# Estilos visuales (semáforo, tarjetas KPI y bloques de análisis)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
    }
    .verdict-banner {
        border-radius: 14px;
        padding: 1.35rem 1.6rem;
        margin-bottom: 1.2rem;
        border-left: 10px solid;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.08);
    }
    .verdict-go {
        background: linear-gradient(135deg, #ecfdf3 0%, #d1fae5 100%);
        border-left-color: #059669;
        color: #064e3b;
    }
    .verdict-caution {
        background: linear-gradient(135deg, #fffbeb 0%, #fef3c7 100%);
        border-left-color: #d97706;
        color: #78350f;
    }
    .verdict-nogo {
        background: linear-gradient(135deg, #fef2f2 0%, #fee2e2 100%);
        border-left-color: #dc2626;
        color: #7f1d1d;
    }
    .verdict-title {
        font-size: 2.1rem;
        font-weight: 800;
        letter-spacing: 0.03em;
        margin: 0;
        line-height: 1.15;
    }
    .verdict-subtitle {
        font-size: 0.98rem;
        margin-top: 0.35rem;
        opacity: 0.92;
    }
    .verdict-reasons {
        margin: 0.65rem 0 0 1.2rem;
        padding: 0;
        font-size: 0.93rem;
    }
    .verdict-reasons li {
        margin-bottom: 0.2rem;
    }
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 0.95rem 1.05rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
        height: 100%;
    }
    .kpi-label {
        font-size: 0.74rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748b;
        margin-bottom: 0.28rem;
    }
    .kpi-value {
        font-size: 1.48rem;
        font-weight: 800;
        color: #0f172a;
        line-height: 1.2;
    }
    .kpi-subvalue {
        font-size: 0.88rem;
        font-weight: 700;
        color: #0f766e;
        margin-top: 0.18rem;
    }
    .kpi-delta-pos {
        font-size: 0.80rem;
        font-weight: 600;
        color: #059669;
        margin-top: 0.3rem;
    }
    .kpi-delta-neg {
        font-size: 0.80rem;
        font-weight: 600;
        color: #dc2626;
        margin-top: 0.3rem;
    }
    .kpi-delta-warn {
        font-size: 0.80rem;
        font-weight: 600;
        color: #d97706;
        margin-top: 0.3rem;
    }
    .kpi-delta-neutral {
        font-size: 0.80rem;
        color: #475569;
        margin-top: 0.3rem;
    }
    .evidence-box {
        background: #f8fafc;
        border-left: 3px solid #94a3b8;
        padding: 0.45rem 0.7rem;
        border-radius: 0 6px 6px 0;
        font-size: 0.83rem;
        color: #334155;
        margin-bottom: 0.85rem;
    }
    .bim-badge-ok {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        background: #d1fae5;
        color: #065f46;
        font-weight: 700;
        font-size: 0.78rem;
    }
    .bim-badge-warn {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        background: #fef3c7;
        color: #92400e;
        font-weight: 700;
        font-size: 0.78rem;
    }
    .bim-badge-crit {
        display: inline-block;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        background: #fee2e2;
        color: #991b1b;
        font-weight: 700;
        font-size: 0.78rem;
    }
    .section-tag {
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #0f766e;
    }
    .ceiling-box {
        background: linear-gradient(135deg, #f0fdfa 0%, #ccfbf1 100%);
        border: 1px solid #5eead4;
        border-left: 6px solid #0d9488;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-top: 0.6rem;
        color: #134e4a;
    }
    .ceiling-box-warn {
        background: linear-gradient(135deg, #fffbeb 0%, #fef3c7 100%);
        border: 1px solid #fcd34d;
        border-left: 6px solid #d97706;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-top: 0.6rem;
        color: #78350f;
    }
    .ceiling-title {
        font-size: 0.82rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.25rem;
    }
    .ceiling-price {
        font-size: 1.75rem;
        font-weight: 800;
        line-height: 1.2;
    }
    .ceiling-detail {
        font-size: 0.88rem;
        margin-top: 0.3rem;
    }
    .cfo-card {
        border-radius: 14px;
        padding: 1.15rem 1.3rem;
        border: 1px solid #cbd5e1;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
        height: 100%;
    }
    .cfo-winner-go {
        background: linear-gradient(135deg, #ecfdf5 0%, #f0fdfa 100%);
        border-color: #6ee7b7;
        border-left: 7px solid #059669;
        color: #064e3b;
    }
    .cfo-winner-rev {
        background: linear-gradient(135deg, #fffbeb 0%, #fef3c7 100%);
        border-color: #fcd34d;
        border-left: 7px solid #d97706;
        color: #78350f;
    }
    .cfo-winner-nogo {
        background: linear-gradient(135deg, #fef2f2 0%, #fee2e2 100%);
        border-color: #fca5a5;
        border-left: 7px solid #dc2626;
        color: #7f1d1d;
    }
    .cfo-tradeoff {
        background: linear-gradient(135deg, #f8fafc 0%, #eef2ff 100%);
        border-color: #c7d2fe;
        border-left: 7px solid #4f46e5;
        color: #1e293b;
    }
    .cfo-kicker {
        font-size: 0.74rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        opacity: 0.85;
        margin-bottom: 0.2rem;
    }
    .cfo-name {
        font-size: 1.25rem;
        font-weight: 800;
        line-height: 1.25;
        margin-bottom: 0.25rem;
    }
    .cfo-score-badge {
        display: inline-block;
        padding: 0.22rem 0.68rem;
        border-radius: 999px;
        background: #0f172a;
        color: #ffffff;
        font-weight: 800;
        font-size: 0.88rem;
        margin-right: 0.45rem;
    }
    .cfo-meta-pill {
        display: inline-block;
        padding: 0.18rem 0.55rem;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.78);
        border: 1px solid rgba(15, 23, 42, 0.12);
        font-size: 0.78rem;
        font-weight: 700;
        margin-right: 0.3rem;
        margin-top: 0.2rem;
    }
    .cfo-mini-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.5rem;
        margin: 0.8rem 0 0.7rem 0;
    }
    .cfo-mini-box {
        background: rgba(255, 255, 255, 0.82);
        border: 1px solid rgba(15, 23, 42, 0.09);
        border-radius: 9px;
        padding: 0.48rem 0.6rem;
    }
    .cfo-mini-lbl {
        font-size: 0.69rem;
        font-weight: 700;
        text-transform: uppercase;
        color: #64748b;
    }
    .cfo-mini-val {
        font-size: 1.02rem;
        font-weight: 800;
        color: #0f172a;
    }
    .cfo-mini-sub {
        font-size: 0.73rem;
        color: #334155;
    }
    .cfo-bullets {
        margin: 0.4rem 0 0 1.1rem;
        padding: 0;
        font-size: 0.87rem;
        line-height: 1.45;
    }
    .cfo-bullets li {
        margin-bottom: 0.25rem;
    }
    .cfo-vs-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.83rem;
        margin: 0.65rem 0;
        background: rgba(255, 255, 255, 0.78);
        border-radius: 8px;
        overflow: hidden;
    }
    .cfo-vs-table th, .cfo-vs-table td {
        padding: 0.38rem 0.5rem;
        border-bottom: 1px solid #e2e8f0;
        text-align: left;
    }
    .cfo-vs-table th {
        background: rgba(79, 70, 229, 0.08);
        font-weight: 700;
        color: #312e81;
    }
    .cfo-vs-table td.num {
        text-align: right;
        font-variant-numeric: tabular-nums;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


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
        # 2-byte CID (Identity-H, común en Google Docs / Skia / Word)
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

    # Indexar objetos PDF para resolver /F# -> Font Obj -> /ToUnicode CMap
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

    # Construir mapa de /F# -> CMap ToUnicode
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

    # Extraer texto de cada flujo de contenido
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
    # Prioriza el CSV de comparables más reciente en /data (excluyendo pipeline_lotes.csv)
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

    # Registrar consumo al disparar la solicitud real para proteger estrictamente el tope mensual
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

    # 1. Deduplicador automático por (sold_price, sqft), priorizando filas con year_built válido
    before_dedup = len(sold_df)
    sold_df["_has_valid_year"] = sold_df[col_year].notna() if col_year else False
    sold_df = (
        sold_df.sort_values(by="_has_valid_year", ascending=False, kind="mergesort")
        .drop_duplicates(subset=[col_sale, col_sqft], keep="first")
        .drop(columns=["_has_valid_year"])
        .copy()
    )
    removed_dups = before_dedup - len(sold_df)

    # 2. Filtro de Townhomes / Unidades (#, Unit, Apt, Suite)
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

    # 3. Filtro "Obra Nueva vs. Obra Nueva" (con protección ante ausencia de columna o 0 resultados)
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

    # Exclusión manual vía checkboxes `Incluir` de st.data_editor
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
    monthly_absorption = sold_count / 3.0  # ventana de 90 días = 3 meses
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

    # Ciclo Total de Capital y ROI Anualizado
    dom_months = avg_dom / 30.0
    capital_cycle_months = construction_months + dom_months
    annualized_roi_pct = (
        net_roi_pct * (12.0 / capital_cycle_months) if capital_cycle_months > 0 else 0.0
    )
    monthly_financing_cost = (
        financing_costs / construction_months if construction_months > 0 else 0.0
    )

    # Valor Residual del Suelo (L_max) exacto considerando site_work_costs y f_rate ajustado al plazo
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

    # Desviaciones severas (NO-GO) vs críticas/moderadas (PRECAUCIÓN)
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

    # Puntaje compuesto 0-100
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

    # 1. Regla eliminatoria estricta del Checklist Técnico
    if failed_items:
        nogo_reasons.append(
            f"Checklist Técnico Eliminatorio fallido: {', '.join(failed_items)} (NO-GO automático)."
        )

    # 2. Validación de datos de mercado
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

    # 3. Validación Financiera y Ciclo de Capital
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

    # 4. Gobernanza BIM (ISO 19650 / 4D-5D)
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
        nombre = str(row.get(name_col) or "").strip()
        if not nombre:
            continue
        modelo = _txt(row, ["modelofinanciero", "modelo"], "Preventa / CP Loan (Asset-Light)")
        pais_raw = _txt(row, ["pais", "country"], "")
        pais = normalize_pais(pais_raw) if pais_raw else infer_pais_from_text(f"{nombre} {safe_name}")
        vert_raw = _txt(row, ["vertical"], "")
        vertical = normalize_vertical(vert_raw) if vert_raw else infer_vertical_from_text(f"{nombre} {modelo}", pais)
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
                if asking_override > 0 and len(records) == 1:
                    rec["asking_price"] = round(float(asking_override), 2)
                    if float(rec.get("capital_requerido") or 0.0) <= 0:
                        rec["capital_requerido"] = round(float(asking_override), 2)
                if not str(rec.get("nombre_lote") or "").strip():
                    rec["nombre_lote"] = _clean_lot_name(saved_path)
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


def render_cloud_upload_panel(scope: str) -> None:
    """Formulario limpio para subir expedientes PDF/CSV/JSON directamente desde el navegador hacia Supabase."""
    with st.container(border=True):
        st.markdown("#### ☁️ Subir expediente PDF/CSV directo a Supabase")
        st.caption(
            "Carga fichas/dossiers en **PDF**, listados o comparables en **CSV**, o archivos **JSON**. "
            "Se procesan y registran al instante en el Ranking Proactivo."
        )
        with st.form(f"cloud_upload_form_{scope}", clear_on_submit=True):
            up_files = st.file_uploader(
                "Archivo(s) de expediente (PDF / CSV / JSON)",
                type=["pdf", "csv", "json"],
                accept_multiple_files=True,
                key=f"cloud_uploader_files_{scope}",
            )
            if scope == "sidebar":
                up_pais = st.selectbox(
                    "País",
                    options=["Auto-detectar"] + PAISES_VALIDOS,
                    index=0,
                    format_func=lambda p: p if p == "Auto-detectar" else PAIS_DISPLAY.get(p, p),
                    key=f"cloud_up_pais_{scope}",
                )
                up_vertical = st.selectbox(
                    "Vertical",
                    options=["Auto-detectar"] + VERTICALES_OPCIONES,
                    index=0,
                    format_func=lambda v: v if v == "Auto-detectar" else VERTICAL_DISPLAY.get(v, v),
                    key=f"cloud_up_vertical_{scope}",
                )
                up_nombre = st.text_input(
                    "Nombre del lote (opcional)",
                    value="",
                    placeholder="Vacío = extraer del archivo",
                    key=f"cloud_up_nombre_{scope}",
                )
                up_asking = st.number_input(
                    "Asking Price USD (opcional)",
                    min_value=0.0,
                    max_value=50_000_000.0,
                    value=0.0,
                    step=5_000.0,
                    format="%.0f",
                    key=f"cloud_up_asking_{scope}",
                    help="0 = detectar automáticamente desde el PDF/CSV.",
                )
            else:
                c1, c2 = st.columns(2)
                with c1:
                    up_pais = st.selectbox(
                        "País",
                        options=["Auto-detectar"] + PAISES_VALIDOS,
                        index=0,
                        format_func=lambda p: p if p == "Auto-detectar" else PAIS_DISPLAY.get(p, p),
                        key=f"cloud_up_pais_{scope}",
                    )
                with c2:
                    up_vertical = st.selectbox(
                        "Vertical",
                        options=["Auto-detectar"] + VERTICALES_OPCIONES,
                        index=0,
                        format_func=lambda v: v if v == "Auto-detectar" else VERTICAL_DISPLAY.get(v, v),
                        key=f"cloud_up_vertical_{scope}",
                    )
                c3, c4 = st.columns([1.6, 1.0])
                with c3:
                    up_nombre = st.text_input(
                        "Nombre del lote (opcional)",
                        value="",
                        placeholder="Déjalo vacío para extraerlo del archivo",
                        key=f"cloud_up_nombre_{scope}",
                    )
                with c4:
                    up_asking = st.number_input(
                        "Asking Price USD (opcional)",
                        min_value=0.0,
                        max_value=50_000_000.0,
                        value=0.0,
                        step=5_000.0,
                        format="%.0f",
                        key=f"cloud_up_asking_{scope}",
                        help="0 = detectar automáticamente desde el PDF/CSV.",
                    )

            submitted = st.form_submit_button(
                "☁️ Procesar y guardar en Supabase",
                type="primary",
                width="stretch",
            )
            if submitted:
                if not up_files:
                    st.warning("Selecciona al menos un archivo PDF, CSV o JSON antes de cargar.")
                else:
                    n_saved, names, warns = ingest_uploaded_expedientes(
                        uploaded_files=list(up_files),
                        pais_override=str(up_pais),
                        vertical_override=str(up_vertical),
                        nombre_override=str(up_nombre),
                        asking_override=float(up_asking),
                    )
                    st.session_state["_cloud_upload_feedback"] = {
                        "count": n_saved,
                        "names": names,
                        "warnings": warns,
                    }
                    st.session_state[f"_show_cloud_upload_{scope}"] = False
                    st.rerun()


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
        # Menor capital propio relativo al asking mejora el apalancamiento efectivo sobre equity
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

    base_months = out["vertical"].map(lambda v: float(VERTICAL_CYCLE_MONTHS.get(normalize_vertical(str(v)), 8.0)))
    out["cfo_cycle_months"] = (base_months + (out["cfo_dom_eff"] / 30.0)).round(2)

    # Sub-scores normalizados 0-100 con anclas financieras estables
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


def render_cfo_advisor(all_opps_df: pd.DataFrame) -> pd.DataFrame:
    """Renderiza el bloque 🧠 Asesor Financiero debajo de los KPIs principales en Ranking Proactivo."""
    st.markdown("### 🧠 Asesor Financiero (Score CFO)")
    st.caption(
        "Ponderación ejecutiva: **ROE 40%** • **ROI 30%** • **Velocidad/Tiempo 30%** "
        "• **Prioridad estricta a veredicto 🟢 GO**."
    )

    if all_opps_df.empty:
        st.info(
            "Carga un expediente PDF/CSV o sincroniza lotes para activar el análisis comparativo del Asesor Financiero."
        )
        return all_opps_df

    cfo_df = compute_cfo_ranking(all_opps_df)
    badge_map = {"GO": "🟢 GO", "REVISAR": "🟡 REVISAR", "NO-GO": "🔴 NO-GO"}

    top1 = cfo_df.iloc[0]
    avg_score = float(cfo_df["score_cfo"].mean())
    avg_roe = float(cfo_df["cfo_roe"].mean())
    avg_roi = float(cfo_df["cfo_roi"].mean())
    avg_cycle = float(cfo_df["cfo_cycle_months"].mean())

    d_score = float(top1["score_cfo"]) - avg_score
    d_roe = float(top1["cfo_roe"]) - avg_roe
    d_roi = float(top1["cfo_roi"]) - avg_roi
    d_cycle = avg_cycle - float(top1["cfo_cycle_months"])  # positivo = más rápido que el promedio

    top1_verd = str(top1["veredicto"])
    winner_cls = {
        "GO": "cfo-winner-go",
        "REVISAR": "cfo-winner-rev",
        "NO-GO": "cfo-winner-nogo",
    }.get(top1_verd, "cfo-winner-rev")

    # Motivos claros frente al promedio del portafolio
    why_bullets: List[str] = []
    if top1_verd == "GO":
        why_bullets.append(
            "<strong>Prioridad GO confirmada:</strong> cumple criterios de viabilidad sin penalización por riesgo técnico o de verificación."
        )
    else:
        why_bullets.append(
            f"<strong>Líder actual sin lotes GO activos:</strong> encabeza el portafolio en estado <strong>{html.escape(top1_verd)}</strong> (se recomienda completar auditoría para llevarlo a GO)."
        )

    if len(cfo_df) > 1:
        why_bullets.append(
            f"<strong>ROE estimado (40%):</strong> {float(top1['cfo_roe']):.1f}% vs. promedio de {avg_roe:.1f}% "
            f"(<strong>{d_roe:+.1f} pp</strong> de eficiencia sobre capital propio)."
        )
        why_bullets.append(
            f"<strong>Net ROI (30%):</strong> {float(top1['cfo_roi']):.1f}% vs. promedio de {avg_roi:.1f}% "
            f"(<strong>{d_roi:+.1f} pp</strong> de margen neto)."
        )
        speed_txt = (
            f"<strong>{abs(d_cycle):.1f} meses más rápido</strong> que el promedio ({avg_cycle:.1f}m)"
            if d_cycle >= 0.05
            else (
                f"<strong>{abs(d_cycle):.1f} meses más lento</strong> que el promedio ({avg_cycle:.1f}m), compensado por su rentabilidad"
                if d_cycle <= -0.05
                else f"en línea con el promedio del portafolio ({avg_cycle:.1f}m)"
            )
        )
        dom1_txt = (
            f"~{float(top1['cfo_dom_eff']):.0f} d (est.)"
            if bool(top1["cfo_dom_is_est"])
            else f"{float(top1['cfo_dom_eff']):.0f} d"
        )
        why_bullets.append(
            f"<strong>Velocidad de capital (30%):</strong> ciclo estimado de {float(top1['cfo_cycle_months']):.1f} meses "
            f"(DOM {dom1_txt}), {speed_txt}."
        )
    else:
        why_bullets.append(
            f"<strong>Desglose de Score:</strong> ROE {float(top1['cfo_roe']):.1f}% ({float(top1['cfo_roe_score']):.0f}/100) • "
            f"ROI {float(top1['cfo_roi']):.1f}% ({float(top1['cfo_roi_score']):.0f}/100) • "
            f"Ciclo {float(top1['cfo_cycle_months']):.1f}m ({float(top1['cfo_speed_score']):.0f}/100)."
        )

    why_html = "".join(f"<li>{b}</li>" for b in why_bullets)
    dom1_short = (
        f"~{float(top1['cfo_dom_eff']):.0f}d"
        if bool(top1["cfo_dom_is_est"])
        else f"{float(top1['cfo_dom_eff']):.0f}d"
    )

    col_w, col_t = st.columns([1.3, 1.0], gap="medium")
    with col_w:
        st.markdown(
            f"""
            <div class="cfo-card {winner_cls}">
                <div class="cfo-kicker">🏆 Oportunidad #1 Recomendada por el CFO</div>
                <div class="cfo-name">{html.escape(str(top1['nombre_lote']))}</div>
                <div>
                    <span class="cfo-score-badge">Score CFO: {float(top1['score_cfo']):.1f} / 100</span>
                    <span class="cfo-meta-pill">{badge_map.get(top1_verd, top1_verd)}</span>
                    <span class="cfo-meta-pill">{html.escape(PAIS_DISPLAY.get(str(top1['pais']), str(top1['pais'])))}</span>
                    <span class="cfo-meta-pill">{html.escape(VERTICAL_DISPLAY.get(str(top1['vertical']), str(top1['vertical'])))}</span>
                </div>
                <div class="cfo-mini-grid">
                    <div class="cfo-mini-box">
                        <div class="cfo-mini-lbl">ROE Est. (40%)</div>
                        <div class="cfo-mini-val">{float(top1['cfo_roe']):.1f}%</div>
                        <div class="cfo-mini-sub">{d_roe:+.1f} pp vs prom</div>
                    </div>
                    <div class="cfo-mini-box">
                        <div class="cfo-mini-lbl">Net ROI (30%)</div>
                        <div class="cfo-mini-val">{float(top1['cfo_roi']):.1f}%</div>
                        <div class="cfo-mini-sub">{d_roi:+.1f} pp vs prom</div>
                    </div>
                    <div class="cfo-mini-box">
                        <div class="cfo-mini-lbl">Ciclo / DOM (30%)</div>
                        <div class="cfo-mini-val">{float(top1['cfo_cycle_months']):.1f} m</div>
                        <div class="cfo-mini-sub">DOM {dom1_short} • prom {avg_cycle:.1f}m</div>
                    </div>
                    <div class="cfo-mini-box">
                        <div class="cfo-mini-lbl">Capital Req.</div>
                        <div class="cfo-mini-val">${float(top1['capital_requerido']):,.0f}</div>
                        <div class="cfo-mini-sub">Score {d_score:+.1f} vs prom</div>
                    </div>
                </div>
                <div style="font-size:0.84rem;font-weight:800;margin-top:0.2rem;">¿Por qué lidera frente al promedio del portafolio ({avg_score:.1f} pts)?</div>
                <ul class="cfo-bullets">{why_html}</ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_t:
        if len(cfo_df) >= 2:
            top2 = cfo_df.iloc[1]
            top2_verd = str(top2["veredicto"])
            gap_score = float(top1["score_cfo"]) - float(top2["score_cfo"])
            gap_roe = float(top1["cfo_roe"]) - float(top2["cfo_roe"])
            gap_roi = float(top1["cfo_roi"]) - float(top2["cfo_roi"])
            gap_cycle = float(top2["cfo_cycle_months"]) - float(top1["cfo_cycle_months"])  # >0 => #1 más rápido
            gap_cap = float(top1["capital_requerido"]) - float(top2["capital_requerido"])  # >0 => #1 pide más capital

            gains: List[str] = []
            sacrifices: List[str] = []

            if top1_verd == "GO" and top2_verd != "GO":
                gains.append(f"certeza operativa con veredicto <strong>GO</strong> (vs. {html.escape(top2_verd)} en #2)")
            if gap_roe >= 0.5:
                gains.append(f"<strong>+{gap_roe:.1f} pp</strong> de ROE estimado")
            elif gap_roe <= -0.5:
                sacrifices.append(f"#2 ofrece <strong>+{abs(gap_roe):.1f} pp</strong> más de ROE")

            if gap_roi >= 0.3:
                gains.append(f"<strong>+{gap_roi:.1f} pp</strong> de Net ROI")
            elif gap_roi <= -0.3:
                sacrifices.append(f"#2 proyecta <strong>+{abs(gap_roi):.1f} pp</strong> más de Net ROI")

            if gap_cycle >= 0.2:
                gains.append(f"rotación <strong>{gap_cycle:.1f} meses más rápida</strong>")
            elif gap_cycle <= -0.2:
                sacrifices.append(f"#2 rota <strong>{abs(gap_cycle):.1f} meses más rápido</strong>")

            if gap_cap > 1000:
                sacrifices.append(f"#2 requiere <strong>${gap_cap:,.0f} menos</strong> de capital inicial")
            elif gap_cap < -1000:
                gains.append(f"<strong>${abs(gap_cap):,.0f} menos</strong> de capital inicial requerido")

            gains_txt = (
                "Con <strong>#1 ganas</strong> " + ", ".join(gains) + "."
                if gains
                else "<strong>#1</strong> mantiene una ventaja equilibrada en el puntaje ponderado CFO."
            )
            tradeoff_txt = (
                "<strong>Trade-off vs. #2:</strong> " + "; ".join(sacrifices) + "."
                if sacrifices
                else "<strong>Dominancia completa:</strong> #1 supera o iguala a #2 en rentabilidad, velocidad y exigencia de capital sin concesiones relevantes."
            )

            st.markdown(
                f"""
                <div class="cfo-card cfo-tradeoff">
                    <div class="cfo-kicker">⚖️ Trade-off Estratégico: #1 vs. Oportunidad #2</div>
                    <div class="cfo-name" style="font-size:1.08rem;">#2: {html.escape(str(top2['nombre_lote']))}</div>
                    <div>
                        <span class="cfo-score-badge" style="background:#4338ca;">Score CFO: {float(top2['score_cfo']):.1f}</span>
                        <span class="cfo-meta-pill">Brecha #1: {gap_score:+.1f} pts</span>
                        <span class="cfo-meta-pill">{badge_map.get(top2_verd, top2_verd)}</span>
                    </div>
                    <table class="cfo-vs-table">
                        <thead>
                            <tr><th>Dimensión</th><th style="text-align:right;">#1 Ganador</th><th style="text-align:right;">#2 Alternativa</th></tr>
                        </thead>
                        <tbody>
                            <tr><td>ROE est. (40%)</td><td class="num">{float(top1['cfo_roe']):.1f}%</td><td class="num">{float(top2['cfo_roe']):.1f}%</td></tr>
                            <tr><td>Net ROI (30%)</td><td class="num">{float(top1['cfo_roi']):.1f}%</td><td class="num">{float(top2['cfo_roi']):.1f}%</td></tr>
                            <tr><td>Ciclo est. (30%)</td><td class="num">{float(top1['cfo_cycle_months']):.1f} m</td><td class="num">{float(top2['cfo_cycle_months']):.1f} m</td></tr>
                            <tr><td>Capital Req.</td><td class="num">${float(top1['capital_requerido']):,.0f}</td><td class="num">${float(top2['capital_requerido']):,.0f}</td></tr>
                        </tbody>
                    </table>
                    <div style="font-size:0.86rem;line-height:1.45;margin-top:0.35rem;">
                        <div>✅ {gains_txt}</div>
                        <div style="margin-top:0.3rem;">🔀 {tradeoff_txt}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="cfo-card cfo-tradeoff">
                    <div class="cfo-kicker">⚖️ Trade-off Estratégico: #1 vs. #2</div>
                    <div class="cfo-name" style="font-size:1.08rem;">Pendiente de segunda oportunidad</div>
                    <div style="font-size:0.88rem;line-height:1.5;margin-top:0.5rem;">
                        Actualmente existe <strong>1 oportunidad</strong> registrada en el portafolio.
                        Sube un segundo expediente PDF/CSV o audita otro lote para activar la comparación directa
                        de <strong>trade-off (ROE, ROI, velocidad y capital)</strong> frente a la Oportunidad #2.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    cfo_act1, cfo_act2 = st.columns([1.3, 2.7])
    with cfo_act1:
        if st.button("🔬 Auditar Oportunidad #1", width="stretch", key="cfo_audit_top1_btn"):
            st.session_state["_pending_audit_load"] = top1.to_dict()
            st.rerun()
    with cfo_act2:
        with st.expander("📊 Ver tabla de Score CFO del portafolio", expanded=False):
            cfo_view = cfo_df[
                [
                    "score_cfo",
                    "veredicto",
                    "nombre_lote",
                    "pais",
                    "vertical",
                    "cfo_roe",
                    "cfo_roi",
                    "cfo_cycle_months",
                    "capital_requerido",
                ]
            ].copy()
            cfo_view["pais"] = cfo_view["pais"].map(lambda p: PAIS_DISPLAY.get(str(p), str(p)))
            cfo_view["vertical"] = cfo_view["vertical"].map(lambda v: VERTICAL_DISPLAY.get(str(v), str(v)))
            cfo_view = cfo_view.rename(
                columns={
                    "score_cfo": "Score CFO",
                    "veredicto": "Veredicto",
                    "nombre_lote": "Oportunidad",
                    "pais": "País",
                    "vertical": "Vertical",
                    "cfo_roe": "ROE Est. (%)",
                    "cfo_roi": "Net ROI (%)",
                    "cfo_cycle_months": "Ciclo (m)",
                    "capital_requerido": "Capital Req. ($)",
                }
            )
            st.dataframe(
                cfo_view.style.format(
                    {
                        "Score CFO": "{:.1f}",
                        "ROE Est. (%)": "{:.1f}%",
                        "Net ROI (%)": "{:.1f}%",
                        "Ciclo (m)": "{:.1f}",
                        "Capital Req. ($)": "${:,.0f}",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

    return cfo_df


# ---------------------------------------------------------------------------
# Pestaña 1: Ranking Proactivo Multi-País & Multi-Vertical (SQLite / Supabase-ready)
# ---------------------------------------------------------------------------
def render_ranking_tab(drive_folder_path: str) -> None:
    st.subheader("🎯 Ranking Proactivo de Oportunidades")

    if "_audit_loaded_banner" in st.session_state:
        st.success(st.session_state.pop("_audit_loaded_banner"))

    if "_cloud_upload_feedback" in st.session_state:
        fb = st.session_state.pop("_cloud_upload_feedback")
        if int(fb.get("count", 0)) > 0:
            preview = ", ".join(fb.get("names", [])[:4])
            extra = f" (+{len(fb['names']) - 4} más)" if len(fb.get("names", [])) > 4 else ""
            st.success(f"☁️ Se cargaron **{fb['count']}** lote(s) hacia Supabase: {preview}{extra}")
        for w in fb.get("warnings", []):
            st.warning(f"⚠️ {w}")

    all_opps_df = list_oportunidades()
    backend_info = get_backend_status()
    backend_icon = "☁️" if backend_info["mode"] == "Supabase" else "🗄️"
    cloud_tag = " • Modo Nube activo" if CLOUD_MODE else ""
    st.caption(
        f"{backend_icon} **Base de datos activa: {backend_info['mode']}**{cloud_tag} — {backend_info['detail']}"
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    total_count = len(all_opps_df)
    go_count = int((all_opps_df["veredicto"] == "GO").sum()) if total_count else 0
    rev_count = int((all_opps_df["veredicto"] == "REVISAR").sum()) if total_count else 0
    nogo_count = int((all_opps_df["veredicto"] == "NO-GO").sum()) if total_count else 0
    paises_activos = int(all_opps_df["pais"].nunique()) if total_count else 0

    m1.metric("Total Oportunidades", f"{total_count}")
    m2.metric("🟢 GO", f"{go_count}")
    m3.metric("🟡 REVISAR", f"{rev_count}")
    m4.metric("🔴 NO-GO", f"{nogo_count}")
    m5.metric("🌍 Países Activos", f"{paises_activos}")

    st.markdown("---")
    cfo_scored_df = render_cfo_advisor(all_opps_df)
    st.markdown("---")

    # Filtros: País, Vertical (todas las verticales siempre visibles) y Veredicto
    f1, f2, f3 = st.columns([1.0, 1.5, 1.0])
    with f1:
        sel_paises = st.multiselect(
            "🌍 País",
            options=PAISES_VALIDOS,
            default=PAISES_VALIDOS,
            format_func=lambda p: PAIS_DISPLAY.get(p, p),
            key="rank_filter_pais",
        )
    with f2:
        sel_verticales = st.multiselect(
            "🏢 Vertical",
            options=VERTICALES_OPCIONES,
            default=VERTICALES_OPCIONES,
            format_func=lambda v: VERTICAL_DISPLAY.get(v, v),
            key="rank_filter_vertical",
        )
    with f3:
        sel_veredictos = st.multiselect(
            "🚦 Veredicto",
            options=VEREDICTOS_VALIDOS,
            default=["GO", "REVISAR"],
            key="rank_filter_veredicto",
        )

    sort_col, btn_col = st.columns([2.8, 1.2])
    with sort_col:
        spark_sort = st.radio(
            "Ordenamiento SPARK",
            options=[
                "🏆 Mayor Rentabilidad",
                "⚡ Menor Inversión Requerida",
                "⏳ Mayor Tiempo en Mercado (DOM)",
            ],
            index=0,
            horizontal=True,
            key="rank_spark_sort",
        )
    with btn_col:
        st.markdown("<div style='height: 1.4rem;'></div>", unsafe_allow_html=True)
        if CLOUD_MODE:
            if st.button(
                "📤 Subir expediente PDF/CSV",
                type="primary",
                width="stretch",
                key="rank_cloud_upload_btn",
            ):
                st.session_state["_show_cloud_upload_rank"] = not st.session_state.get(
                    "_show_cloud_upload_rank", False
                )
        else:
            if st.button("🔄 Sincronizar ahora", width="stretch", key="rank_quick_sync_btn"):
                migrate_pipeline_csv_if_needed()
                res = sync_expedientes(drive_folder_path)
                st.session_state["_last_sync_summary"] = res
                st.rerun()

    if CLOUD_MODE and st.session_state.get("_show_cloud_upload_rank", False):
        render_cloud_upload_panel("rank")

    ranked_df = list_oportunidades(
        paises=sel_paises,
        verticales=sel_verticales,
        veredictos=sel_veredictos,
        sort_mode=spark_sort,
    )

    if ranked_df.empty:
        empty_hint = (
            "Haz clic en **📤 Subir expediente PDF/CSV** para cargar nuevos lotes hacia Supabase o ajusta los filtros."
            if CLOUD_MODE
            else "Ajusta los filtros (por ejemplo, incluye `NO-GO`) o haz clic en **🔄 Sincronizar Expedientes**."
        )
        st.info(f"No hay oportunidades que coincidan con los filtros seleccionados. {empty_hint}")
        return

    score_map: Dict[object, float] = {}
    if not cfo_scored_df.empty and "score_cfo" in cfo_scored_df.columns:
        score_map = dict(zip(cfo_scored_df["id"], cfo_scored_df["score_cfo"]))

    badge_map = {"GO": "🟢 GO", "REVISAR": "🟡 REVISAR", "NO-GO": "🔴 NO-GO"}
    display_rank = ranked_df.copy()
    display_rank["Veredicto"] = display_rank["veredicto"].map(lambda v: badge_map.get(str(v), str(v)))
    display_rank["score_cfo"] = display_rank["id"].map(score_map)
    display_rank = display_rank[
        [
            "id",
            "Veredicto",
            "score_cfo",
            "nombre_lote",
            "pais",
            "vertical",
            "modelo_financiero",
            "asking_price",
            "capital_requerido",
            "rentabilidad_principal",
            "dom",
            "valor_residual",
            "precio_techo",
            "fecha_ingesta",
        ]
    ].rename(
        columns={
            "id": "ID",
            "score_cfo": "Score CFO",
            "nombre_lote": "Oportunidad / Lote",
            "pais": "País",
            "vertical": "Vertical",
            "modelo_financiero": "Modelo",
            "asking_price": "Asking ($)",
            "capital_requerido": "Capital Req. ($)",
            "rentabilidad_principal": "Rentab. (%)",
            "dom": "DOM (d)",
            "valor_residual": "Valor Residual ($)",
            "precio_techo": "Precio Techo ($)",
            "fecha_ingesta": "Ingesta",
        }
    )

    st.dataframe(
        display_rank.style.format(
            {
                "Score CFO": "{:.1f}",
                "Asking ($)": "${:,.0f}",
                "Capital Req. ($)": "${:,.0f}",
                "Rentab. (%)": "{:.1f}%",
                "DOM (d)": "{:.0f}",
                "Valor Residual ($)": "${:,.0f}",
                "Precio Techo ($)": "${:,.0f}",
            },
            na_rep="—",
        ),
        width="stretch",
        hide_index=True,
    )

    st.markdown("---")
    st.subheader("🔎 Ficha Rápida y Envío a Auditoría Profunda")

    opp_records = ranked_df.to_dict("records")
    opp_labels = [
        f"#{r['id']} | {badge_map.get(str(r['veredicto']), r['veredicto'])} | {r['nombre_lote']} ({r['pais']} • {r['vertical']})"
        for r in opp_records
    ]
    sel_idx = st.selectbox(
        "Selecciona un lote del ranking",
        options=list(range(len(opp_records))),
        format_func=lambda i: opp_labels[i],
        key="rank_selected_opp_idx",
    )
    sel_opp = opp_records[sel_idx]

    c_info, c_act = st.columns([2.6, 1.0])
    with c_info:
        st.markdown(
            f"**{sel_opp['nombre_lote']}** &nbsp;•&nbsp; `{sel_opp['pais']}` &nbsp;•&nbsp; "
            f"`{sel_opp['vertical']}` &nbsp;•&nbsp; {badge_map.get(str(sel_opp['veredicto']), sel_opp['veredicto'])}"
        )
        s1, s2, s3, s4, s5 = st.columns(5)
        s1.metric("Asking Price", f"${float(sel_opp['asking_price']):,.0f}")
        s2.metric("Capital Requerido", f"${float(sel_opp['capital_requerido']):,.0f}")
        s3.metric("Rentabilidad", f"{float(sel_opp['rentabilidad_principal']):.1f}%")
        s4.metric("Precio Techo", f"${float(sel_opp['precio_techo']):,.0f}")
        s5.metric("DOM", f"{float(sel_opp['dom']):.0f} d")
        st.caption(f"📁 Expediente: `{sel_opp['ruta_expediente'] or 'Registro manual / pipeline'}`")
        if sel_opp.get("notas_agente"):
            st.info(f"🤖 **Notas del Agente:** {sel_opp['notas_agente']}")

    with c_act:
        st.markdown("<div style='height: 1.6rem;'></div>", unsafe_allow_html=True)
        if st.button("🔬 Enviar a Auditoría Profunda", width="stretch", type="primary", key="send_to_audit_btn"):
            st.session_state["_pending_audit_load"] = sel_opp
            st.rerun()
        st.caption("Carga los parámetros y expediente de este lote en la Pestaña 2.")


# ---------------------------------------------------------------------------
# Barra Lateral: Agente Proactivo, Datos, Finanzas, Tiempo/Fases y Gobernanza BIM
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🏗️ Terravision")
    st.caption("Agente Proactivo Multi-País • Build-to-Sell & Multi-Vertical")
    st.divider()

    st.markdown("### 🤖 Agente Proactivo (Supabase / SQLite)")
    sb_status = get_backend_status()
    sb_icon = "☁️" if sb_status["mode"] == "Supabase" else "🗄️"

    if CLOUD_MODE:
        drive_folder_path = ""
        st.caption(f"☁️ **Modo Nube** • Backend: **{sb_status['mode']}**")
        if st.button(
            "📤 Subir expediente PDF/CSV",
            type="primary",
            width="stretch",
            key="sidebar_cloud_upload_btn",
        ):
            st.session_state["_show_cloud_upload_sidebar"] = not st.session_state.get(
                "_show_cloud_upload_sidebar", False
            )
        if st.session_state.get("_show_cloud_upload_sidebar", False):
            render_cloud_upload_panel("sidebar")

        if st.button("🔄 Refrescar desde Supabase", width="stretch", key="sidebar_cloud_refresh_btn"):
            migrated_n = migrate_pipeline_csv_if_needed()
            sync_res = sync_expedientes("")
            sync_res["migrated"] = migrated_n
            st.session_state["_last_sync_summary"] = sync_res
            st.rerun()
    else:
        drive_folder_path = st.text_input(
            "📁 Carpeta sincronizada Google Drive",
            value=DEFAULT_DRIVE_DIR,
            key="drive_sync_folder_input",
            help="Ruta local sincronizada de Drive que se escanea junto con `/data` buscando nuevos PDFs, CSVs o JSONs.",
        )
        if st.button("🔄 Sincronizar Expedientes", width="stretch", key="sidebar_sync_btn"):
            migrated_n = migrate_pipeline_csv_if_needed()
            sync_res = sync_expedientes(drive_folder_path)
            sync_res["migrated"] = migrated_n
            st.session_state["_last_sync_summary"] = sync_res
            st.rerun()

    last_sync = st.session_state.get("_last_sync_summary")
    if isinstance(last_sync, dict):
        mig_n = int(last_sync.get("migrated_sqlite", 0))
        mig_txt = f" | Migrados SQLite→Nube: **{mig_n}**" if mig_n > 0 else ""
        st.caption(
            f"{sb_icon} Backend: **{sb_status['mode']}** • Nuevos: **{last_sync.get('added', 0)}** | "
            f"Omitidos: {last_sync.get('skipped', 0)}{mig_txt}"
        )
        visible_warnings = [
            w
            for w in last_sync.get("warnings", [])
            if not (CLOUD_MODE and "carpeta no accesible" in str(w).lower())
        ]
        for w in visible_warnings[:2]:
            st.caption(f"⚠️ {w}")
    elif not CLOUD_MODE:
        st.caption(f"{sb_icon} Backend: **{sb_status['mode']}**")
    st.divider()

    st.markdown("### 📂 Fuente de Datos (Auditoría)")
    active_audit_opp = st.session_state.get("_active_audit_opp")
    override_exp_path = (
        str(active_audit_opp.get("ruta_expediente"))
        if isinstance(active_audit_opp, dict) and active_audit_opp.get("ruta_expediente")
        else None
    )

    uploaded_udo = st.file_uploader(
        "PDF / Texto de Normativa UDO o Ficha del Predio",
        type=["pdf", "txt", "md"],
        help="Si no subes un archivo, se carga automáticamente el expediente seleccionado o `/data`.",
    )
    uploaded_csv = st.file_uploader(
        "CSV de Comparables Vendidos (últimos 90 días)",
        type=["csv"],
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
        help="Compara Obra Nueva vs. Obra Nueva filtrando comparables por año de construcción (`year_built`).",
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
        help="Filtra direcciones con #, Unit, Apt o Suite (sin distinguir mayúsculas) antes de calcular ARV y $/sqft.",
    )
    st.divider()

    st.markdown("### ⚙️ Parámetros del Proyecto (USD)")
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
            "Vertical",
            options=VERTICALES_OPCIONES,
            index=0,
            format_func=lambda v: VERTICAL_DISPLAY.get(v, v),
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
    )
    hard_cost_per_sqft = st.number_input(
        "Hard Cost por sqft ($/sqft)",
        min_value=50.0,
        max_value=500.0,
        value=132.0,
        step=5.0,
        format="%.2f",
    )

    st.divider()
    st.markdown("### 🌐 Actualizar Mercado (RentCast API)")
    rc_usage = load_rentcast_usage()
    rc_used = int(rc_usage["count"])
    rc_limit = int(rc_usage["limit"])
    rc_blocked = rc_used >= rc_limit

    st.caption(f"🛡️ **Cuota RentCast usada este mes: {rc_used} / {rc_limit}**")
    if rc_blocked:
        st.error(f"Límite mensual alcanzado ({rc_used}/{rc_limit}). Botón bloqueado para evitar cobros por excedente.")

    default_rc_key = _load_env_secret("RENTCAST_API_KEY")
    rc_api_key = st.text_input(
        "RentCast API Key",
        value=default_rc_key,
        type="password",
        key="rentcast_api_key_input",
        help="Se lee automáticamente desde .env o variable RENTCAST_API_KEY si existe.",
    )
    rc_address = st.text_input(
        "Dirección del lote",
        value="10336 Lakeshore Dr, Lancaster, SC 29720",
        key="rentcast_address_input",
    )
    st.caption(f"📐 Área objetivo (sqft_buildable): **{sqft_buildable:,.0f} sqft**")
    rc_c1, rc_c2 = st.columns(2)
    with rc_c1:
        rc_beds = st.number_input(
            "Habitaciones",
            min_value=1,
            max_value=12,
            value=4,
            step=1,
            key="rentcast_beds_input",
        )
    with rc_c2:
        rc_baths = st.number_input(
            "Baños",
            min_value=1.0,
            max_value=10.0,
            value=3.5,
            step=0.5,
            format="%.1f",
            key="rentcast_baths_input",
        )

    if st.button(
        "🔄 Consultar Comparables en Vivo",
        disabled=rc_blocked,
        width="stretch",
        key="rentcast_fetch_btn",
        help="Solo consume 1 llamada al hacer clic manual. Guarda caché local en /data/comparables_rentcast.csv.",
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
    st.divider()

    st.markdown("### ⏱️ Tiempo de Construcción y Fases")
    use_phase_breakdown = st.checkbox(
        "Calcular desde desglose de fases",
        value=False,
        help="Activa esta opción para definir Permisos/Diseño, Obra Gris y Acabados/Cierre por separado.",
    )
    if use_phase_breakdown:
        phase_permits_design = st.number_input(
            "Permisos / Diseño (meses)",
            min_value=0.0,
            max_value=18.0,
            value=1.5,
            step=0.5,
            format="%.1f",
        )
        phase_shell = st.number_input(
            "Obra Gris (meses)",
            min_value=0.5,
            max_value=24.0,
            value=3.0,
            step=0.5,
            format="%.1f",
        )
        phase_finishes = st.number_input(
            "Acabados / Cierre (meses)",
            min_value=0.5,
            max_value=18.0,
            value=2.5,
            step=0.5,
            format="%.1f",
        )
        construction_months = phase_permits_design + phase_shell + phase_finishes
        st.info(f"Tiempo total de construcción: **{construction_months:.1f} meses**")
    else:
        construction_months = st.number_input(
            "Tiempo estimado de construcción (meses)",
            min_value=1.0,
            max_value=36.0,
            value=7.0,
            step=0.5,
            format="%.1f",
            key="construction_months_input",
            help="Base estándar: 7 meses. El costo financiero se ajusta proporcionalmente si la obra se alarga o acorta.",
        )
        phase_permits_design = round(construction_months * (1.5 / 7.0), 1)
        phase_shell = round(construction_months * (3.0 / 7.0), 1)
        phase_finishes = round(max(construction_months - phase_permits_design - phase_shell, 0.0), 1)

    st.markdown("### 🏦 Modelo de Financiamiento")
    financing_model = st.radio(
        "Esquema financiero",
        options=["Preventa / CP Loan (Asset-Light)", "Spec Build Tradicional"],
        index=0,
        key="financing_model_mode",
        help="Preventa / CP Loan (default) fija Financing en 0% (crédito a nombre del comprador). Spec Build usa deuda promotora + costos estándar.",
    )
    is_cp_loan = financing_model == "Preventa / CP Loan (Asset-Light)"

    st.markdown("### 📉 Costos y Umbrales")
    site_work_costs = st.number_input(
        "Site Work / Impact Fees / Séptico (USD)",
        min_value=0.0,
        max_value=500_000.0,
        value=15_000.0,
        step=1_000.0,
        format="%.0f",
        key="site_work_costs_input",
        help="Rubro independiente para preparación de terreno, acometidas, impact fees municipales o sistema séptico.",
    )
    if is_cp_loan:
        financing_pct = 0.0
        soft_costs_pct = 0.0
        st.info("Financing Costs: **0.0%** (CP Loan a cargo del comprador final).")
        closing_sales_pct = st.number_input(
            "Soft Costs / Cierre del desarrollador (% del ARV)",
            min_value=0.0,
            max_value=30.0,
            value=8.0,
            step=0.5,
            format="%.1f",
            key="cp_dev_soft_closing_pct",
            help="Agrupa permisos, licencias, estudios y cierre comercial del desarrollador bajo Preventa / CP Loan.",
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
            help="Se escala automáticamente con `construction_months` (tasa efectiva = base × meses / 7).",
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
    min_net_roi_pct = st.number_input(
        "Net ROI mínimo requerido (%)",
        min_value=0.0,
        max_value=60.0,
        value=18.0,
        step=1.0,
        format="%.1f",
    )
    max_dom = st.number_input(
        "DOM máximo permitido (días)",
        min_value=5,
        max_value=365,
        value=60,
        step=5,
    )
    fallback_active_listings = st.number_input(
        "Inventario activo de respaldo (si CSV no trae Active)",
        min_value=0,
        max_value=500,
        value=6,
        step=1,
        help="Se usa únicamente para calcular MSI cuando el CSV cargado no incluye filas Active ni columna active_inventory.",
    )

    st.divider()
    st.markdown("### 📐 Gobernanza BIM (ISO 19650 / 4D-5D)")
    lod_target = st.selectbox(
        "LOD objetivo contractual",
        options=["LOD 200", "LOD 300", "LOD 350", "LOD 350/400", "LOD 400", "LOD 500"],
        index=3,
        key="bim_lod_target",
    )
    spi = st.number_input(
        "SPI — Cumplimiento cronograma 4D",
        min_value=0.50,
        max_value=1.50,
        value=1.00,
        step=0.01,
        format="%.2f",
        key="bim_spi",
        help="Schedule Performance Index (4D). Alerta si < 0.95; crítico si < 0.90; NO-GO si < 0.85.",
    )
    cpi = st.number_input(
        "CPI — Control presupuestal 5D",
        min_value=0.50,
        max_value=1.50,
        value=1.00,
        step=0.01,
        format="%.2f",
        key="bim_cpi",
        help="Cost Performance Index (5D). Alerta si < 0.95; crítico si < 0.90; NO-GO si < 0.85.",
    )
    clash_resolved_pct = st.slider(
        "Clash Detection resuelto (%)",
        min_value=0,
        max_value=100,
        value=100,
        step=1,
        key="bim_clash_pct",
    )
    visual_360_weekly = st.radio(
        "Seguimiento visual de obra 360° semanal",
        options=["Sí", "No"],
        index=0,
        horizontal=True,
        key="bim_visual_360",
    )


# ---------------------------------------------------------------------------
# Procesamiento de UDO, Mercado, Finanzas y Gobernanza BIM
# ---------------------------------------------------------------------------
udo_analysis = analyze_udo_for_checklist(udo_text)

# Leer filas desmarcadas manualmente en st.data_editor (sin gastar llamadas de API)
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
    sqft_buildable,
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

# Encabezado principal
st.markdown(
    "<div class='section-tag'>AGENTE PROACTIVO MULTI-PAÍS &amp; MULTI-VERTICAL • ISO 19650 / 4D-5D • SQLITE → SUPABASE READY</div>",
    unsafe_allow_html=True,
)
st.title("Terravision — Agente Proactivo de Inversiones")

tab_ranking, tab_audit = st.tabs(["🎯 Ranking Proactivo", "🔬 Auditoría Profunda"])

with tab_ranking:
    render_ranking_tab(drive_folder_path)

with tab_audit:
    if isinstance(active_audit_opp, dict):
        b_col1, b_col2 = st.columns([3.5, 1.0])
        with b_col1:
            st.info(
                f"🔬 **Auditando expediente desde Ranking:** `{active_audit_opp.get('nombre_lote')}` "
                f"({active_audit_opp.get('pais')} • {active_audit_opp.get('vertical')})"
            )
        with b_col2:
            if st.button("↩️ Expediente default /data", width="stretch", key="reset_active_audit_btn"):
                st.session_state.pop("_active_audit_opp", None)
                st.rerun()

    # Fecha del comparable más reciente + alerta de antigüedad (> 30 días)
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
                f"tiene **{latest_comp_age} días** de antigüedad (> 30 días respecto a hoy `{dt.date.today().isoformat()}`). "
                "Se recomienda descargar comparables recientes de Redfin/MLS antes de presentar oferta."
            )
    else:
        st.caption(f"📅 **Fecha del comparable más reciente:** No disponible en el CSV cargado{redfin_tag}")

    # Contenedores superiores para Semáforo, fila principal de tarjetas KPI y barra de acciones
    verdict_container = st.container()
    kpi_container = st.container()
    actions_container = st.container()

    st.markdown("---")

    # ---------------------------------------------------------------------------
    # Dos columnas inferiores: Checklist + BIM (izq) | Finanzas + Comps (der)
    # ---------------------------------------------------------------------------
    col_left, col_right = st.columns([1.0, 1.35], gap="large")

    with col_left:
        st.subheader("🛡️ Checklist Técnico Eliminatorio")
        st.caption(
            "Cualquier criterio marcado en **Falla** dispara un veredicto **NO-GO automático**. "
            "Las evidencias se extraen automáticamente del PDF/texto UDO cargado."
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
                f"<div class='evidence-box'><strong>Evidencia UDO ({udo_source_name}):</strong> {analysis['evidence']}</div>",
                unsafe_allow_html=True,
            )

        with st.expander(f"📄 Ver texto extraído del documento UDO ({udo_source_name})", expanded=False):
            if udo_text.strip():
                st.text_area(
                    "Contenido UDO",
                    value=udo_text,
                    height=240,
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
            "SPI (4D Cronograma)",
            f"{bim['spi']:.2f}",
            delta="OK" if bim["spi"] >= 0.95 else ("Alerta" if bim["spi"] >= 0.90 else "Crítico"),
            delta_color="normal" if bim["spi"] >= 0.95 else "inverse",
        )
        b2.metric(
            "CPI (5D Presupuesto)",
            f"{bim['cpi']:.2f}",
            delta="OK" if bim["cpi"] >= 0.95 else ("Alerta" if bim["cpi"] >= 0.90 else "Crítico"),
            delta_color="normal" if bim["cpi"] >= 0.95 else "inverse",
        )
        b3.metric(
            "Seguimiento 360°",
            str(bim["visual_360_weekly"]),
            delta="Semanal activo" if bim["visual_360_weekly"] == "Sí" else "Sin captura 360°",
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
        m3.metric(
            "Valor Residual del Suelo",
            f"${fin['residual_land_value']:,.0f}",
            delta=f"{fin['land_spread']:+,.0f} vs Asking",
        )

        c1, c2, c3 = st.columns(3)
        c1.metric(
            "Tiempo de Construcción",
            f"{fin['construction_months']:.1f} meses",
            delta=f"Fases: {phase_permits_design:.1f}m / {phase_shell:.1f}m / {phase_finishes:.1f}m",
            delta_color="off",
        )
        c2.metric(
            "Ciclo Total de Capital",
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

        # -----------------------------------------------------------------------
        # Simulador de Estrés y Plan B (4 escenarios simultáneos + Precio Techo)
        # -----------------------------------------------------------------------
        st.markdown("---")
        st.subheader("🧪 Simulador de Estrés y Plan B")
        st.caption(
            f"Sensibilidad simultánea bajo **{financing_model}** (incluyendo Site Work ${site_work_costs:,.0f}) "
            "manteniendo Checklist Técnico, liquidez y gobernanza BIM actuales."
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
                f"Para sostener Net ROI ≥ {target_roi_floor:.0f}% en este escenario, debes negociar un descuento mínimo de "
                f"<strong>${abs(diff_vs_asking):,.0f} ({discount_pct:.1f}%)</strong> sobre el Asking Price actual (${asking_price:,.0f})."
            )

        st.markdown(
            f"""
            <div class="{box_cls}">
                <div class="ceiling-title">🎯 Precio Techo de Oferta — {selected_stress_sc} (Net ROI ≥ {target_roi_floor:.0f}%)</div>
                <div class="ceiling-price">${max(ceiling_val, 0.0):,.0f} USD</div>
                <div class="ceiling-detail">{action_note}</div>
            </div>
            """,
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
                delta=str(market["active_source"]) if market["active_source"] == "CSV (columna msi)" else f"{market['active_count']} activos ({market['active_source']})",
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


    # ---------------------------------------------------------------------------
    # Render final del Semáforo Superior y Fila de 5 Tarjetas KPI
    # ---------------------------------------------------------------------------
    verdict, css_class, reasons = evaluate_verdict(
        checklist_states=checklist_states,
        market=market,
        fin=fin,
        bim=bim,
        min_net_roi_pct=float(min_net_roi_pct),
        max_dom=int(max_dom),
    )

    verdict_icons = {
        "GO": "🟢",
        "PRECAUCIÓN": "🟡",
        "NO-GO": "🔴",
    }
    verdict_subtitles = {
        "GO": "Oportunidad viable bajo criterios técnicos, financieros, de liquidez y gobernanza BIM (ISO 19650).",
        "PRECAUCIÓN": "Sin bloqueos eliminatorios absolutos, pero presenta alertas en precio, plazo, mercado o control BIM 4D/5D.",
        "NO-GO": "Descartar lote o reestructurar completamente: incumple criterio técnico eliminatorio, umbral financiero o desviación BIM crítica.",
    }

    with verdict_container:
        reasons_html = "".join(f"<li>{r}</li>" for r in reasons)
        st.markdown(
            f"""
            <div class="verdict-banner {css_class}">
                <div class="verdict-title">{verdict_icons[verdict]} VEREDICTO: {verdict}</div>
                <div class="verdict-subtitle">{verdict_subtitles[verdict]}</div>
                <ul class="verdict-reasons">{reasons_html}</ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with kpi_container:
        k1, k2, k3, k4, k5 = st.columns(5)

        # Tarjeta 1: ARV
        with k1:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">ARV Estimado</div>
                    <div class="kpi-value">${fin['arv']:,.0f}</div>
                    <div class="kpi-delta-neutral">{sqft_buildable:,.0f} sqft × ${market['avg_price_per_sqft']:,.2f}/sqft</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Tarjeta 2: Net ROI + ROI Anualizado
        roi_diff = fin["net_roi_pct"] - min_net_roi_pct
        roi_cls = "kpi-delta-pos" if roi_diff >= 0 else ("kpi-delta-warn" if roi_diff >= -5 else "kpi-delta-neg")
        with k2:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Net ROI / Anualizado</div>
                    <div class="kpi-value">{fin['net_roi_pct']:.1f}%</div>
                    <div class="kpi-subvalue">Anualizado: {fin['annualized_roi_pct']:.1f}%</div>
                    <div class="{roi_cls}">{roi_diff:+.1f} pp vs mín ({min_net_roi_pct:.1f}%)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Tarjeta 3: Valor Residual vs Asking Price
        spread = fin["land_spread"]
        spread_cls = "kpi-delta-pos" if spread >= 0 else "kpi-delta-neg"
        spread_label = f"Margen +${spread:,.0f}" if spread >= 0 else f"Sobreprecio ${abs(spread):,.0f}"
        with k3:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Valor Residual vs. Asking</div>
                    <div class="kpi-value">${fin['residual_land_value']:,.0f}</div>
                    <div class="{spread_cls}">Asking ${asking_price:,.0f} • {spread_label}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Tarjeta 4: Ciclo de Capital & DOM
        avg_dom_val = float(market["avg_dom"])
        dom_diff = avg_dom_val - max_dom
        dom_cls = "kpi-delta-pos" if dom_diff <= 0 else ("kpi-delta-warn" if avg_dom_val <= max_dom * 1.5 else "kpi-delta-neg")
        with k4:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Ciclo Capital &amp; DOM</div>
                    <div class="kpi-value">{fin['capital_cycle_months']:.1f} meses</div>
                    <div class="kpi-subvalue">DOM: {avg_dom_val:.1f} d (máx {max_dom} d)</div>
                    <div class="{dom_cls}">Obra {fin['construction_months']:.1f}m • MSI {market['msi']:.1f}m • S/L {market['sale_to_list_pct']:.1f}%</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Tarjeta 5: Salud BIM (4D/5D)
        with k5:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Salud BIM (4D/5D)</div>
                    <div class="kpi-value">{bim['status']}</div>
                    <div class="kpi-subvalue">{bim['lod_target']} • 360°: {bim['visual_360_weekly']}</div>
                    <div class="{bim['kpi_delta_cls']}">SPI {bim['spi']:.2f} • CPI {bim['cpi']:.2f} • Clash {bim['clash_resolved_pct']:.0f}%</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ---------------------------------------------------------------------------
    # Barra de Acciones: Guardar en Pipeline + Exportar Ficha Ejecutiva (.md / .html)
    # ---------------------------------------------------------------------------
    lot_label_clean = (rc_address.strip() if rc_address.strip() else udo_source_name)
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
            if st.button("💾 Guardar lote en Pipeline", width="stretch", key="save_pipeline_btn"):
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
                            f"Auditado en Pestaña 2 • ARV ${fin['arv']:,.0f} • Site Work ${site_work_costs:,.0f} • "
                            f"ROI Anual {fin['annualized_roi_pct']:.1f}% • BIM {bim['status']}."
                        ),
                    }
                )
                st.session_state["_pipeline_saved_msg"] = (
                    f"Lote '{lot_label_clean}' guardado en /data/pipeline_lotes.csv y en /data/terravision.db."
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
                help="Abre el archivo en tu navegador y usa el botón Imprimir / Guardar como PDF.",
            )
        if "_pipeline_saved_msg" in st.session_state:
            st.success(st.session_state.pop("_pipeline_saved_msg"))


    # ---------------------------------------------------------------------------
    # Sección Inferior: Pipeline / Comparador de Lotes Evaluados
    # ---------------------------------------------------------------------------
    st.markdown("---")
    st.subheader("📂 Pipeline de Lotes Evaluados")

    pipeline_df = load_pipeline_df()
    if pipeline_df.empty:
        st.info(
            "Aún no has guardado lotes en el pipeline. Haz clic en **💾 Guardar lote en Pipeline** "
            "para comparar múltiples oportunidades ordenadas por Net ROI."
        )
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
