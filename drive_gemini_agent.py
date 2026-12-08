"""
drive_gemini_agent.py — Agente autónomo de Terravision que conecta Google Drive
(TERRAVISION-INBOX) con Gemini API (google-genai) y Supabase.

Flujo:
1. Autentica en Google Drive API v3 con `st.secrets["gcp_service_account"]` (o env fallback).
2. Lista archivos soportados (PDF, CSV, Google Docs) en la carpeta `1gVv2lzK-ipMBoBOQyckGg2aB5hVBEtwM`.
3. Evita duplicados verificando el nombre de archivo contra Supabase antes de llamar a Gemini.
4. Usa Gemini (`st.secrets["GEMINI_API_KEY"]`) para extraer datos financieros estructurados:
   nombre, país, tipo de proyecto, capital necesario, ROI, ROE y tiempo estimado.
5. Calcula el Score CFO (ROE 40% · ROI 30% · Velocidad 30% · prioridad GO) y veredicto (GO / REVISAR / NO-GO).
6. Guarda cada oportunidad nueva directamente en Supabase vía `db_store.upsert_oportunidad`.
"""

from __future__ import annotations

import datetime as dt
import io
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from db_store import (
    get_backend_status,
    get_config_secret,
    get_existing_rutas,
    infer_pais_from_text,
    infer_vertical_from_text,
    init_db,
    normalize_pais,
    normalize_veredicto,
    normalize_vertical,
    upsert_oportunidad,
)

DRIVE_FOLDER_ID = "1gVv2lzK-ipMBoBOQyckGg2aB5hVBEtwM".strip()
DRIVE_INBOX_FOLDER_ID = DRIVE_FOLDER_ID
DRIVE_SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]
GEMINI_MODELS = ("gemini-2.5-flash", "gemini-2.0-flash")
MAX_PDF_INLINE_BYTES = 15 * 1024 * 1024  # 15 MB para envío binario directo a Gemini
MAX_TEXT_CHARS = 30_000

GOOGLE_DOC_MIME = "application/vnd.google-apps.document"
PDF_MIME = "application/pdf"
CSV_MIMES = {"text/csv", "application/csv", "application/vnd.ms-excel"}

VERTICAL_CYCLE_MONTHS = {
    "Build-to-Sell": 7.0,
    "Section 8 / Fourplex": 9.0,
    "Industrial / Logística": 12.0,
    "Centros de Datos (Data Centers)": 18.0,
    "Build-to-Suit": 10.0,
    "Desarrollo POT": 14.0,
    "Rehabilitacion / Cambio de Uso EU": 10.0,
}


# ---------------------------------------------------------------------------
# Carga segura de credenciales (Streamlit Secrets + fallback .env / os.getenv)
# ---------------------------------------------------------------------------
def _to_plain_dict(obj: Any) -> Any:
    if isinstance(obj, dict) or hasattr(obj, "items"):
        return {str(k): _to_plain_dict(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_plain_dict(x) for x in obj]
    return obj


def _normalize_sa_dict(info: Dict[str, Any]) -> Dict[str, Any]:
    cleaned = dict(info)
    pk = cleaned.get("private_key")
    if isinstance(pk, str) and "\\n" in pk:
        cleaned["private_key"] = pk.replace("\\n", "\n")
    return cleaned


def load_gcp_service_account_info() -> Optional[Dict[str, Any]]:
    """Lee las credenciales de Service Account desde `st.secrets['gcp_service_account']` o entorno."""
    try:
        import streamlit as st  # type: ignore

        if "gcp_service_account" in st.secrets:
            raw = st.secrets["gcp_service_account"]
            if isinstance(raw, str):
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    return _normalize_sa_dict(parsed)
            else:
                converted = _to_plain_dict(raw)
                if isinstance(converted, dict) and converted.get("client_email"):
                    return _normalize_sa_dict(converted)
    except Exception:
        pass

    env_raw = get_config_secret("GCP_SERVICE_ACCOUNT", "").strip()
    if env_raw:
        try:
            if env_raw.startswith("{"):
                parsed = json.loads(env_raw)
                if isinstance(parsed, dict):
                    return _normalize_sa_dict(parsed)
            else:
                p = Path(env_raw)
                if p.exists() and p.is_file():
                    parsed = json.loads(p.read_text(encoding="utf-8"))
                    if isinstance(parsed, dict):
                        return _normalize_sa_dict(parsed)
        except Exception:
            pass

    return None


def load_gemini_api_key() -> str:
    """Lee `GEMINI_API_KEY` priorizando `st.secrets['GEMINI_API_KEY']` y luego `.env` / entorno."""
    try:
        import streamlit as st  # type: ignore

        if "GEMINI_API_KEY" in st.secrets:
            val = str(st.secrets["GEMINI_API_KEY"]).strip()
            if val:
                return val
    except Exception:
        pass

    val = get_config_secret("GEMINI_API_KEY", "").strip()
    if val:
        return val
    return os.getenv("GEMINI_API_KEY", "").strip()


# ---------------------------------------------------------------------------
# Deduplicación estricta por nombre de archivo en Supabase
# ---------------------------------------------------------------------------
def _canonical_filename(ruta_expediente: str) -> str:
    """Extrae el nombre de archivo base (en minúsculas) desde cualquier formato de `ruta_expediente`."""
    raw = str(ruta_expediente or "").strip()
    if not raw:
        return ""
    if "::" in raw:
        parts = raw.split("::")
        if len(parts) >= 2 and parts[0].strip().lower() in ("gdrive_inbox", "cloud_upload"):
            return Path(parts[1].strip()).name.strip().lower()
    # Normalizar separadores Windows/POSIX
    norm = raw.replace("\\", "/")
    return norm.rsplit("/", 1)[-1].strip().lower()


def get_existing_filenames() -> Tuple[Set[str], str]:
    """Devuelve `(conjunto_de_nombres_de_archivo_en_minúsculas, backend)` leyendo Supabase primero."""
    existing_rutas, backend = get_existing_rutas()
    names: Set[str] = set()
    for ruta in existing_rutas:
        cname = _canonical_filename(str(ruta))
        if cname:
            names.add(cname)
        # También guardar la ruta exacta normalizada para cobertura total
        clean_r = str(ruta).strip().lower()
        if clean_r:
            names.add(clean_r)
    return names, backend


def _is_file_already_ingested(file_name: str, existing_names: Set[str]) -> bool:
    clean = file_name.strip().lower()
    if not clean:
        return False
    if clean in existing_names:
        return True
    if f"gdrive_inbox::{clean}" in existing_names:
        return True
    return False


# ---------------------------------------------------------------------------
# Google Drive API v3: listado y descarga de PDF, CSV y Google Docs
# ---------------------------------------------------------------------------
def _is_supported_drive_file(file_meta: Dict[str, Any]) -> bool:
    mime = str(file_meta.get("mimeType") or "").lower().strip()
    name = str(file_meta.get("name") or "").lower().strip()
    if mime == GOOGLE_DOC_MIME:
        return True
    if mime == PDF_MIME or name.endswith(".pdf"):
        return True
    if mime in CSV_MIMES or name.endswith(".csv"):
        return True
    if mime == "text/plain" and name.endswith(".csv"):
        return True
    return False


def _build_drive_service(sa_info: Dict[str, Any]):
    from google.oauth2 import service_account  # type: ignore
    from googleapiclient.discovery import build  # type: ignore

    creds = service_account.Credentials.from_service_account_info(sa_info, scopes=DRIVE_SCOPES)
    return build("drive", "v3", credentials=creds, cache_discovery=False)


def _run_drive_list_query(service, query: str) -> List[Dict[str, Any]]:
    """Ejecuta files().list en Google Drive personal (sin flags de Shared Drives)."""
    items: List[Dict[str, Any]] = []
    page_token: Optional[str] = None
    while True:
        resp = (
            service.files()
            .list(
                q=query,
                fields="nextPageToken, files(id, name, mimeType, parents, modifiedTime, size)",
                pageSize=100,
                pageToken=page_token,
            )
            .execute()
        )
        items.extend(resp.get("files", []))
        page_token = resp.get("nextPageToken")
        if not page_token:
            break
    return items


def list_drive_inbox_files(
    service, folder_id: str = DRIVE_FOLDER_ID
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Lista los archivos PDF, CSV y Google Docs dentro de la carpeta personal de Drive.
    Si la consulta directa por carpeta falla (p. ej. HttpError 404) o devuelve vacío,
    ejecuta una consulta general `q="trashed = false"` para listar todos los archivos
    visibles para la cuenta de servicio y filtrar por `folder_id` en `parents`.
    """
    clean_folder_id = str(folder_id or DRIVE_FOLDER_ID).strip()
    diag: Dict[str, Any] = {
        "folder_id": clean_folder_id,
        "used_fallback_query": False,
        "folder_query_error": None,
        "visible_files": [],
    }

    direct_items: List[Dict[str, Any]] = []
    matched_files: List[Dict[str, Any]] = []

    try:
        direct_query = f"'{clean_folder_id}' in parents and trashed = false"
        direct_items = _run_drive_list_query(service, direct_query)
        matched_files = [item for item in direct_items if _is_supported_drive_file(item)]
    except Exception as exc:
        diag["folder_query_error"] = str(exc)

    if matched_files:
        diag["visible_files"] = [
            {
                "id": str(it.get("id") or ""),
                "name": str(it.get("name") or ""),
                "mimeType": str(it.get("mimeType") or ""),
                "parents": list(it.get("parents") or []),
                "in_target_folder": True,
                "supported": _is_supported_drive_file(it),
            }
            for it in direct_items
        ]
        return matched_files, diag

    # Fallback general: listar todos los archivos visibles para la Service Account y filtrar por parents
    diag["used_fallback_query"] = True
    all_visible = _run_drive_list_query(service, "trashed = false")

    visible_summary: List[Dict[str, Any]] = []
    fallback_matched: List[Dict[str, Any]] = []
    for item in all_visible:
        parents = [str(p).strip() for p in (item.get("parents") or [])]
        in_target = clean_folder_id in parents
        supported = _is_supported_drive_file(item)
        visible_summary.append(
            {
                "id": str(item.get("id") or ""),
                "name": str(item.get("name") or ""),
                "mimeType": str(item.get("mimeType") or ""),
                "parents": parents,
                "in_target_folder": in_target,
                "supported": supported,
            }
        )
        if in_target and supported:
            fallback_matched.append(item)

    diag["visible_files"] = visible_summary
    return fallback_matched, diag


def _download_request_bytes(request) -> bytes:
    from googleapiclient.http import MediaIoBaseDownload  # type: ignore

    buf = io.BytesIO()
    downloader = MediaIoBaseDownload(buf, request)
    done = False
    while not done:
        _, done = downloader.next_chunk()
    return buf.getvalue()


def _extract_pdf_text_fallback(pdf_bytes: bytes) -> str:
    try:
        from pypdf import PdfReader  # type: ignore

        reader = PdfReader(io.BytesIO(pdf_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        joined = "\n".join(pages).strip()
        if joined:
            return joined
    except Exception:
        pass
    return ""


def download_drive_file_content(service, file_meta: Dict[str, Any]) -> Tuple[Optional[bytes], str, str]:
    """
    Descarga o exporta un archivo de Drive.
    Devuelve `(pdf_bytes_o_None, texto_extraido, mime_efectivo)`.
    """
    file_id = str(file_meta["id"])
    mime = str(file_meta.get("mimeType") or "").lower().strip()
    name = str(file_meta.get("name") or "").lower().strip()

    if mime == GOOGLE_DOC_MIME:
        req = service.files().export_media(fileId=file_id, mimeType="text/plain")
        raw = _download_request_bytes(req)
        text = raw.decode("utf-8", errors="replace").strip()
        return None, text, "text/plain"

    req = service.files().get_media(fileId=file_id)
    raw = _download_request_bytes(req)

    if mime == PDF_MIME or name.endswith(".pdf"):
        fallback_txt = _extract_pdf_text_fallback(raw)
        return raw, fallback_txt, PDF_MIME

    # CSV u otro texto estructurado
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1", errors="replace")
    return None, text.strip(), "text/csv"


# ---------------------------------------------------------------------------
# Extracción estructurada con Gemini (google-genai) + Cálculo Score CFO
# ---------------------------------------------------------------------------
GEMINI_EXTRACTION_PROMPT = """
Eres el Analista Financiero y CFO PropTech de Terravision.
Analiza el documento adjunto (ficha de lote, dossier PDF, Google Doc o tabla CSV de inversiones/comparables)
y extrae los datos financieros clave para evaluar la oportunidad de inversión inmobiliaria.

Devuelve ÚNICAMENTE un objeto JSON válido con la siguiente estructura exacta (sin markdown ni texto adicional):
{
  "lotes": [
    {
      "nombre": "Nombre o dirección clara del lote o proyecto (sin extensión de archivo)",
      "pais": "USA | Colombia | Espana | Italia",
      "tipo_proyecto": "Build-to-Sell | Section 8 / Fourplex | Industrial / Logística | Centros de Datos (Data Centers)",
      "modelo_financiero": "Preventa / CP Loan (Asset-Light) | Spec Build Tradicional | Buy & Hold | Build-to-Suit",
      "asking_price": 0,
      "capital_necesario": 0,
      "roi_pct": 0,
      "roe_pct": null,
      "tiempo_estimado_meses": 0,
      "dom": 0,
      "valor_residual": 0,
      "precio_techo": 0,
      "riesgos_criticos": false,
      "pendientes_verificacion": false,
      "resumen": "Explicación clara y concisa en español (máx 2 frases) sobre rentabilidad, capital y riesgos clave."
    }
  ]
}

Reglas estrictas:
1. Si el documento describe UN solo proyecto o es un CSV de comparables para un lote, devuelve exactamente 1 elemento en "lotes".
2. Si el CSV es un listado múltiple donde cada fila es un lote/oportunidad diferente, incluye cada lote como un objeto en "lotes" (máximo 25 filas).
3. Todos los montos deben ser numéricos en USD (si vienen en EUR/COP, estima o convierte conservadoramente y acláralo en "resumen").
4. "roi_pct" y "roe_pct" son porcentajes numéricos (ej. 22.5 para 22.5%, NO 0.225). Si el documento no menciona ROE explícito, devuelve null en "roe_pct".
5. "tiempo_estimado_meses" es la duración total estimada en meses (construcción + venta/estabilización). Si no aparece, estima según el tipo de proyecto.
6. "pais" debe ser exactamente uno de: "USA", "Colombia", "Espana", "Italia".
7. "tipo_proyecto" debe ser exactamente uno de: "Build-to-Sell", "Section 8 / Fourplex", "Industrial / Logística", "Centros de Datos (Data Centers)".
8. Marca "riesgos_criticos": true solo si el texto reporta fallas eliminatorias (inundación FEMA AE/VE, uso prohibido, pérdida proyectada, sin agua/servicios sin solución, litigio grave).
9. Marca "pendientes_verificacion": true si faltan datos esenciales o hay alertas moderadas que requieren revisión antes de comprar.
"""


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    if isinstance(val, (int, float)):
        return float(val)
    cleaned = re.sub(r"[$,%\s€]", "", str(val)).replace(",", "")
    try:
        return float(cleaned)
    except ValueError:
        return default


def _parse_gemini_json(raw_text: str) -> List[Dict[str, Any]]:
    text = (raw_text or "").strip()
    if not text:
        return []
    # Quitar posibles bloques ```json ... ```
    fence_m = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if fence_m:
        text = fence_m.group(1).strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # Buscar el primer bloque JSON válido {...} o [...]
        obj_m = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
        if not obj_m:
            return []
        data = json.loads(obj_m.group(1))

    if isinstance(data, dict):
        if isinstance(data.get("lotes"), list):
            return [x for x in data["lotes"] if isinstance(x, dict)]
        return [data]
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    return []


def analyze_file_with_gemini(
    api_key: str,
    file_name: str,
    pdf_bytes: Optional[bytes],
    text_content: str,
    mime_type: str,
) -> List[Dict[str, Any]]:
    """Envía el contenido del archivo a Gemini (`google-genai`) y devuelve la lista de lotes extraídos."""
    from google import genai  # type: ignore
    from google.genai import types  # type: ignore

    client = genai.Client(api_key=api_key)
    file_hint = f"Nombre del archivo en Drive: {file_name}\n"

    contents: List[Any] = [GEMINI_EXTRACTION_PROMPT + "\n" + file_hint]
    use_pdf_binary = (
        mime_type == PDF_MIME
        and pdf_bytes is not None
        and 0 < len(pdf_bytes) <= MAX_PDF_INLINE_BYTES
    )

    if use_pdf_binary and pdf_bytes is not None:
        contents.append(types.Part.from_bytes(data=pdf_bytes, mime_type=PDF_MIME))
        if text_content.strip():
            contents.append(f"Texto auxiliar extraído:\n{text_content[:8000]}")
    else:
        snippet = text_content[:MAX_TEXT_CHARS]
        if not snippet.strip():
            raise ValueError(f"El archivo `{file_name}` está vacío o no contiene texto legible.")
        contents.append(f"Contenido del archivo:\n{snippet}")

    config = types.GenerateContentConfig(
        temperature=0.1,
        response_mime_type="application/json",
    )

    last_err: Optional[Exception] = None
    for model_name in GEMINI_MODELS:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )
            raw_out = getattr(response, "text", "") or ""
            parsed = _parse_gemini_json(raw_out)
            if parsed:
                return parsed
            last_err = ValueError(f"Gemini ({model_name}) devolvió una respuesta JSON vacía para `{file_name}`.")
        except Exception as exc:
            last_err = exc
            # Si falló el envío binario del PDF por tamaño/formato y tenemos texto extraído, reintentar solo con texto
            if use_pdf_binary and text_content.strip():
                try:
                    text_only_contents = [
                        GEMINI_EXTRACTION_PROMPT + "\n" + file_hint,
                        f"Contenido extraído del PDF:\n{text_content[:MAX_TEXT_CHARS]}",
                    ]
                    response = client.models.generate_content(
                        model=model_name,
                        contents=text_only_contents,
                        config=config,
                    )
                    parsed = _parse_gemini_json(getattr(response, "text", "") or "")
                    if parsed:
                        return parsed
                except Exception as text_exc:
                    last_err = text_exc

    raise RuntimeError(f"Error analizando `{file_name}` con Gemini: {last_err}")


def _estimate_roe_if_missing(
    roi_pct: float,
    roe_raw: Any,
    asking_price: float,
    capital_req: float,
    modelo: str,
) -> float:
    if roe_raw is not None and str(roe_raw).strip() != "":
        roe_val = _safe_float(roe_raw, default=-9999.0)
        if roe_val > -9000.0 and roe_val != 0.0:
            return round(max(min(roe_val, 450.0), -100.0), 2)

    if roi_pct <= 0.0:
        return round(roi_pct, 2)

    m_low = modelo.lower()
    if any(k in m_low for k in ("cp loan", "preventa", "asset-light")):
        mult = 4.5
    elif "spec" in m_low or "tradicional" in m_low:
        mult = 2.6
    else:
        mult = 3.0

    equity_adj = 1.0
    if asking_price > 0 and capital_req > 0:
        equity_adj = max(0.65, min(1.35, asking_price / capital_req))

    return round(max(0.0, min(450.0, roi_pct * mult * equity_adj)), 2)


def compute_cfo_score_and_verdict(
    *,
    vertical: str,
    modelo_financiero: str,
    asking_price: float,
    capital_requerido: float,
    roi_pct: float,
    roe_raw: Any,
    tiempo_meses_raw: float,
    dom: float,
    precio_techo: float,
    riesgos_criticos: bool,
    pendientes_verificacion: bool,
) -> Dict[str, Any]:
    """
    Calcula Veredicto (GO / REVISAR / NO-GO) y Score CFO (0-100) con los pesos oficiales de Terravision:
    ROE 40% · ROI 30% · Velocidad/Tiempo 30% · Prioridad estricta GO.
    """
    norm_vert = normalize_vertical(vertical)
    roe_pct = _estimate_roe_if_missing(roi_pct, roe_raw, asking_price, capital_requerido, modelo_financiero)

    base_months = float(VERTICAL_CYCLE_MONTHS.get(norm_vert, 8.0))
    dom_eff = dom if dom > 0 else 45.0
    if tiempo_meses_raw > 0:
        cycle_months = round(float(tiempo_meses_raw), 2)
    else:
        cycle_months = round(base_months + (dom_eff / 30.0), 2)

    # Umbral mínimo de ROI según vertical (renta estable / infraestructura vs desarrollo)
    min_go_roi = 12.0 if norm_vert in ("Section 8 / Fourplex", "Industrial / Logística", "Centros de Datos (Data Centers)") else 18.0
    min_rev_roi = 8.0 if min_go_roi == 12.0 else 12.0

    # Veredicto determinístico
    overpriced_severe = asking_price > 0 and precio_techo > 0 and asking_price > precio_techo * 1.15
    overpriced_mild = asking_price > 0 and precio_techo > 0 and asking_price > precio_techo * 1.02

    if riesgos_criticos or (roi_pct < 0) or (0 < roi_pct < min_rev_roi) or overpriced_severe or (dom > 90):
        veredicto = "NO-GO"
    elif (
        not pendientes_verificacion
        and roi_pct >= min_go_roi
        and not overpriced_mild
        and (dom <= 60 or dom == 0)
    ):
        veredicto = "GO"
    else:
        veredicto = "REVISAR"

    # Score CFO 0-100 (anclas consistentes con app.py)
    roe_cap = max(120.0, roe_pct)
    roi_cap = max(30.0, roi_pct)
    roe_score = max(0.0, min(100.0, (roe_pct / roe_cap) * 100.0)) if roe_cap > 0 else 0.0
    roi_score = max(0.0, min(100.0, (roi_pct / roi_cap) * 100.0)) if roi_cap > 0 else 0.0
    speed_score = max(10.0, min(100.0, 100.0 * (1.0 - (cycle_months - 6.0) / 18.0)))

    raw_score = 0.40 * roe_score + 0.30 * roi_score + 0.30 * speed_score
    verdict_mult = {"GO": 1.00, "REVISAR": 0.78, "NO-GO": 0.45}.get(veredicto, 0.78)
    score_cfo = round(raw_score * verdict_mult, 1)

    return {
        "roe_pct": roe_pct,
        "cycle_months": cycle_months,
        "veredicto": normalize_veredicto(veredicto),
        "score_cfo": score_cfo,
    }


def _build_supabase_record(
    item: Dict[str, Any],
    file_name: str,
    row_index: int,
    total_rows_in_file: int,
) -> Tuple[Dict[str, object], Dict[str, Any]]:
    stem_fallback = Path(file_name).stem.replace("_", " ").replace("-", " ").strip() or file_name
    nombre = str(item.get("nombre") or stem_fallback).strip()
    if not nombre:
        nombre = stem_fallback

    pais_raw = str(item.get("pais") or "").strip()
    pais = normalize_pais(pais_raw) if pais_raw else infer_pais_from_text(f"{nombre} {file_name}")

    vert_raw = str(item.get("tipo_proyecto") or item.get("vertical") or "").strip()
    vertical = normalize_vertical(vert_raw) if vert_raw else infer_vertical_from_text(f"{nombre} {file_name}", pais)

    modelo = str(item.get("modelo_financiero") or "Preventa / CP Loan (Asset-Light)").strip()
    asking = _safe_float(item.get("asking_price"), 0.0)
    capital_req = _safe_float(item.get("capital_necesario"), 0.0)
    if capital_req <= 0 and asking > 0:
        capital_req = asking
    if asking <= 0 and capital_req > 0:
        asking = capital_req

    roi_pct = _safe_float(item.get("roi_pct"), 0.0)
    dom = _safe_float(item.get("dom"), 0.0)
    valor_residual = _safe_float(item.get("valor_residual"), asking)
    precio_techo = _safe_float(item.get("precio_techo"), valor_residual)
    tiempo_meses_raw = _safe_float(item.get("tiempo_estimado_meses"), 0.0)
    riesgos_criticos = bool(item.get("riesgos_criticos", False))
    pendientes_verificacion = bool(item.get("pendientes_verificacion", False))
    resumen = str(item.get("resumen") or "").strip()

    cfo = compute_cfo_score_and_verdict(
        vertical=vertical,
        modelo_financiero=modelo,
        asking_price=asking,
        capital_requerido=capital_req,
        roi_pct=roi_pct,
        roe_raw=item.get("roe_pct"),
        tiempo_meses_raw=tiempo_meses_raw,
        dom=dom,
        precio_techo=precio_techo,
        riesgos_criticos=riesgos_criticos,
        pendientes_verificacion=pendientes_verificacion,
    )

    # Si no había DOM explícito pero sí tiempo estimado, ajustar DOM aproximado para consistencia de ciclo
    if dom <= 0 and tiempo_meses_raw > 0:
        base_m = float(VERTICAL_CYCLE_MONTHS.get(vertical, 8.0))
        extra_m = max(0.0, tiempo_meses_raw - base_m)
        dom = round(extra_m * 30.0, 1)

    ruta_key = (
        f"gdrive_inbox::{file_name}"
        if total_rows_in_file == 1
        else f"gdrive_inbox::{file_name}::row_{row_index + 1}"
    )

    notes_parts = [
        f"Google Drive ({file_name})",
        f"Score CFO: {cfo['score_cfo']:.1f}/100",
        f"ROE: {cfo['roe_pct']:.1f}%",
        f"Tiempo estimado: {cfo['cycle_months']:.1f} meses",
    ]
    if resumen:
        notes_parts.append(resumen)

    record: Dict[str, object] = {
        "fecha_ingesta": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "nombre_lote": nombre,
        "pais": pais,
        "vertical": vertical,
        "modelo_financiero": modelo,
        "asking_price": round(asking, 2),
        "capital_requerido": round(capital_req, 2),
        "rentabilidad_principal": round(roi_pct, 2),
        "dom": round(dom, 1),
        "valor_residual": round(valor_residual, 2),
        "precio_techo": round(precio_techo, 2),
        "veredicto": cfo["veredicto"],
        "ruta_expediente": ruta_key,
        "notas_agente": " • ".join(notes_parts),
    }

    summary = {
        "nombre": nombre,
        "archivo": file_name,
        "pais": pais,
        "vertical": vertical,
        "veredicto": cfo["veredicto"],
        "score_cfo": cfo["score_cfo"],
        "roi": round(roi_pct, 1),
        "roe": round(float(cfo["roe_pct"]), 1),
        "tiempo_meses": cfo["cycle_months"],
    }
    return record, summary


# ---------------------------------------------------------------------------
# Punto de entrada principal del agente autónomo
# ---------------------------------------------------------------------------
def sync_drive_inbox_with_gemini(folder_id: str = DRIVE_FOLDER_ID) -> Dict[str, Any]:
    """
    Ejecuta el ciclo completo del agente autónomo:
    Google Drive (TERRAVISION-INBOX) -> Gemini API -> Score CFO -> Supabase (sin duplicados por nombre de archivo).
    """
    init_db()
    clean_folder_id = str(folder_id or DRIVE_FOLDER_ID).strip()
    result: Dict[str, Any] = {
        "ok": False,
        "error": None,
        "folder_id": clean_folder_id,
        "total_in_folder": 0,
        "files_read": 0,
        "files_skipped": 0,
        "lots_saved": 0,
        "saved_lots": [],
        "warnings": [],
        "visible_files": [],
        "used_fallback_query": False,
        "folder_query_error": None,
        "service_account_email": "",
        "backend": get_backend_status().get("mode", "SQLite"),
    }

    sa_info = load_gcp_service_account_info()
    if not sa_info:
        result["error"] = (
            "No se encontraron credenciales en `st.secrets['gcp_service_account']` "
            "(ni en la variable de entorno `GCP_SERVICE_ACCOUNT`)."
        )
        return result
    result["service_account_email"] = str(sa_info.get("client_email") or "")

    gemini_key = load_gemini_api_key()
    if not gemini_key:
        result["error"] = (
            "No se encontró `st.secrets['GEMINI_API_KEY']` "
            "(ni la variable de entorno `GEMINI_API_KEY`)."
        )
        return result

    try:
        drive_service = _build_drive_service(sa_info)
    except Exception as exc:
        result["error"] = f"Error autenticando con Google Drive API: {exc}"
        return result

    try:
        drive_files, drive_diag = list_drive_inbox_files(drive_service, folder_id=clean_folder_id)
        result["visible_files"] = drive_diag.get("visible_files", [])
        result["used_fallback_query"] = bool(drive_diag.get("used_fallback_query", False))
        result["folder_query_error"] = drive_diag.get("folder_query_error")
    except Exception as exc:
        result["error"] = (
            f"No se pudo leer la carpeta TERRAVISION-INBOX (`{clean_folder_id}`). "
            f"Verifica que esté compartida con `{sa_info.get('client_email', 'la service account')}`. Detalle: {exc}"
        )
        return result

    result["total_in_folder"] = len(drive_files)
    existing_names, backend = get_existing_filenames()
    result["backend"] = backend

    for fmeta in drive_files:
        file_name = str(fmeta.get("name") or "").strip()
        if not file_name:
            continue

        if _is_file_already_ingested(file_name, existing_names):
            result["files_skipped"] += 1
            continue

        try:
            pdf_bytes, text_content, eff_mime = download_drive_file_content(drive_service, fmeta)
            result["files_read"] += 1

            extracted_items = analyze_file_with_gemini(
                api_key=gemini_key,
                file_name=file_name,
                pdf_bytes=pdf_bytes,
                text_content=text_content,
                mime_type=eff_mime,
            )
            if not extracted_items:
                result["warnings"].append(f"`{file_name}`: Gemini no identificó lotes válidos.")
                continue

            for idx, item in enumerate(extracted_items):
                rec, summary = _build_supabase_record(item, file_name, idx, len(extracted_items))
                upsert_oportunidad(rec)
                result["lots_saved"] += 1
                result["saved_lots"].append(summary)

            existing_names.add(file_name.lower())
            existing_names.add(f"gdrive_inbox::{file_name.lower()}")
        except Exception as exc:
            result["warnings"].append(f"`{file_name}`: {exc}")

    result["ok"] = True
    result["backend"] = get_backend_status().get("mode", backend)
    return result


if __name__ == "__main__":
    summary = sync_drive_inbox_with_gemini()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
