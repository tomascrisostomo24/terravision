"""
db_store.py — Capa de persistencia híbrida (Supabase Cloud + SQLite respaldo local) para Terravision.
Prioriza Supabase cuando existen SUPABASE_URL y SUPABASE_KEY (vía st.secrets o .env / os.getenv),
con respaldo automático e ininterrumpido en /data/terravision.db (SQLite).
"""

from __future__ import annotations

import datetime as dt
import json
import os
import sqlite3
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "terravision.db"
PIPELINE_CSV = DATA_DIR / "pipeline_lotes.csv"
SUPABASE_TABLE = "oportunidades"

PAISES_VALIDOS = ["USA", "Colombia", "Espana", "Italia"]
PAIS_DISPLAY = {
    "USA": "USA",
    "Colombia": "Colombia",
    "Espana": "España",
    "Italia": "Italia",
}
VERTICALES_VALIDAS = [
    "Build-to-Sell",
    "Section 8 / Fourplex",
    "Industrial / Logística",
    "Centros de Datos (Data Centers)",
    "Build-to-Suit",
    "Desarrollo POT",
    "Rehabilitacion / Cambio de Uso EU",
]
VERTICAL_DISPLAY = {
    "Build-to-Sell": "Build-to-Sell",
    "Section 8 / Fourplex": "Section 8 / Fourplex",
    "Industrial / Logística": "Industrial / Logística",
    "Centros de Datos (Data Centers)": "Centros de Datos (Data Centers)",
    "Build-to-Suit": "Build-to-Suit",
    "Desarrollo POT": "Desarrollo POT",
    "Rehabilitacion / Cambio de Uso EU": "Rehabilitación / Cambio de Uso EU",
}
VEREDICTOS_VALIDOS = ["GO", "REVISAR", "NO-GO"]

OPORTUNIDADES_COLUMNS = [
    "id",
    "fecha_ingesta",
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
    "veredicto",
    "ruta_expediente",
    "notas_agente",
]

# Loader de secretos inyectable desde app.py (st.secrets -> os.getenv -> .env)
_SECRET_LOADER: Optional[Callable[[str, str], str]] = None
_LAST_BACKEND_STATUS: Dict[str, str] = {"mode": "SQLite", "detail": "Pendiente de verificación"}
_SB_CLIENT_CACHE: Dict[str, object] = {"url": "", "key": "", "client": None, "sdk_failed": False}


def configure_secret_loader(loader: Callable[[str, str], str]) -> None:
    global _SECRET_LOADER
    _SECRET_LOADER = loader


def _default_get_secret(var_name: str, default: str = "") -> str:
    try:
        import streamlit as st  # type: ignore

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


def get_config_secret(var_name: str, default: str = "") -> str:
    if _SECRET_LOADER is not None:
        return _SECRET_LOADER(var_name, default)
    return _default_get_secret(var_name, default)


def _get_supabase_creds() -> Tuple[str, str]:
    url = get_config_secret("SUPABASE_URL", "").rstrip("/")
    key = get_config_secret("SUPABASE_KEY", "").strip()
    if not url or not key or not url.startswith("http"):
        return "", ""
    # Evitar intentar conexión si se pegó el project ref en vez de la API key
    if len(key) < 25:
        return "", ""
    return url, key


def is_supabase_configured() -> bool:
    url, key = _get_supabase_creds()
    return bool(url and key)


def get_backend_status() -> Dict[str, str]:
    return dict(_LAST_BACKEND_STATUS)


def _set_backend_status(mode: str, detail: str) -> None:
    _LAST_BACKEND_STATUS["mode"] = mode
    _LAST_BACKEND_STATUS["detail"] = detail


# ---------------------------------------------------------------------------
# Adaptador Supabase (SDK oficial `supabase` + respaldo nativo PostgREST)
# ---------------------------------------------------------------------------
def _get_supabase_sdk_client(url: str, key: str):
    if _SB_CLIENT_CACHE["url"] == url and _SB_CLIENT_CACHE["key"] == key:
        return None if _SB_CLIENT_CACHE["sdk_failed"] else _SB_CLIENT_CACHE["client"]
    try:
        from supabase import create_client  # type: ignore

        client = create_client(url, key)
        _SB_CLIENT_CACHE.update({"url": url, "key": key, "client": client, "sdk_failed": False})
        return client
    except Exception:
        _SB_CLIENT_CACHE.update({"url": url, "key": key, "client": None, "sdk_failed": True})
        return None


def _supabase_rest_request(
    method: str,
    query_params: Optional[Dict[str, str]] = None,
    body: Optional[Dict[str, object]] = None,
    prefer: Optional[str] = None,
) -> Optional[object]:
    """Ejecuta una llamada PostgREST sobre `{SUPABASE_URL}/rest/v1/oportunidades`."""
    url, key = _get_supabase_creds()
    if not url or not key:
        return None

    endpoint = f"{url}/rest/v1/{SUPABASE_TABLE}"
    if query_params:
        endpoint = f"{endpoint}?{urllib.parse.urlencode(query_params, safe=',.*()')}"

    headers = {
        "apikey": key,
        "Accept": "application/json",
        "User-Agent": "Terravision/2.0",
    }
    # Solo añadir Bearer para claves JWT clásicas (eyJ...); claves sb_secret_/sb_publishable_ usan `apikey`
    if key.startswith("eyJ"):
        headers["Authorization"] = f"Bearer {key}"
    if body is not None:
        headers["Content-Type"] = "application/json"
    if prefer:
        headers["Prefer"] = prefer

    data_bytes = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(endpoint, data=data_bytes, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=12) as resp:
        raw = resp.read().decode("utf-8", errors="replace").strip()
        return json.loads(raw) if raw else []


def _sb_fetch_all() -> Optional[List[Dict[str, object]]]:
    url, key = _get_supabase_creds()
    if not url or not key:
        _set_backend_status("SQLite", "Sin credenciales Supabase configuradas (usando /data/terravision.db).")
        return None

    client = _get_supabase_sdk_client(url, key)
    if client is not None:
        try:
            res = client.table(SUPABASE_TABLE).select("*").execute()
            rows = list(res.data or [])
            _set_backend_status("Supabase", f"Conectado vía SDK ({url}).")
            return rows
        except Exception as exc:
            _set_backend_status("SQLite", f"Respaldo local activo (Supabase SDK: {str(exc)[:110]}).")
            return None

    try:
        rows = _supabase_rest_request("GET", query_params={"select": "*"})
        if isinstance(rows, list):
            _set_backend_status("Supabase", f"Conectado vía REST ({url}).")
            return rows
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="ignore")[:120]
        except Exception:
            pass
        _set_backend_status("SQLite", f"Respaldo local activo (Supabase HTTP {exc.code}: {detail or exc.reason}).")
    except Exception as exc:
        _set_backend_status("SQLite", f"Respaldo local activo (Supabase sin conexión: {str(exc)[:100]}).")
    return None


def _sb_upsert_record(payload: Dict[str, object]) -> Tuple[Optional[int], Optional[str]]:
    url, key = _get_supabase_creds()
    if not url or not key:
        return None, "SUPABASE_URL o SUPABASE_KEY no configuradas."

    ruta = str(payload.get("ruta_expediente") or "").strip()
    nombre = str(payload.get("nombre_lote") or "").strip()
    modelo = str(payload.get("modelo_financiero") or "").strip()

    # Enviar `dom` como entero para compatibilidad tanto con INTEGER como DOUBLE PRECISION en Postgres
    sb_payload = dict(payload)
    sb_payload["dom"] = int(round(float(sb_payload.get("dom") or 0)))

    client = _get_supabase_sdk_client(url, key)
    if client is not None:
        try:
            existing_id = None
            if ruta:
                q = client.table(SUPABASE_TABLE).select("id").eq("ruta_expediente", ruta).limit(1).execute()
                if q.data:
                    existing_id = int(q.data[0]["id"])
            if existing_id is None:
                q2 = (
                    client.table(SUPABASE_TABLE)
                    .select("id")
                    .eq("nombre_lote", nombre)
                    .eq("modelo_financiero", modelo)
                    .limit(1)
                    .execute()
                )
                if q2.data:
                    existing_id = int(q2.data[0]["id"])

            if existing_id is not None:
                client.table(SUPABASE_TABLE).update(sb_payload).eq("id", existing_id).execute()
                _set_backend_status("Supabase", f"Conectado vía SDK ({url}).")
                return existing_id, None

            ins = client.table(SUPABASE_TABLE).insert(sb_payload).execute()
            _set_backend_status("Supabase", f"Conectado vía SDK ({url}).")
            return (int(ins.data[0]["id"]) if ins.data else 0), None
        except Exception as exc:
            err_msg = f"Supabase SDK: {str(exc)[:160]}"
            _set_backend_status("SQLite", f"Respaldo local activo ({err_msg}).")
            return None, err_msg

    try:
        existing_id = None
        if ruta:
            found = _supabase_rest_request(
                "GET", query_params={"select": "id", "ruta_expediente": f"eq.{ruta}", "limit": "1"}
            )
            if isinstance(found, list) and found:
                existing_id = int(found[0]["id"])
        if existing_id is None:
            found2 = _supabase_rest_request(
                "GET",
                query_params={
                    "select": "id",
                    "nombre_lote": f"eq.{nombre}",
                    "modelo_financiero": f"eq.{modelo}",
                    "limit": "1",
                },
            )
            if isinstance(found2, list) and found2:
                existing_id = int(found2[0]["id"])

        if existing_id is not None:
            _supabase_rest_request(
                "PATCH",
                query_params={"id": f"eq.{existing_id}"},
                body=sb_payload,
                prefer="return=representation",
            )
            _set_backend_status("Supabase", f"Conectado vía REST ({url}).")
            return existing_id, None

        inserted = _supabase_rest_request("POST", body=sb_payload, prefer="return=representation")
        _set_backend_status("Supabase", f"Conectado vía REST ({url}).")
        if isinstance(inserted, list) and inserted and "id" in inserted[0]:
            return int(inserted[0]["id"]), None
        return 0, None
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="ignore")[:180]
        except Exception:
            pass
        err_msg = f"Supabase HTTP {exc.code}: {detail or exc.reason}"
        _set_backend_status("SQLite", f"Respaldo local activo ({err_msg}).")
        return None, err_msg
    except Exception as exc:
        err_msg = f"Supabase REST: {str(exc)[:160]}"
        _set_backend_status("SQLite", f"Respaldo local activo ({err_msg}).")
        return None, err_msg


# ---------------------------------------------------------------------------
# Normalización y SQLite local (/data/terravision.db)
# ---------------------------------------------------------------------------
def _get_conn() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def normalize_pais(raw: Optional[str]) -> str:
    txt = str(raw or "").strip().lower()
    if txt in ("españa", "espana", "spain"):
        return "Espana"
    if txt in ("colombia", "col"):
        return "Colombia"
    if txt in ("italia", "italy"):
        return "Italia"
    if txt in ("usa", "us", "estados unidos"):
        return "USA"
    return "USA"


def normalize_vertical(raw: Optional[str]) -> str:
    txt = str(raw or "").strip()
    low = (
        txt.lower()
        .replace("ó", "o")
        .replace("á", "a")
        .replace("é", "e")
        .replace("í", "i")
        .replace("ú", "u")
    )
    for v in VERTICALES_VALIDAS:
        v_norm = (
            v.lower()
            .replace("ó", "o")
            .replace("á", "a")
            .replace("é", "e")
            .replace("í", "i")
            .replace("ú", "u")
        )
        if low == v_norm:
            return v
    if any(k in low for k in ["centro de datos", "centros de datos", "data center", "datacenter"]):
        return "Centros de Datos (Data Centers)"
    if any(k in low for k in ["industrial", "logistica", "logistics", "warehouse", "bodega"]):
        return "Industrial / Logística"
    if any(k in low for k in ["section 8", "fourplex", "quadplex", "multifamily"]):
        return "Section 8 / Fourplex"
    if "build-to-suit" in low or "build to suit" in low:
        return "Build-to-Suit"
    if "desarrollo pot" in low or low == "pot":
        return "Desarrollo POT"
    if "rehabilitacion" in low or "cambio de uso" in low:
        return "Rehabilitacion / Cambio de Uso EU"
    return txt if txt in VERTICALES_VALIDAS else "Build-to-Sell"


def normalize_veredicto(raw: Optional[str]) -> str:
    txt = str(raw or "").strip().upper()
    if "NO-GO" in txt or "NOGO" in txt or "DESCART" in txt:
        return "NO-GO"
    if "GO" in txt and "NO" not in txt:
        return "GO"
    return "REVISAR"


def infer_pais_from_text(text: str) -> str:
    low = text.lower()
    if any(k in low for k in ["colombia", "bogota", "bogotá", "medellin", "medellín", "bello", "bucaramanga", "antioquia", "cartagena", "barranquilla", "pot ", "cop "]):
        return "Colombia"
    if any(k in low for k in ["espana", "españa", "spain", "madrid", "barcelona", "valencia", "malaga", "málaga", "sevilla", "pgou", "alicante"]):
        return "Espana"
    if any(k in low for k in ["italia", "italy", "milano", "milán", "roma", "torino", "firenze", "bologna", "catastale", "comune di"]):
        return "Italia"
    return "USA"


def infer_vertical_from_text(text: str, pais: str = "USA") -> str:
    low = text.lower()
    if any(k in low for k in ["section 8", "fourplex", "quadplex", "cuadruplex", "cuádruplex", "duplex", "triplex", "multifamily", "btr"]):
        return "Section 8 / Fourplex"
    if any(k in low for k in ["data center", "datacenter", "centro de datos", "centros de datos", "megawatt", "hyperscale", "colocation"]):
        return "Centros de Datos (Data Centers)"
    if any(k in low for k in ["industrial", "bodega", "warehouse", "logistica", "logística", "logistics", "nave industrial", "parque industrial"]):
        return "Industrial / Logística"
    if any(k in low for k in ["build-to-suit", "build to suit", "bts", "llave en mano", "triple net", "nnn"]):
        return "Build-to-Suit"
    if any(k in low for k in ["rehabilitacion", "rehabilitación", "cambio de uso", "reforma integral", "edificio historico", "edificio histórico"]):
        return "Rehabilitacion / Cambio de Uso EU"
    if any(k in low for k in [" pot", "pot ", "plan de ordenamiento", "vis ", "vip ", "desarrollo pot"]) or (
        pais == "Colombia" and any(k in low for k in ["lote", "urbanistico", "urbanístico", "predio"])
    ):
        return "Desarrollo POT"
    if pais in ("Espana", "Italia"):
        return "Rehabilitacion / Cambio de Uso EU"
    return "Build-to-Sell"


def init_db() -> None:
    """Crea la tabla `oportunidades` en SQLite (/data/terravision.db) como respaldo local."""
    with _get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS oportunidades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fecha_ingesta TEXT NOT NULL,
                nombre_lote TEXT NOT NULL,
                pais TEXT NOT NULL DEFAULT 'USA',
                vertical TEXT NOT NULL DEFAULT 'Build-to-Sell',
                modelo_financiero TEXT DEFAULT '',
                asking_price REAL DEFAULT 0.0,
                capital_requerido REAL DEFAULT 0.0,
                rentabilidad_principal REAL DEFAULT 0.0,
                dom REAL DEFAULT 0.0,
                valor_residual REAL DEFAULT 0.0,
                precio_techo REAL DEFAULT 0.0,
                veredicto TEXT NOT NULL DEFAULT 'REVISAR',
                ruta_expediente TEXT DEFAULT '',
                notas_agente TEXT DEFAULT ''
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_oportunidades_ruta ON oportunidades(ruta_expediente)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_oportunidades_pais_ver ON oportunidades(pais, vertical, veredicto)")
        conn.commit()


def _sqlite_upsert(payload: Dict[str, object]) -> int:
    init_db()
    ruta = str(payload["ruta_expediente"])
    nombre = str(payload["nombre_lote"])
    modelo = str(payload["modelo_financiero"])
    with _get_conn() as conn:
        existing = None
        if ruta:
            existing = conn.execute(
                "SELECT id FROM oportunidades WHERE lower(ruta_expediente) = lower(?) LIMIT 1",
                (ruta,),
            ).fetchone()
        if existing is None:
            existing = conn.execute(
                "SELECT id FROM oportunidades WHERE lower(nombre_lote) = lower(?) AND lower(modelo_financiero) = lower(?) LIMIT 1",
                (nombre, modelo),
            ).fetchone()

        vals = (
            payload["fecha_ingesta"],
            payload["nombre_lote"],
            payload["pais"],
            payload["vertical"],
            payload["modelo_financiero"],
            payload["asking_price"],
            payload["capital_requerido"],
            payload["rentabilidad_principal"],
            payload["dom"],
            payload["valor_residual"],
            payload["precio_techo"],
            payload["veredicto"],
            payload["ruta_expediente"],
            payload["notas_agente"],
        )
        if existing is not None:
            opp_id = int(existing["id"])
            conn.execute(
                """
                UPDATE oportunidades
                SET fecha_ingesta = ?, nombre_lote = ?, pais = ?, vertical = ?,
                    modelo_financiero = ?, asking_price = ?, capital_requerido = ?,
                    rentabilidad_principal = ?, dom = ?, valor_residual = ?,
                    precio_techo = ?, veredicto = ?, ruta_expediente = ?, notas_agente = ?
                WHERE id = ?
                """,
                vals + (opp_id,),
            )
            conn.commit()
            return opp_id

        cur = conn.execute(
            """
            INSERT INTO oportunidades (
                fecha_ingesta, nombre_lote, pais, vertical, modelo_financiero,
                asking_price, capital_requerido, rentabilidad_principal, dom,
                valor_residual, precio_techo, veredicto, ruta_expediente, notas_agente
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            vals,
        )
        conn.commit()
        return int(cur.lastrowid)


def _sqlite_fetch_all() -> List[Dict[str, object]]:
    init_db()
    with _get_conn() as conn:
        rows = conn.execute(f"SELECT {', '.join(OPORTUNIDADES_COLUMNS)} FROM oportunidades").fetchall()
    return [dict(r) for r in rows]


def get_existing_rutas() -> Tuple[set, str]:
    """Devuelve (conjunto_de_rutas_lowercase, backend_usado) leyendo primero Supabase si está configurado."""
    if is_supabase_configured():
        sb_rows = _sb_fetch_all()
        if sb_rows is not None:
            rutas = {
                str(r.get("ruta_expediente") or "").strip().lower()
                for r in sb_rows
                if str(r.get("ruta_expediente") or "").strip()
            }
            return rutas, "Supabase"

    local_rows = _sqlite_fetch_all()
    rutas = {
        str(r.get("ruta_expediente") or "").strip().lower()
        for r in local_rows
        if str(r.get("ruta_expediente") or "").strip()
    }
    return rutas, "SQLite"


def exists_by_ruta(ruta_expediente: str) -> bool:
    clean_ruta = str(ruta_expediente or "").strip().lower()
    if not clean_ruta:
        return False
    rutas, _ = get_existing_rutas()
    return clean_ruta in rutas


def upsert_oportunidad(record: Dict[str, object]) -> int:
    """Guarda directamente en Supabase cuando está configurado (con respaldo/espejo en SQLite local)."""
    nombre_lote = str(record.get("nombre_lote") or "Lote sin nombre").strip()
    pais = normalize_pais(str(record.get("pais") or infer_pais_from_text(nombre_lote)))
    vertical = normalize_vertical(str(record.get("vertical") or infer_vertical_from_text(nombre_lote, pais)))
    asking_price = float(record.get("asking_price") or 0.0)
    valor_residual = float(record.get("valor_residual") or 0.0)

    payload: Dict[str, object] = {
        "fecha_ingesta": str(record.get("fecha_ingesta") or dt.datetime.now().strftime("%Y-%m-%d %H:%M")),
        "nombre_lote": nombre_lote,
        "pais": pais,
        "vertical": vertical,
        "modelo_financiero": str(record.get("modelo_financiero") or "Preventa / CP Loan (Asset-Light)"),
        "asking_price": asking_price,
        "capital_requerido": float(record.get("capital_requerido") or asking_price),
        "rentabilidad_principal": float(record.get("rentabilidad_principal") or 0.0),
        "dom": int(round(float(record.get("dom") or 0.0))),
        "valor_residual": valor_residual,
        "precio_techo": float(record.get("precio_techo") or valor_residual),
        "veredicto": normalize_veredicto(str(record.get("veredicto") or "REVISAR")),
        "ruta_expediente": str(record.get("ruta_expediente") or "").strip(),
        "notas_agente": str(record.get("notas_agente") or "").strip(),
    }

    sb_id: Optional[int] = None
    if is_supabase_configured():
        sb_id, _ = _sb_upsert_record(payload)

    local_id = _sqlite_upsert(payload)
    return sb_id if sb_id is not None else local_id


def sync_sqlite_to_supabase() -> Dict[str, object]:
    """
    Migra automáticamente hacia Supabase cualquier registro que haya quedado
    en SQLite local (/data/terravision.db) y no exista todavía en la nube.
    """
    if not is_supabase_configured():
        return {"migrated": 0, "skipped": 0, "error": "Supabase no configurado."}

    sb_rows = _sb_fetch_all()
    if sb_rows is None:
        return {"migrated": 0, "skipped": 0, "error": get_backend_status().get("detail")}

    sb_rutas = {
        str(r.get("ruta_expediente") or "").strip().lower()
        for r in sb_rows
        if str(r.get("ruta_expediente") or "").strip()
    }
    sb_pairs = {
        (
            str(r.get("nombre_lote") or "").strip().lower(),
            str(r.get("modelo_financiero") or "").strip().lower(),
        )
        for r in sb_rows
    }

    local_rows = _sqlite_fetch_all()
    migrated = 0
    skipped = 0
    last_err: Optional[str] = None

    for row in local_rows:
        ruta = str(row.get("ruta_expediente") or "").strip()
        nombre = str(row.get("nombre_lote") or "").strip()
        modelo = str(row.get("modelo_financiero") or "").strip()
        if (ruta and ruta.lower() in sb_rutas) or ((nombre.lower(), modelo.lower()) in sb_pairs):
            skipped += 1
            continue

        payload = {k: row.get(k) for k in OPORTUNIDADES_COLUMNS if k != "id"}
        payload["pais"] = normalize_pais(str(payload.get("pais") or "USA"))
        payload["vertical"] = normalize_vertical(str(payload.get("vertical") or "Build-to-Sell"))
        payload["veredicto"] = normalize_veredicto(str(payload.get("veredicto") or "REVISAR"))
        payload["dom"] = int(round(float(payload.get("dom") or 0)))

        sb_id, err = _sb_upsert_record(payload)
        if sb_id is not None:
            migrated += 1
            if ruta:
                sb_rutas.add(ruta.lower())
            sb_pairs.add((nombre.lower(), modelo.lower()))
        else:
            last_err = err
            break

    return {"migrated": migrated, "skipped": skipped, "error": last_err}


def migrate_pipeline_csv_if_needed() -> int:
    """Migra registros de /data/pipeline_lotes.csv hacia Supabase/SQLite de forma idempotente."""
    init_db()
    if not PIPELINE_CSV.exists():
        return 0
    try:
        df = pd.read_csv(PIPELINE_CSV)
    except Exception:
        return 0
    if df.empty:
        return 0

    migrated = 0
    for idx, row in df.iterrows():
        direccion = str(row.get("direccion") or f"Lote Pipeline #{idx + 1}").strip()
        modelo = str(row.get("modelo") or "Preventa / CP Loan (Asset-Light)").strip()
        fecha = str(row.get("fecha") or dt.datetime.now().strftime("%Y-%m-%d %H:%M")).strip()
        ruta_key = f"pipeline_csv::{direccion}::{modelo}"
        if exists_by_ruta(ruta_key):
            continue

        asking = float(pd.to_numeric(row.get("asking_price"), errors="coerce") or 0.0)
        site_work = float(pd.to_numeric(row.get("site_work"), errors="coerce") or 0.0)
        net_roi = float(pd.to_numeric(row.get("net_roi"), errors="coerce") or 0.0)
        val_res = float(pd.to_numeric(row.get("valor_residual"), errors="coerce") or 0.0)
        techo = float(pd.to_numeric(row.get("precio_techo_estres"), errors="coerce") or val_res)
        veredicto = normalize_veredicto(str(row.get("veredicto") or "REVISAR"))

        pais = infer_pais_from_text(direccion)
        vertical = infer_vertical_from_text(f"{direccion} {modelo}", pais)
        capital_req = asking + site_work if "CP Loan" in modelo or "Asset-Light" in modelo else asking + site_work + 50000.0

        upsert_oportunidad(
            {
                "fecha_ingesta": fecha,
                "nombre_lote": direccion,
                "pais": pais,
                "vertical": vertical,
                "modelo_financiero": modelo,
                "asking_price": asking,
                "capital_requerido": capital_req,
                "rentabilidad_principal": net_roi,
                "dom": 0.0,
                "valor_residual": val_res,
                "precio_techo": techo,
                "veredicto": veredicto,
                "ruta_expediente": ruta_key,
                "notas_agente": f"Migrado automáticamente desde pipeline_lotes.csv (Site Work: ${site_work:,.0f}).",
            }
        )
        migrated += 1
    return migrated


def list_oportunidades(
    paises: Optional[List[str]] = None,
    verticales: Optional[List[str]] = None,
    veredictos: Optional[List[str]] = None,
    sort_mode: str = "🏆 Mayor Rentabilidad",
) -> pd.DataFrame:
    """Lee oportunidades desde Supabase (o respaldo SQLite) aplicando filtros y ordenamiento SPARK."""
    rows = _sb_fetch_all()
    if rows is None:
        rows = _sqlite_fetch_all()

    if not rows:
        return pd.DataFrame(columns=OPORTUNIDADES_COLUMNS)

    df = pd.DataFrame(rows)
    for col in OPORTUNIDADES_COLUMNS:
        if col not in df.columns:
            df[col] = None
    df = df[OPORTUNIDADES_COLUMNS].copy()

    df["pais"] = df["pais"].map(normalize_pais)
    df["vertical"] = df["vertical"].map(normalize_vertical)
    df["veredicto"] = df["veredicto"].map(normalize_veredicto)
    for num_c in ["asking_price", "capital_requerido", "rentabilidad_principal", "dom", "valor_residual", "precio_techo"]:
        df[num_c] = pd.to_numeric(df[num_c], errors="coerce").fillna(0.0)

    if paises is not None:
        norm_p = {normalize_pais(p) for p in paises}
        df = df[df["pais"].isin(norm_p)]
    if verticales is not None:
        norm_v = {normalize_vertical(v) for v in verticales}
        df = df[df["vertical"].isin(norm_v)]
    if veredictos is not None:
        norm_ver = {normalize_veredicto(v) for v in veredictos}
        df = df[df["veredicto"].isin(norm_ver)]

    if df.empty:
        return df.reset_index(drop=True)

    if sort_mode == "⚡ Menor Inversión Requerida":
        df["_zero_cap"] = (df["capital_requerido"] <= 0).astype(int)
        df = df.sort_values(
            by=["_zero_cap", "capital_requerido", "rentabilidad_principal"],
            ascending=[True, True, False],
        ).drop(columns=["_zero_cap"])
    elif sort_mode == "⏳ Mayor Tiempo en Mercado (DOM)":
        df = df.sort_values(by=["dom", "rentabilidad_principal"], ascending=[False, False])
    else:
        df = df.sort_values(by=["rentabilidad_principal", "precio_techo"], ascending=[False, False])

    return df.reset_index(drop=True)
