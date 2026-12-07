"""
scanner_local.py — Escáner proactivo de expedientes locales y de Google Drive para Terravision.
Descubre PDFs, CSVs y JSONs de lotes en /data y en la carpeta sincronizada de Drive,
extrae métricas clave, calcula un pre-veredicto y los registra en /data/terravision.db.
"""

from __future__ import annotations

import datetime as dt
import io
import json
import re
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from db_store import (
    DATA_DIR,
    get_backend_status,
    get_existing_rutas,
    infer_pais_from_text,
    infer_vertical_from_text,
    init_db,
    is_supabase_configured,
    normalize_veredicto,
    sync_sqlite_to_supabase,
    upsert_oportunidad,
)

DEFAULT_DRIVE_DIR = r"G:\Mi unidad\TERRAVISION"
SUPPORTED_EXTENSIONS = {".pdf", ".csv", ".json"}
IGNORED_FILENAMES = {
    "pipeline_lotes.csv",
    "comparables_rentcast.csv",
    "plantilla_comparables_terravision.csv",
    "rentcast_usage.json",
    "terravision.db",
    "argv.json",
    "package.json",
    "package-lock.json",
}


# ---------------------------------------------------------------------------
# Extractor PDF nativo con soporte ToUnicode (Google Docs / Skia / PDF 1.4)
# ---------------------------------------------------------------------------
def _unescape_pdf_string(raw: str) -> str:
    raw = raw.replace(r"\(", "(").replace(r"\)", ")").replace(r"\\", "\\")
    raw = raw.replace(r"\n", "\n").replace(r"\r", "\r").replace(r"\t", "\t")
    return raw


def _parse_tounicode_cmap(cmap_text: str) -> Dict[int, str]:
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


def _decode_pdf_hex(hex_str: str, cmap: Optional[Dict[int, str]]) -> str:
    clean = re.sub(r"\s+", "", hex_str)
    if len(clean) % 2 == 1:
        clean += "0"
    if not clean:
        return ""
    if cmap:
        if len(clean) >= 4 and len(clean) % 4 == 0:
            joined = "".join(cmap.get(int(clean[i : i + 4], 16), "") for i in range(0, len(clean), 4))
            if joined:
                return joined
        return "".join(cmap.get(int(clean[i : i + 2], 16), "") for i in range(0, len(clean), 2))
    return bytes.fromhex(clean).decode("latin-1", errors="ignore")


def extract_pdf_text_bytes(file_bytes: bytes) -> str:
    try:
        from pypdf import PdfReader  # type: ignore

        reader = PdfReader(io.BytesIO(file_bytes))
        joined = "\n".join(page.extract_text() or "" for page in reader.pages).strip()
        if joined:
            return joined
    except Exception:
        pass

    objs: Dict[int, bytes] = {}
    for m in re.finditer(rb"(\d+)\s+0\s+obj\b(.*?)endobj", file_bytes, re.DOTALL):
        objs[int(m.group(1))] = m.group(2)

    def decompress_stream(obj_body: bytes) -> bytes:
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
                tu_stream = decompress_stream(objs.get(int(tu_m.group(1)), b""))
                if tu_stream:
                    font_cmaps[fname] = _parse_tounicode_cmap(tu_stream.decode("latin-1", errors="ignore"))

    pua_map = str.maketrans({"\ue081": "(", "\ue082": ")", "\ue092": ":", "\ue0a3": "~", "\ue098": ">"})
    token_re = re.compile(
        r"(/F\d+)\s+[0-9.\-]+\s+Tf"
        r"|[0-9.\-]+\s+[0-9.\-]+\s+[0-9.\-]+\s+[0-9.\-]+\s+[0-9.\-]+\s+([0-9.\-]+)\s+Tm"
        r"|\[(.*?)\]\s*TJ"
        r"|\(([^()\\]*(?:\\.[^()\\]*)*)\)\s*Tj"
        r"|<([0-9A-Fa-f\s]+)>\s*Tj"
        r"|\b(T\*|ET)\b",
        re.DOTALL,
    )

    lines: List[str] = []
    for match in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", file_bytes, re.DOTALL):
        chunk = match.group(1)
        try:
            chunk = zlib.decompress(chunk)
        except Exception:
            pass
        stream_str = chunk.decode("latin-1", errors="ignore")
        if "beginbfchar" in stream_str or "beginbfrange" in stream_str:
            continue
        if "Tj" not in stream_str and "TJ" not in stream_str:
            continue

        current: List[str] = []
        active_font: Optional[str] = None
        last_y: Optional[float] = None

        def flush() -> None:
            if current:
                txt = re.sub(r"\s+", " ", "".join(current)).translate(pua_map).strip()
                if txt:
                    for sub in re.split(r"(?=[●○])", txt):
                        sub = sub.strip()
                        if sub:
                            lines.append(sub)
                current.clear()

        for m in token_re.finditer(stream_str):
            fn, tm_y, tj_arr, lit_s, hex_s, brk = m.groups()
            if fn:
                active_font = fn
            elif tm_y is not None:
                yv = float(tm_y)
                if last_y is not None and abs(yv - last_y) > 4.0:
                    flush()
                last_y = yv
            elif brk == "T*":
                flush()
            elif brk == "ET":
                current.append(" ")
            elif lit_s is not None:
                current.append(_unescape_pdf_string(lit_s))
            elif hex_s is not None:
                current.append(_decode_pdf_hex(hex_s, font_cmaps.get(active_font or "")))
            elif tj_arr is not None:
                cmap = font_cmaps.get(active_font or "")
                for pm in re.finditer(
                    r"\(([^()\\]*(?:\\.[^()\\]*)*)\)|<([0-9A-Fa-f\s]+)>|(-?\d+(?:\.\d+)?)",
                    tj_arr,
                ):
                    pl, ph, pk = pm.groups()
                    if pl is not None:
                        current.append(_unescape_pdf_string(pl))
                    elif ph is not None:
                        current.append(_decode_pdf_hex(ph, cmap))
                    elif pk is not None and float(pk) <= -180.0:
                        current.append(" ")
        flush()

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Parseadores de expedientes (PDF, JSON, CSV) -> Registro `oportunidades`
# ---------------------------------------------------------------------------
def _parse_money(raw: str) -> float:
    """Convierte montos como '60.000', '60,000', '625,000.50' o '1.2M' a float."""
    s = raw.strip().replace("$", "").replace("€", "").replace("USD", "").replace("EUR", "").strip()
    mult = 1.0
    if s.lower().endswith("m"):
        mult = 1_000_000.0
        s = s[:-1].strip()
    elif s.lower().endswith("k"):
        mult = 1_000.0
        s = s[:-1].strip()

    # Formato miles con punto (ej. 60.000 o 518.800) vs decimal (ej. 60.5)
    if re.fullmatch(r"\d{1,3}(\.\d{3})+", s):
        s = s.replace(".", "")
    elif re.fullmatch(r"\d{1,3}(,\d{3})+(\.\d+)?", s):
        s = s.replace(",", "")
    else:
        s = s.replace(",", "")
    try:
        return float(s) * mult
    except ValueError:
        return 0.0


def _search_money(text: str, patterns: List[str]) -> float:
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            val = _parse_money(m.group(1))
            if val > 0:
                return val
    return 0.0


def _search_pct(text: str, patterns: List[str]) -> float:
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            try:
                return float(m.group(1).replace(",", "."))
            except ValueError:
                pass
    return 0.0


def _derive_pre_verdict(
    text_lower: str,
    rentabilidad: float,
    asking: float,
    precio_techo: float,
    dom: float,
) -> Tuple[str, List[str]]:
    notes: List[str] = []
    if any(k in text_lower for k in ["zone ae", "zone ve", "floodway", "no-go", "no viable", "descartado"]):
        notes.append("Alerta eliminatoria detectada en expediente (inundación / NO-GO).")
        return "NO-GO", notes

    if any(k in text_lower for k in ["semáforo verde", "semaforo verde", "alta convicción", "aprobado"]):
        notes.append("Expediente clasificado como Semáforo Verde / Aprobado en fuente.")
        return "GO", notes

    if rentabilidad >= 18.0 and (precio_techo <= 0 or asking <= 0 or asking <= precio_techo * 1.05):
        notes.append(f"Rentabilidad detectada ({rentabilidad:.1f}%) ≥ 18% objetivo.")
        return "GO", notes

    if 0 < rentabilidad < 10.0:
        notes.append(f"Rentabilidad proyectada baja ({rentabilidad:.1f}% < 10%).")
        return "NO-GO", notes

    if dom > 90:
        notes.append(f"DOM elevado ({dom:.0f} días > 90 d): requiere validación de liquidez.")

    notes.append("Pre-ingesta automática: requiere auditoría profunda en Pestaña 2.")
    return "REVISAR", notes


def _clean_lot_name(path: Path, text: str = "") -> str:
    m = re.search(r"(?:Identificación del activo|Proyecto|Dirección|Address)\s*:\s*([^\n|]{6,110})", text, re.IGNORECASE)
    if m:
        return m.group(1).strip().rstrip(".")
    stem = path.stem
    stem = re.sub(r"^(DOSSIER EJECUTIVO|DOSSIER|TERRAVISION|FICHA)\s*[-_]*\s*", "", stem, flags=re.IGNORECASE)
    stem = re.sub(r"\s*[-_]*\s*TERRAVISION$", "", stem, flags=re.IGNORECASE)
    return stem.replace("_", " ").strip() or path.stem


def _parse_pdf_expediente(path: Path) -> Dict[str, object]:
    raw_text = extract_pdf_text_bytes(path.read_bytes())
    combined = f"{path.name}\n{raw_text}"
    low = combined.lower()

    pais = infer_pais_from_text(combined)
    vertical = infer_vertical_from_text(combined, pais)
    nombre_lote = _clean_lot_name(path, raw_text)

    modelo = (
        "Preventa / CP Loan (Asset-Light)"
        if any(k in low for k in ["cp loan", "preventa", "asset-light", "to be built"])
        else "Spec Build Tradicional"
    )

    asking = _search_money(
        raw_text,
        [
            r"(?:Precio de Lista|Asking Price|Suelo \(Oferta Objetivo\)|Precio del lote|Lot Price)\s*:\s*\$?\s*([\d.,]+[kKmM]?)",
            r"suelo\s+a\s+\$?\s*([\d.,]+[kKmM]?)",
        ],
    )
    capital_req = _search_money(
        raw_text,
        [
            r"(?:Capital Propio Inicial Requerido|Capital Requerido|Equity|Inversión Inicial)\s*(?:\([^)]*\))?\s*:?\s*\$?\s*([\d.,]+[kKmM]?)",
        ],
    )
    if capital_req <= 0:
        capital_req = asking + 15_000.0 if ("CP Loan" in modelo and asking > 0) else asking

    precio_techo = _search_money(
        raw_text,
        [
            r"(?:Precio Techo Sugerido de Oferta|Precio Techo|Max Offer)[^$\d]{0,25}\$?\s*([\d.,]+[kKmM]?)",
            r"Oferta Objetivo\)\s*\$?\s*([\d.,]+[kKmM]?)",
        ],
    )
    valor_residual = _search_money(
        raw_text,
        [r"(?:Valor Residual del Suelo|Valor Residual)\s*:?\s*\$?\s*([\d.,]+[kKmM]?)"],
    )
    if valor_residual <= 0:
        valor_residual = precio_techo or asking

    # Rentabilidad principal (Net ROI / margen sobre costos / ROE / TIR / Cap Rate)
    net_profit = _search_money(raw_text, [r"(?:UTILIDAD NETA ESTIMADA|Utilidad Neta)\s*:?\s*\$?\s*([\d.,]+[kKmM]?)"])
    total_cost = _search_money(raw_text, [r"(?:Costo Total del Proyecto|Costo Total)\s*:?\s*\$?\s*([\d.,]+[kKmM]?)"])
    rentabilidad = 0.0
    if net_profit > 0 and total_cost > 0:
        rentabilidad = round((net_profit / total_cost) * 100.0, 2)
    else:
        rentabilidad = _search_pct(
            raw_text,
            [
                r"(?:Net ROI|ROI Neto|TIR|IRR|Cap Rate|Rentabilidad)\s*:?\s*([\d.,]+)\s*%",
                r"([\d.,]+)\s*%\s*sobre ventas",
            ],
        )

    dom_match = re.search(r"(?:DOM(?:\s+promedio)?|Days on Market)\s*:?\s*(\d+(?:\.\d+)?)", raw_text, re.IGNORECASE)
    dom = float(dom_match.group(1)) if dom_match else 28.0 if pais == "USA" else 0.0

    veredicto, notes = _derive_pre_verdict(low, rentabilidad, asking, precio_techo, dom)
    notes.insert(0, f"Auto-escaneado desde PDF ({path.name}).")

    return {
        "fecha_ingesta": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "nombre_lote": nombre_lote,
        "pais": pais,
        "vertical": vertical,
        "modelo_financiero": modelo,
        "asking_price": round(asking, 2),
        "capital_requerido": round(capital_req, 2),
        "rentabilidad_principal": round(rentabilidad, 2),
        "dom": round(dom, 1),
        "valor_residual": round(valor_residual, 2),
        "precio_techo": round(precio_techo or valor_residual, 2),
        "veredicto": veredicto,
        "ruta_expediente": str(path),
        "notas_agente": " ".join(notes),
    }


def _parse_json_expediente(path: Path) -> Optional[Dict[str, object]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        return None
    if isinstance(data, list) and data and isinstance(data[0], dict):
        data = data[0]
    if not isinstance(data, dict):
        return None

    blob = f"{path.name} {json.dumps(data, ensure_ascii=False)}"
    low = blob.lower()
    pais = str(data.get("pais") or data.get("country") or infer_pais_from_text(blob))
    vertical = str(data.get("vertical") or infer_vertical_from_text(blob, pais))
    nombre = str(
        data.get("nombre_lote")
        or data.get("proyecto")
        or data.get("direccion")
        or data.get("address")
        or data.get("title")
        or _clean_lot_name(path)
    ).strip()

    def num_from_keys(keys: List[str]) -> float:
        for k in keys:
            if k in data and data[k] not in (None, ""):
                try:
                    return float(str(data[k]).replace("$", "").replace(",", "").replace("%", "").strip())
                except ValueError:
                    pass
        return 0.0

    asking = num_from_keys(["asking_price", "precio_lote", "precio", "valor_lote", "land_price"])
    capital = num_from_keys(["capital_requerido", "equity", "inversion_inicial"]) or asking
    rent = num_from_keys(["rentabilidad_principal", "net_roi", "roi", "tir", "irr", "cap_rate"])
    dom = num_from_keys(["dom", "days_on_market"])
    val_res = num_from_keys(["valor_residual", "residual_land_value"]) or asking
    techo = num_from_keys(["precio_techo", "max_offer"]) or val_res

    explicit_v = data.get("veredicto") or data.get("verdict")
    if explicit_v:
        veredicto = normalize_veredicto(str(explicit_v))
        notes = [f"Auto-escaneado desde JSON ({path.name})."]
    else:
        veredicto, notes = _derive_pre_verdict(low, rent, asking, techo, dom)
        notes.insert(0, f"Auto-escaneado desde JSON ({path.name}).")

    return {
        "fecha_ingesta": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "nombre_lote": nombre,
        "pais": pais,
        "vertical": vertical,
        "modelo_financiero": str(data.get("modelo_financiero") or data.get("modelo") or "Preventa / CP Loan (Asset-Light)"),
        "asking_price": round(asking, 2),
        "capital_requerido": round(capital, 2),
        "rentabilidad_principal": round(rent, 2),
        "dom": round(dom, 1),
        "valor_residual": round(val_res, 2),
        "precio_techo": round(techo, 2),
        "veredicto": veredicto,
        "ruta_expediente": str(path),
        "notas_agente": " ".join(notes),
    }


def _parse_csv_expediente(path: Path) -> Optional[Dict[str, object]]:
    try:
        df = pd.read_csv(path)
    except Exception:
        return None
    if df.empty:
        return None

    cols_norm = {re.sub(r"[^a-z0-9]", "", str(c).lower()): c for c in df.columns}
    price_col = next((cols_norm[k] for k in ["soldprice", "saleprice", "price", "askingprice"] if k in cols_norm), None)
    sqft_col = next((cols_norm[k] for k in ["sqft", "squarefeet", "livingarea"] if k in cols_norm), None)
    dom_col = next((cols_norm[k] for k in ["dom", "daysonmarket"] if k in cols_norm), None)
    addr_col = next((cols_norm[k] for k in ["address", "direccion"] if k in cols_norm), None)

    sample_text = f"{path.name} " + " ".join(df[addr_col].dropna().astype(str).head(5).tolist() if addr_col else [])
    pais = infer_pais_from_text(sample_text)
    vertical = infer_vertical_from_text(sample_text, pais)

    avg_dom = 0.0
    if dom_col:
        s_dom = pd.to_numeric(df[dom_col], errors="coerce").dropna()
        if not s_dom.empty:
            avg_dom = float(s_dom.mean())

    avg_ppsf = 0.0
    if price_col and sqft_col:
        p = pd.to_numeric(df[price_col].astype(str).str.replace(r"[$,%\s]", "", regex=True), errors="coerce")
        s = pd.to_numeric(df[sqft_col].astype(str).str.replace(r"[$,%\s]", "", regex=True), errors="coerce")
        valid = (p > 0) & (s > 0)
        if valid.any():
            avg_ppsf = float((p[valid] / s[valid]).mean())

    note = (
        f"Dataset CSV detectado ({len(df)} filas, $/sqft prom: ${avg_ppsf:,.2f}, DOM prom: {avg_dom:.1f} d). "
        "Envíalo a Auditoría Profunda para calibrar costos y Asking Price."
    )
    return {
        "fecha_ingesta": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "nombre_lote": _clean_lot_name(path),
        "pais": pais,
        "vertical": vertical,
        "modelo_financiero": "Preventa / CP Loan (Asset-Light)",
        "asking_price": 0.0,
        "capital_requerido": 0.0,
        "rentabilidad_principal": 0.0,
        "dom": round(avg_dom, 1),
        "valor_residual": 0.0,
        "precio_techo": 0.0,
        "veredicto": "REVISAR",
        "ruta_expediente": str(path),
        "notas_agente": note,
    }


def sync_expedientes(drive_folder: str = DEFAULT_DRIVE_DIR, force_rescan: bool = False) -> Dict[str, object]:
    """
    Escanea /data y la carpeta sincronizada de Google Drive buscando PDFs, CSVs o JSONs
    nuevos y los guarda directamente en Supabase cuando está configurado (con respaldo SQLite).
    Además migra automáticamente hacia Supabase cualquier registro previo en SQLite local.
    """
    init_db()
    warnings: List[str] = []

    migrated_sqlite = 0
    if is_supabase_configured():
        mig_res = sync_sqlite_to_supabase()
        migrated_sqlite = int(mig_res.get("migrated", 0))
        if mig_res.get("error"):
            warnings.append(f"Migración SQLite → Supabase: {mig_res['error']}")

    existing_rutas, active_backend = get_existing_rutas()

    folders_to_scan: List[Path] = [DATA_DIR]
    if drive_folder and drive_folder.strip():
        folders_to_scan.append(Path(drive_folder.strip()))

    added = 0
    skipped = 0
    scanned_folders: List[str] = []
    new_names: List[str] = []

    for folder in folders_to_scan:
        try:
            if not folder.exists() or not folder.is_dir():
                if folder != DATA_DIR:
                    warnings.append(f"Carpeta no accesible o inexistente: `{folder}`")
                continue
            scanned_folders.append(str(folder))
            files = [p for p in folder.rglob("*") if p.is_file()]
        except Exception as exc:
            warnings.append(f"No se pudo leer `{folder}`: {exc}")
            continue

        for file_path in files:
            ext = file_path.suffix.lower()
            if ext not in SUPPORTED_EXTENSIONS:
                continue
            if file_path.name.lower() in IGNORED_FILENAMES:
                continue

            ruta_str = str(file_path.resolve())
            if not force_rescan and ruta_str.lower() in existing_rutas:
                skipped += 1
                continue

            try:
                record: Optional[Dict[str, object]] = None
                if ext == ".pdf":
                    record = _parse_pdf_expediente(file_path)
                elif ext == ".json":
                    record = _parse_json_expediente(file_path)
                elif ext == ".csv":
                    record = _parse_csv_expediente(file_path)

                if record is not None:
                    record["ruta_expediente"] = ruta_str
                    upsert_oportunidad(record)
                    existing_rutas.add(ruta_str.lower())
                    added += 1
                    new_names.append(str(record["nombre_lote"]))
            except Exception as exc:
                warnings.append(f"Error procesando `{file_path.name}`: {exc}")

    final_backend = get_backend_status().get("mode", active_backend)
    return {
        "added": added,
        "skipped": skipped,
        "migrated_sqlite": migrated_sqlite,
        "backend": final_backend,
        "scanned_folders": scanned_folders,
        "warnings": warnings,
        "new_names": new_names,
    }
