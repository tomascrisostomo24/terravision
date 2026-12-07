-- Esquema de tabla `oportunidades` para Terravision en Supabase (PostgreSQL)
-- Ejecuta este script en Supabase Dashboard -> SQL Editor

CREATE TABLE IF NOT EXISTS public.oportunidades (
    id BIGSERIAL PRIMARY KEY,
    fecha_ingesta TEXT NOT NULL,
    nombre_lote TEXT NOT NULL,
    pais TEXT NOT NULL DEFAULT 'USA',
    vertical TEXT NOT NULL DEFAULT 'Build-to-Sell',
    modelo_financiero TEXT DEFAULT '',
    asking_price DOUBLE PRECISION DEFAULT 0.0,
    capital_requerido DOUBLE PRECISION DEFAULT 0.0,
    rentabilidad_principal DOUBLE PRECISION DEFAULT 0.0,
    dom DOUBLE PRECISION DEFAULT 0.0,
    valor_residual DOUBLE PRECISION DEFAULT 0.0,
    precio_techo DOUBLE PRECISION DEFAULT 0.0,
    veredicto TEXT NOT NULL DEFAULT 'REVISAR',
    ruta_expediente TEXT DEFAULT '',
    notas_agente TEXT DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_oportunidades_ruta
    ON public.oportunidades (ruta_expediente);

CREATE INDEX IF NOT EXISTS idx_oportunidades_filtros
    ON public.oportunidades (pais, vertical, veredicto);
