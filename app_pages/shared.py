"""Session state and cached computations shared by the pages."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import streamlit as st

from sota import cleaning, data, text
from sota.cleaning import Rules
from sota.ieee import IEEEClient
from sota.store import GitHubStore

DEFAULT_REPO = "pabloajimenezc/SOTA"


def client() -> IEEEClient:
    # Built per request from session memory; never cached (cache is shared across users).
    return IEEEClient(st.session_state.api_key)


def rules() -> Rules:
    return st.session_state.setdefault("rules", Rules())


@st.cache_resource
def store() -> GitHubStore:
    """Published SOTAs. Configure [github] repo/branch/token in .streamlit/secrets.toml to enable publishing."""
    try:
        gh = dict(st.secrets.get("github", {}))
    except Exception:  # no secrets file (local run): read-only from the public repo
        gh = {}
    return GitHubStore(gh.get("repo", DEFAULT_REPO), gh.get("branch", "sotas"), gh.get("token"))


@st.cache_data(ttl=300, show_spinner=False)
def sota_index() -> list[dict]:
    return store().index()


@st.cache_data(ttl=3 * 3600, max_entries=4, show_spinner="Cargando SOTA…")
def sota_load(slug: str, version: str) -> pd.DataFrame:
    return data.add_links(store().load(slug))


STICKY = ["search_q", "groups_ok", "groups_later", "topic_path", "topic_path_k", "k_topics", "k_clean", "explore_view", "clean_view", "map_sep", "map_lo", "map_hi", "map_ok", "map_custom"]


def sticky(widget, label: str, key: str, default, **kw):
    """Widget whose value survives page switches (Streamlit drops widget state when the page changes)."""
    st.session_state.setdefault(key, default)
    if f"_w_{key}" not in st.session_state:
        st.session_state[f"_w_{key}"] = st.session_state[key]
    st.session_state[key] = widget(label, key=f"_w_{key}", **kw)
    return st.session_state[key]


def set_raw(df: pd.DataFrame) -> None:
    st.session_state.pop("sota_meta", None)  # own data from now on
    for k in STICKY:  # settings belong to the previous dataset
        st.session_state.pop(k, None)
        st.session_state.pop(f"_w_{k}", None)
    st.session_state.raw = df
    st.session_state.raw_key = hashlib.md5(pd.util.hash_pandas_object(df["id"], index=False).values).hexdigest()


def require_raw() -> pd.DataFrame:
    raw = st.session_state.get("raw")
    if raw is None or raw.empty:
        st.info("Primero carga artículos en **1 · Buscar** o abre un SOTA publicado.")
        if "api_key" in st.session_state:
            st.page_link("app_pages/search.py", label="Ir a Buscar", icon="🔎")
        st.page_link("app_pages/gallery.py", label="Ver SOTA publicados", icon="📚")
        st.stop()
    return raw


def _mask_key(mask: np.ndarray) -> str:
    return hashlib.md5(np.packbits(mask).tobytes()).hexdigest()


@st.cache_resource(max_entries=4, ttl=3 * 3600, show_spinner="Vectorizando textos…")
def _vectors(_df: pd.DataFrame, key: str, synonyms: str) -> text.Vectors:
    return text.vectorize(_df, json.loads(synonyms))


@st.cache_resource(max_entries=4, ttl=12 * 3600, show_spinner="Cargando SOTA procesado…")
def _published_vectors(slug: str, version: str) -> text.Vectors | None:
    blob = store().load_vectors(slug)
    return text.unpack_vectors(blob) if blob else None


def sota_version(m: dict) -> str:
    return f"{m.get('created')}:{m.get('bytes')}"


def published(df: pd.DataFrame) -> dict | None:
    """Meta of the opened published SOTA if df is still exactly its articles (nothing removed, same synonyms)."""
    m = st.session_state.get("sota_meta")
    if m and m.get("vectors") and len(df) == m["docs"] and rules().synonyms == (m.get("rules") or {}).get("synonyms", {}):
        return m
    return None


def vectors(df: pd.DataFrame, key: str) -> text.Vectors:
    if (m := published(df)) and (v := _published_vectors(m["slug"], sota_version(m))) is not None             and len(v.Z) == len(df):
        return v  # precomputed at publish time
    return _vectors(df, key, json.dumps(rules().synonyms, sort_keys=True))


@st.cache_data(max_entries=4, ttl=3 * 3600, show_spinner=False)
def _haystack(_df: pd.DataFrame, key: str) -> pd.Series:
    return cleaning.haystack(_df)


@st.cache_data(max_entries=16, ttl=3 * 3600, show_spinner=False)
def _reasons(_raw: pd.DataFrame, key: str, rules_json: str) -> pd.Series:
    return cleaning.apply(_raw, Rules.from_json(rules_json), _haystack(_raw, key))


def reasons(raw: pd.DataFrame) -> pd.Series:
    """Removal reason per row of raw ('' = kept)."""
    return _reasons(raw, st.session_state.raw_key, rules().to_json())


@st.cache_data(max_entries=8, ttl=3 * 3600, show_spinner="Agrupando…")
def _clusters(_Z: np.ndarray, key: str, k: int) -> np.ndarray:
    return text.cluster(_Z, k)


def clusters(v: text.Vectors, key: str, k: int) -> np.ndarray:
    """`key` must identify the rows of v (see subset_key) so the cache is not mixed up."""
    return _clusters(v.Z, key, k)


def subset_key(mask: np.ndarray, tag: str = "") -> str:
    """Cache key for a subset of raw rows (+ synonyms, which change the vectors)."""
    return f"{tag}:{st.session_state.raw_key}:{_mask_key(mask)}:{json.dumps(rules().synonyms, sort_keys=True)}"


def csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


# ---------------- Guidance for non-specialists ----------------
EXAMPLES_DIR = __import__("pathlib").Path(__file__).resolve().parents[1] / "sota" / "examples"

GUIDE_KEY = """\
1. Entra a [developer.ieee.org](https://developer.ieee.org/getting_started) y pulsa **Register** (arriba a la
   derecha). Te llegará un correo para confirmar la cuenta.
2. Con tu cuenta (**Sign In**), solicita una key: cuenta en pocas palabras para qué usarás la API (p. ej. *revisión
   del estado del arte para investigación*) e indica el sitio web de tu institución.
3. IEEE revisa la solicitud. Las keys se emiten en horario hábil de EE.UU. (lunes a viernes, 8:00–17:00 hora del
   este) y según el caso puede tardar más.
4. Cuando esté aprobada, la key aparece en **My Account**. Cópiala y pégala aquí, en *Crear un SOTA*.

La API es para uso académico o de investigación no comercial. Con una key estándar puedes hacer unas
200 llamadas al día (200 artículos por llamada)."""

GUIDE_CSV = """\
1. Entra a [ieeexplore.ieee.org](https://ieeexplore.ieee.org) (desde la red de tu universidad, si puedes) y haz
   tu búsqueda, o usa **Advanced Search** para combinar términos.
2. Si quieres, filtra a la izquierda por años o tipo de publicación (Conferences, Journals…).
3. Sobre la lista de resultados pulsa **Export** → pestaña **Results** → **Download**. Si no marcas artículos,
   el archivo incluye todos los resultados. Si tu búsqueda es muy grande, divídela por rangos de años y
   descarga varios archivos.
4. Aquí, en **1 · Buscar → Subir CSV**, sube uno o varios archivos a la vez. Las columnas (título, abstract,
   autores, afiliaciones, citas…) se reconocen solas y los artículos repetidos se eliminan."""

STEPS = ["Buscar", "Limpiar", "Explorar", "Publicar"]
NEXT = ["Busca un tema y descarga los artículos (o sube el CSV que exporta IEEE Xplore).",
        "Revisa los grupos y elimina los que no son de tu tema.",
        "Recorre temas, mapa y autores. Si quieres compartirlo, publícalo al final de la página.",
        "Listo: tu SOTA aparece en *SOTA publicados*."]


def stepper(current: int) -> None:
    """Progress bar for people creating a SOTA: 1 Buscar ✓ › 2 Limpiar › 3 Explorar › 4 Publicar."""
    ss = st.session_state
    if "api_key" not in ss:
        return
    ss[f"visited_{current}"] = True
    done = [ss.get("raw") is not None, bool(ss.get("visited_1")), bool(ss.get("visited_2")),
            bool(ss.get("published_here"))]
    chips = []
    for i, name in enumerate(STEPS):
        cls = "now" if i == current else ("done" if done[i] else "todo")
        chips.append(f'<span class="step-chip {cls}">{"✓ " if done[i] and i != current else ""}{i + 1} · {name}</span>')
    st.html(f'<div class="stepper">{" <span class=step-sep>›</span> ".join(chips)}</div>')
    now = ("Ya tienes artículos cargados. " + NEXT[1]) if current == 0 and done[0] else NEXT[current]
    st.caption(f"**Ahora:** {now}")


def hint(text: str) -> None:
    """Teaching note shown only in the guided example."""
    if st.session_state.get("tutorial"):
        st.info(text, icon="🎓")


def start_example() -> None:
    """Guided example without API key: a real IEEE download (aquaculture electrification), still uncleaned."""
    info = json.loads((EXAMPLES_DIR / "acuicultura.json").read_text(encoding="utf-8"))
    st.session_state.clear()
    st.session_state.api_key = ""
    set_raw(pd.read_parquet(EXAMPLES_DIR / "acuicultura.parquet"))
    st.session_state.rules = Rules(name="ejemplo_acuicultura")
    st.session_state.tutorial = info
