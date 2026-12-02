import datetime as dt

import streamlit as st

from app_pages.shared import GUIDE_CSV, client, csv_bytes, hint, set_raw, stepper
from sota import data, ieee

st.title("Buscar artículos")
stepper(0)
st.caption("Escribe tu tema, revisa cuántos artículos hay en IEEE Xplore y descarga los que necesites.")
if msg := st.session_state.pop("flash", None):
    st.success(msg)
raw = st.session_state.get("raw")
year_now = dt.date.today().year



def advanced_rows() -> str:
    """IEEE-style Advanced Search: one row per term, joined with AND/OR/NOT. Survives page switches."""
    rows = st.session_state.setdefault("adv_rows", [["AND", "", "Todos los metadatos"] for _ in range(3)])
    fields, drop = list(ieee.FIELDS), None
    for i, row in enumerate(rows):
        c0, c1, c2, c3 = st.columns([1.1, 4, 2.2, 0.5], vertical_alignment="bottom")
        for k, v in zip(("op", "t", "f"), row):  # re-seed widgets after a page switch or row removal
            st.session_state.setdefault(f"_adv_{k}{i}", v)
        if i == 0:
            c0.markdown("**Buscar**")
        else:
            row[0] = c0.selectbox("Operador", ieee.OPERATORS, key=f"_adv_op{i}", label_visibility="collapsed")
        row[1] = c1.text_input("Término", key=f"_adv_t{i}", label_visibility="collapsed",
                               placeholder="Término, p. ej. submarine OR AUV OR \"underwater vehicle\"" if i == 0
                               else "Término")
        row[2] = c2.selectbox("Campo", fields, key=f"_adv_f{i}", label_visibility="collapsed")
        if i and c3.button("", key=f"_adv_x{i}", icon=":material/close:", help="Quitar fila"):
            drop = i
    if st.button("Agregar fila", icon=":material/add:", type="tertiary"):
        rows.append(["AND", "", "Todos los metadatos"])
        st.rerun()
    if drop is not None:
        rows.pop(drop)
        for k in [k for k in st.session_state if str(k).startswith("_adv_")]:
            del st.session_state[k]
        st.rerun()
    st.caption('En cada fila puedes usar OR, AND, NOT, comillas para frases ("fast charging") y comodín * '
               "(submarin*). El campo se aplica a todos los términos de la fila.")
    return ieee.build_query([tuple(r) for r in rows])


if ex := st.session_state.get("tutorial"):
    hint(f"Este ejemplo ya trae **{len(raw):,} artículos** reales de IEEE Xplore sobre *{ex['name'].lower()}*, "
         "descargados con la búsqueda avanzada de abajo (en cada fila, los términos se unen con OR y las filas con "
         "AND). Con tu propia API key harías la búsqueda aquí mismo; sin key, puedes subir el CSV que exporta IEEE "
         "Xplore. Mira la tabla al final de la página y pasa a **Limpiar**.")
    with st.container(border=True):
        for j, (op, terms, field) in enumerate(ex["rows"]):
            st.markdown(f"{'**Buscar**' if j == 0 else f'**{op}**'} en *{field}*: `{terms}`")
    st.page_link("app_pages/clean.py", label="Siguiente: limpiar →", icon="🧹")

tab_api, tab_csv = st.tabs(["IEEE Xplore API", "Subir CSV"])

with tab_api:
    if not st.session_state.api_key:
        st.info("Ingresaste sin API key. Para buscar aquí, cierra sesión e ingresa con tu key; o descarga los "
                "resultados desde IEEE Xplore y súbelos en la pestaña **Subir CSV**.")
    else:
        mode = st.segmented_control("Modo", ["Búsqueda avanzada", "Comando"], default="Búsqueda avanzada",
                                    key="q_mode", label_visibility="collapsed") or "Búsqueda avanzada"
        if mode == "Búsqueda avanzada":
            q_text = advanced_rows()
            if q_text:
                st.caption("Consulta generada (puedes copiarla al modo Comando para afinarla):")
                st.code(q_text, language=None, wrap_lines=True)
        else:
            st.session_state.setdefault("_w_q_cmd", st.session_state.get("q_cmd", ""))
            q_text = st.session_state.q_cmd = st.text_area(
                "Consulta", key="_w_q_cmd", height=110,
                placeholder='("Abstract":submarine OR "Abstract":AUV) AND ("All Metadata":charging)',
                help="Sintaxis de Command Search de IEEE Xplore: AND, OR, NOT, paréntesis, comillas para frases, "
                     'comodín * y campos como "Abstract":término.')
        with st.form("filters", border=False):
            c2, c3, c4 = st.columns([2, 2, 1], vertical_alignment="bottom")
            types = c2.multiselect("Tipo de documento", ieee.CONTENT_TYPES, placeholder="Todos")
            years = c3.slider("Años", 1950, year_now + 1, (1950, year_now + 1))
            oa = c4.checkbox("Solo Open Access")
            count_clicked = st.form_submit_button("Contar artículos", type="primary", icon=":material/search:")

        if count_clicked and not q_text.strip():
            st.warning("Escribe al menos un término.")
        if count_clicked and q_text.strip():
            q = ieee.Query(q_text.strip(), "querytext",
                           years[0] if years[0] > 1950 else None,
                           years[1] if years[1] <= year_now else None, oa)
            try:
                with st.spinner("Consultando IEEE Xplore…"):
                    st.session_state.search = {"q": q, "counts": client().counts(q, types or None)}
            except ieee.IEEEError as e:
                st.error(str(e))

        s = st.session_state.get("search")
        if s:
            q, counts = s["q"], s["counts"]
            total = sum(counts.values())
            cols = st.columns(len(counts) + 1 if len(counts) > 1 else 1)
            cols[0].metric("Artículos encontrados", f"{total:,}")
            if len(counts) > 1:
                for col, (t, c) in zip(cols[1:], counts.items()):
                    col.metric(t, f"{c:,}")
            if total == 0:
                st.warning("Sin resultados. Prueba otra consulta o menos filtros.")
            else:
                c1, c2 = st.columns(2)
                n = c1.number_input("¿Cuántos descargar? (los N primeros)", 1, min(total, 50_000),
                                    min(total, 1000), step=100)
                sort = c2.selectbox("Ordenar por", list(ieee.SORTS))
                calls = ieee.IEEEClient.estimate_calls(n, total, sort)
                st.caption(f"≈ {calls} llamadas a la API (200 artículos por llamada; una key estándar "
                           "permite ~200 llamadas/día).")
                if sort == "Más citados":
                    st.warning(f"La API no ordena por citas: se descargan los {total:,} artículos y se "
                               "ordenan aquí.")
                if len(counts) > 1:
                    st.caption("Con varios tipos, N se reparte proporcionalmente al total de cada tipo.")
                merge = st.toggle("Combinar con los datos ya cargados", value=raw is not None,
                                  disabled=raw is None)
                if st.button("Descargar", type="primary"):
                    target = total if ieee.SORTS[sort][0] == "cited" else min(n, total)
                    bar = st.progress(0.0, "Descargando…")
                    cl = client()
                    try:
                        recs = cl.search(q, n, sort, counts,
                                         progress=lambda d: bar.progress(min(d / target, 1.0), f"{d:,} / {target:,}"))
                    except ieee.IEEEError as e:
                        st.error(str(e))
                    else:
                        df = data.from_api(recs, query=q.text)
                        set_raw(data.merge(raw, df) if merge else df)
                        st.session_state.flash = (f"{len(recs):,} descargados → {len(df):,} válidos (con abstract y sin "
                                   f"duplicados). Llamadas usadas: {cl.calls}.")
                        st.rerun()

with tab_csv:
    st.write("CSV exportados desde IEEE Xplore o descargados antes desde esta app. No necesitas API key.")
    with st.expander("¿Cómo descargo el CSV desde IEEE Xplore?", expanded=not st.session_state.api_key):
        st.markdown(GUIDE_CSV)
    files = st.file_uploader("Archivos CSV", type="csv", accept_multiple_files=True)
    label = st.text_input("Etiqueta para estos archivos (opcional)", placeholder="p. ej. ShipPropulsion")
    merge_csv = st.toggle("Combinar con los datos ya cargados", value=raw is not None, disabled=raw is None,
                          key="merge_csv")
    if files and st.button("Cargar CSV", type="primary"):
        try:
            df = data.from_csv(files, label)
        except Exception as e:
            st.error(f"No se pudieron leer los archivos: {e}")
        else:
            set_raw(data.merge(raw, df) if merge_csv else df)
            st.rerun()

raw = st.session_state.get("raw")
if raw is not None:
    st.divider()
    st.subheader(f"Datos cargados: {len(raw):,} artículos")
    st.dataframe(raw[["document_title", "publication_year", "publication_title", "document_identifier",
                      "article_citation_count", "query"]], hide_index=True, height=300)
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ Descargar CSV", csv_bytes(raw), "sota_raw.csv", "text/csv")
    c2.page_link("app_pages/clean.py", label="Siguiente: limpiar →", icon="🧹")
