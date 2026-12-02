import re

import streamlit as st

from sota import geo, survey

st.title("Conversemos")
st.caption("Queremos saber quién usa SOTA Explorer y qué temas te interesan. Toma 1 minuto y todas las "
           "preguntas son opcionales.")


def target() -> tuple[str, str] | None:
    """(private repo, token) from secrets, or None when the survey is not configured on this server."""
    try:
        cfg, gh = dict(st.secrets.get("survey", {})), dict(st.secrets.get("github", {}))
    except Exception:  # no secrets file (local run)
        return None
    token = cfg.get("token") or gh.get("token")
    return (cfg["repo"], token) if cfg.get("repo") and token else None


if st.session_state.get("survey_sent"):
    st.success("¡Gracias! Recibimos tus respuestas." + (" Te escribiremos pronto." if st.session_state.survey_sent == "contact"
                                                       else ""))
    st.page_link("app_pages/gallery.py", label="Ver SOTA publicados", icon="📚")
    st.stop()

countries = sorted((n for n in geo.countries()["es"] if n != "Chile"), key=geo.es_key)
pick = dict(index=None, placeholder="Elige una opción")
a = {}

with st.container(border=True):
    st.markdown("##### Sobre ti")
    c1, c2 = st.columns(2)
    a["edad"] = c1.selectbox("Rango de edad", survey.AGES, **pick)
    a["genero"] = c2.selectbox("Género", survey.GENDERS, **pick)
    a["pais"] = c1.selectbox("País", ["Chile", *countries], **pick)
    if a["pais"] == "Chile":
        a["region"] = c2.selectbox("Región", survey.CL_REGIONS, **pick)
    a["formacion"] = c1.selectbox("Nivel de formación", survey.EDUCATION, **pick)

with st.container(border=True):
    st.markdown("##### Tu trabajo")
    c1, c2 = st.columns(2)
    a["ocupacion"] = c1.selectbox("¿A qué te dedicas?", survey.OCCUPATIONS, **pick)
    a["sector"] = c2.selectbox("Sector productivo", survey.SECTORS, **pick)
    a["usos"] = st.multiselect("¿Para qué usarías SOTA Explorer?", survey.USES, placeholder="Puedes elegir varias")
    a["como_conocio"] = st.selectbox("¿Cómo conociste la app?", survey.SOURCES, **pick)

with st.container(border=True):
    st.markdown("##### Tus dudas e ideas")
    a["mensaje"] = st.text_area(
        "Escribe lo que quieras: preguntas sobre la app o sobre un tema, SOTAs que te gustaría ver, ideas para "
        "colaborar…", max_chars=survey.MAX_TEXT, height=140,
        placeholder="p. ej. ¿Se puede hacer un SOTA de hidrógeno verde en puertos? Me interesa colaborar en…")
    contact = st.toggle("Quiero que me contacten")
    if contact:
        c1, c2 = st.columns(2)
        a["nombre"] = c1.text_input("Nombre", max_chars=100)
        a["correo"] = c2.text_input("Correo", max_chars=150)
        a["organizacion"] = c1.text_input("Organización (opcional)", max_chars=150)

st.caption(":material/lock: Tus respuestas no se publican: solo las lee el equipo de SOTA Explorer para entender "
           "quién usa la app y responder tus dudas. Sin correo, son anónimas.")
ok = not contact or st.checkbox("Acepto que usen mi nombre y correo solo para contactarme sobre SOTA Explorer.")

dest = target()
if dest is None:
    st.info("La encuesta no está configurada en este servidor (falta `[survey]` en *secrets*).")
if st.button("Enviar", type="primary", icon=":material/send:", disabled=dest is None):
    filled = {k: v for k, v in a.items() if v not in (None, "", [])}
    if not filled:
        st.warning("Responde al menos una pregunta o escríbenos algo.")
    elif contact and not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", a.get("correo", "").strip()):
        st.warning("Revisa tu correo: no parece válido.")
    elif not ok:
        st.warning("Para contactarte necesitamos que aceptes el uso de tu nombre y correo.")
    else:
        try:
            with st.spinner("Enviando…"):
                survey.submit(*dest, filled)
        except survey.SurveyError as e:
            st.error(str(e))
        else:
            st.session_state.survey_sent = "contact" if contact else "anon"
            st.rerun()
