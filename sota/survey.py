"""Short user survey ("Conversemos"). Each answer becomes an issue in a PRIVATE GitHub repo, so the answers never
land in the public app repo. The issues are created with the owner's own token, and GitHub does not notify you of
your own actions: to get an email per answer, turn on "Include your own updates" (GitHub → Settings →
Notifications → Email), or use a token from a separate bot account that is a collaborator on the repo.

Configure in .streamlit/secrets.toml:
    [survey]
    repo = "owner/private-repo"
    token = "..."   # fine-grained token with Issues: read/write on that repo (falls back to [github].token)
"""
from __future__ import annotations

import datetime as dt
import json

import requests

AGES = ["Menos de 18", "18 a 24", "25 a 34", "35 a 44", "45 a 54", "55 a 64", "65 o más"]
GENDERS = ["Mujer", "Hombre", "Otro / no binario", "Prefiero no decir"]
OCCUPATIONS = ["Estudiante de pregrado", "Estudiante de posgrado", "Académico/a o investigador/a",
               "Profesional en una empresa", "Emprendedor/a o independiente", "Funcionario/a público/a", "Otra"]
SECTORS = ["Energía", "Transporte marítimo y puertos", "Acuicultura y pesca", "Electromovilidad y transporte",
           "Minería", "Industria y manufactura", "Tecnología y software", "Educación e investigación",
           "Gobierno y regulación", "Consultoría", "Otro"]
EDUCATION = ["Enseñanza media", "Técnico", "Universitaria", "Magíster", "Doctorado"]
SOURCES = ["Seminario de electromovilidad marítima (Valdivia)", "Un colega o profesor/a", "Redes sociales",
           "Búsqueda en internet", "Otro"]
USES = ["Tesis o investigación", "Un proyecto en mi empresa", "Vigilancia tecnológica", "Docencia",
        "Postular a fondos o proyectos", "Curiosidad"]
CL_REGIONS = ["Arica y Parinacota", "Tarapacá", "Antofagasta", "Atacama", "Coquimbo", "Valparaíso",
              "Metropolitana", "O'Higgins", "Maule", "Ñuble", "Biobío", "La Araucanía", "Los Ríos", "Los Lagos",
              "Aysén", "Magallanes"]

LABELS = {"edad": "Edad", "genero": "Género", "pais": "País", "region": "Región", "ocupacion": "Ocupación",
          "sector": "Sector productivo", "formacion": "Formación", "como_conocio": "Cómo conoció la app",
          "usos": "Para qué la usaría", "mensaje": "Dudas o ideas", "nombre": "Nombre", "correo": "Correo",
          "organizacion": "Organización"}
MAX_TEXT = 3000


class SurveyError(RuntimeError):
    pass


def issue(answers: dict) -> tuple[str, str]:
    """(title, markdown body) for one answer. The body ends with a JSON block for later analysis."""
    a = {k: v for k, v in answers.items() if v not in (None, "", [])}
    msg = str(a.get("mensaje", "")).strip()
    if msg:
        title = "❓ " + (msg[:70] + "…" if len(msg) > 70 else msg).replace("\n", " ")
    else:
        title = "Encuesta: " + (" · ".join(str(a[k]) for k in ("ocupacion", "sector", "edad") if k in a) or "sin datos")
    lines = [f"- **{LABELS.get(k, k)}:** {', '.join(v) if isinstance(v, list) else v}"
             for k, v in a.items() if k != "mensaje"]
    body = "\n".join(lines)
    if msg:
        body += "\n\n### Dudas o ideas\n\n" + "\n".join("> " + ln for ln in msg.splitlines())
    if a.get("correo"):
        body += "\n\n✉️ **Quiere que le contacten.**"
    body += "\n\n```json\n" + json.dumps(a | {"fecha": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")},
                                         ensure_ascii=False) + "\n```"
    return title, body


def submit(repo: str, token: str, answers: dict, session: requests.Session | None = None) -> None:
    title, body = issue(answers)
    try:
        r = (session or requests).request(
            "POST", f"https://api.github.com/repos/{repo}/issues", timeout=30, json={"title": title, "body": body},
            headers={"Accept": "application/vnd.github+json", "Authorization": f"Bearer {token}"})
    except requests.RequestException as e:
        raise SurveyError(f"No se pudo conectar ({type(e).__name__}). Intenta de nuevo en un rato.") from None
    if r.status_code != 201:
        raise SurveyError(f"No se pudo guardar tu respuesta (GitHub respondió {r.status_code}).")
