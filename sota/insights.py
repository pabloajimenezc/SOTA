"""Plain-language highlights of a SOTA ("en 30 segundos"): computed from the data, no AI."""
from __future__ import annotations

import numpy as np
import pandas as pd

from sota import geo


def _topic(name: str) -> str:
    """'T3: battery, cell, fuel' -> 'battery, cell, fuel'."""
    return name.split(": ", 1)[-1]


def highlights(d: pd.DataFrame, labels: np.ndarray, names: dict[int, str], aff: pd.DataFrame,
               country: str = "", recent: int = 5) -> list[str]:
    """Markdown sentences for the filtered articles `d` (labels aligned with d's rows)."""
    out = []
    years = d["publication_year"].dropna().astype(int)
    if len(years):
        last = int(years.max())
        share = (years > last - recent).mean() * 100
        peak = years.value_counts().idxmax()
        out.append(f"**{len(d):,} artículos** entre {years.min()} y {last}. El **{share:.0f}%** es de los últimos "
                   f"{recent} años y el año con más publicaciones fue **{peak}**.")

    sizes = pd.Series(labels).value_counts()
    top = [f"*{_topic(names[t])}* ({n:,})" for t, n in sizes.head(3).items()]
    if top:
        out.append("Temas más grandes: " + "; ".join(top) + ".")

    if len(years) and labels.size:
        yr = d["publication_year"].to_numpy()
        new = yr > (years.max() - recent)
        if new.any() and (~new).any():
            growth = {t: (labels[new] == t).mean() - (labels[~new] == t).mean()
                      for t in sizes.index if sizes[t] >= 10}
            if growth and max(growth.values()) > 0:
                t = max(growth, key=growth.get)
                out.append(f"El tema que **más crece** es *{_topic(names[t])}*: pasó de "
                           f"{(labels[~new] == t).mean() * 100:.0f}% a {(labels[new] == t).mean() * 100:.0f}% "
                           f"de los artículos en los últimos {recent} años.")

    if len(aff):
        cc = geo.country_counts(aff)
        if len(cc):
            out.append("Países que más publican: " + ", ".join(f"**{c}** ({n:,})" for c, n in cc.head(3).items()) + ".")
            if country and country not in cc.head(3).index:
                n = int(cc.get(country, 0))
                out.append(f"**{country}** aparece en {n:,} artículo{'s' if n != 1 else ''}"
                           + (" (puesto " + str(list(cc.index).index(country) + 1) + ")." if n else "."))
        inst = geo.institutions(aff)
        if len(inst):
            r = inst.iloc[0]
            out.append(f"Institución con más artículos: **{r['institution']}** ({r['country']}, {r['docs']:,}).")

    if "article_citation_count" in d and d["article_citation_count"].notna().any():
        r = d.loc[d["article_citation_count"].idxmax()]
        title = str(r["document_title"])
        link = f"[{title}]({r['html_url']})" if str(r.get("html_url", "")).startswith("http") else title
        out.append(f"El más citado: {link} ({int(r['publication_year'])}, {int(r['article_citation_count']):,} citas).")

    venues = d["publication_title"].value_counts()
    if len(venues):
        out.append("Dónde se publica más: " + "; ".join(f"*{v}* ({n:,})" for v, n in venues.head(2).items()) + ".")
    return out


def example_queries(names: dict[int, str], labels: np.ndarray, n: int = 4) -> list[str]:
    """Search suggestions from the largest topics' key terms (used when a SOTA has no curated examples)."""
    sizes = pd.Series(labels).value_counts()
    out = []
    for t in sizes.index[:n]:
        terms = [w for w in _topic(names[t]).split(", ") if w]
        q = " ".join(dict.fromkeys(" ".join(terms[:2]).split()))  # dedupe words ("cold ironing, cold" -> "cold ironing")
        if q and q not in out:
            out.append(q)
    return out
