import json

import numpy as np
import pandas as pd
import pytest
import requests

from sota import cleaning, data, ieee, text


def article(i, year=2020, cites=0, abstract=None, ctype="Journals"):
    return {
        "title": f"Title {i}", "publication_title": "IEEE Trans X", "publication_year": year,
        "abstract": abstract or f"Electric ship propulsion with battery storage number {i} and converters.",
        "pdf_url": f"https://ieeexplore.ieee.org/stamp/stamp.jsp?arnumber={i}", "content_type": ctype,
        "publisher": "IEEE", "article_number": str(i), "citing_paper_count": cites, "rank": i,
        "authors": {"authors": [{"full_name": "Ana Pérez", "affiliation": "Univ. X, Santiago, Chile"}]},
        "index_terms": {"ieee_terms": {"terms": ["Marine vehicles", "Batteries"]},
                        "author_terms": {"terms": ["ship", "ship"]}},
    }


class FakeResp:
    def __init__(self, payload, status=200):
        self.status_code, self._p, self.text = status, payload, json.dumps(payload)

    def json(self):
        return self._p


class FakeSession:
    """Serves a fixed corpus honoring start_record/max_records/start_year/end_year/content_type."""

    def __init__(self, corpus):
        self.corpus, self.calls = corpus, []

    def get(self, url, params, timeout):
        self.calls.append(params)
        docs = [a for a in self.corpus
                if params.get("start_year", 0) <= a["publication_year"] <= params.get("end_year", 9999)
                and params.get("content_type", a["content_type"]) == a["content_type"]]
        s, m = params.get("start_record", 1) - 1, params["max_records"]
        return FakeResp({"total_records": len(docs), "articles": docs[s:s + m]})


def client(corpus):
    return ieee.IEEEClient("SECRET", session=FakeSession(corpus), pause=0)


def test_paginates_by_relevance():
    c = client([article(i) for i in range(1, 451)])
    recs = c.search(ieee.Query("x"), 450, counts={None: 450})
    assert len(recs) == 450 and c.calls == 3


def test_newest_splits_years():
    corpus = [article(i, year=2000 + i % 25) for i in range(1, 501)]
    recs = client(corpus).search(ieee.Query("x", start_year=2000, end_year=2024), 50, "Más recientes",
                                 counts={None: 500})
    years = [a["publication_year"] for a in recs]
    assert len(recs) == 50 and years == sorted(years, reverse=True) and min(years) >= 2022


def test_cited_sorts_locally_and_types_are_proportional():
    corpus = [article(i, cites=i, ctype="Journals" if i % 4 else "Conferences") for i in range(1, 201)]
    c = client(corpus)
    counts = c.counts(ieee.Query("x"), ["Journals", "Conferences"])
    assert counts == {"Journals": 150, "Conferences": 50}
    recs = c.search(ieee.Query("x"), 40, "Más citados", counts=counts)
    assert len(recs) == 40 and recs[0]["citing_paper_count"] == 200
    assert sum(a["content_type"] == "Conferences" for a in recs) == 10


def test_errors_never_leak_key():
    class Boom:
        def get(self, url, params, timeout):
            raise requests.ConnectionError(f"failed {url}?apikey={params['apikey']}")

    with pytest.raises(ieee.IEEEError) as e:
        ieee.IEEEClient("SECRET", session=Boom(), pause=0).validate()
    assert "SECRET" not in str(e.value) and e.value.__cause__ is None
    assert "SECRET" not in repr(ieee.IEEEClient("SECRET"))

    class Forbidden:
        def get(self, url, params, timeout):
            return FakeResp({}, 403)

    with pytest.raises(ieee.IEEEError, match="inválida"):
        ieee.IEEEClient("SECRET", session=Forbidden(), pause=0).validate()


def test_from_api_maps_columns_and_dedupes():
    recs = [article(1), article(2), article(3, abstract=article(1)["abstract"], cites=5), article(4, abstract="short")]
    df = data.from_api(recs, "q")
    assert list(df.columns) == data.COLUMNS + data.EXTRA
    assert len(df) == 2  # 3 duplicates 1's abstract (keeps the most cited), 4 has no real abstract
    assert set(df["id"]) == {"2", "3"}
    row = df.iloc[0]
    assert row["ieee_terms"] == "Marine vehicles; Batteries" and row["author_keywords"] == "ship"
    assert row["document_identifier"] == "IEEE Journals" and row["funding_information"] == "Unknown"
    assert data.doc_type(df).iloc[0] == "Journals"
    assert df.loc[0, "html_url"] is None or str(df.loc[0, "html_url"]).startswith("https://")


def test_from_csv_manual_export(tmp_path):
    p = tmp_path / "export.csv"
    pd.DataFrame({"Document Title": ["A ship"], "Abstract": ["x" * 50], "Publication Year": [2021],
                  "PDF Link": ["https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=123"],
                  "Document Identifier": ["IEEE Conferences"]}).to_csv(p, index=False)
    df = data.from_csv([p])
    assert df.loc[0, "id"] == "123" and data.doc_type(df).iloc[0] == "Conferences"
    assert df.loc[0, "html_url"] == "https://ieeexplore.ieee.org/document/123/"


def test_rules_syntax_and_overrides():
    df = pd.DataFrame({"id": list("abcde"), "publication_year": [2020, 2020, 2020, 2010, 2020],
                       "document_title": ["Blood vessel imaging", "Ship propulsion", "Plasmatic flow",
                                          "Electric ferry", "Cardiovascular ship"],
                       "abstract": ["", "electric motor drive", "", "battery", "electric"],
                       "ieee_terms": "", "author_keywords": "", "mesh_terms": ""})
    r = cleaning.Rules(exclude_terms=["blood vessel", "plasma*", "cardio*"], require_terms=["electric*", "batter*"],
                       min_year=2015, keep_ids=["e"])
    reason = cleaning.apply(df, r)
    assert reason.tolist() == ["término: blood vessel", "", "término: plasmatic", "año < 2015", ""]
    r2 = cleaning.Rules.from_json(r.to_json())
    assert r2 == r


def test_text_pipeline():
    topics = ["ship battery propulsion electric motor", "heart blood vessel artery medical imaging"]
    df = pd.DataFrame({"document_title": [f"{topics[i % 2]} study {i}" for i in range(40)],
                       "abstract": [topics[i % 2] * 3 for i in range(40)], "ieee_terms": "", "author_keywords": "",
                       "mesh_terms": "", "publication_year": [2000 + i % 20 for i in range(40)]})
    v = text.vectorize(df, {"vessel": "ship"})
    labels = text.cluster(v.Z, 2)
    assert len(set(labels[::2])) == 1 and labels[0] != labels[1]
    summ = text.cluster_summary(v, labels, df)
    assert set(summ["cluster"]) == {1, 2}  # shown from 1
    groups = text.split(v, np.arange(40))
    assert sum(map(len, groups)) == 40 and len(groups) >= 2
    leaf = np.arange(40)
    while len(leaf) > 1:  # drill down always ends at a single doc
        leaf = text.split(v, leaf)[0]
    assert len(text.group_terms(v, groups)[0]) == 4
    sim = text.similar(v, ["electric ship"])
    assert np.argmax(sim[0]) % 2 == 0
    assert text.clean("Vessels and ships", {"vessel": "ship"}) == "ship ship"


def test_stable_layouts():
    from sota import viz
    rects = viz.squarify([50, 25, 15, 10], 0, 0, 100, 60)
    assert [round(w * h) for _, _, w, h in rects] == [3000, 1500, 900, 600]
    Z = np.random.RandomState(1).normal(size=(60, 5))
    lab = text.cluster(Z, 4)
    assert (np.diff(np.bincount(lab)) <= 0).all()  # T1 = largest topic
    assert (lab == text.cluster(Z, 4)).all()


def test_vectors_roundtrip_and_chile():
    df = pd.DataFrame({"document_title": [f"ship battery {i}" for i in range(30)],
                       "abstract": ["electric propulsion converter " * 3, "blood vessel imaging " * 3] * 15, "ieee_terms": "",
                       "author_keywords": "", "mesh_terms": "",
                       "author_affiliations": ["Universidad de Chile, Santiago, Chile", "MIT, USA", "Chilean X"] * 10})
    v = text.vectorize(df)
    w = text.unpack_vectors(text.pack_vectors(v))
    assert w.X.shape == v.X.shape and np.allclose(w.embed(["ship"]), v.embed(["ship"]), atol=1e-2)
    assert data.chile(df).tolist()[:3] == [True, False, False]


def test_geo_affiliations():
    from sota import geo
    assert geo.parse("Dept. of EE, Universidad Técnica Federico Santa María, Valparaíso, Chile")[1:3] == ("Valparaiso", "CL")
    assert geo.parse("School of EE, Southeast University, Nanjing 210096, P.R. China")[:3] == (
        "Southeast University", "Nanjing", "CN")
    assert geo.parse("Center for Power Electronics, Blacksburg, VA, USA")[2] == "US"
    assert geo.parse("Unknown") is None
    df = pd.DataFrame({"author_affiliations": [
        "Universidad de Chile, Santiago, Chile; MIT, Cambridge, MA, USA",
        "Universidad de Chile, Santiago, Chile",
        "Tsinghua University, Beijing, China"]})
    aff = geo.affiliations(df)
    inst = geo.institutions(aff)
    assert inst.iloc[0]["institution"] == "Universidad de Chile" and inst.iloc[0]["docs"] == 2
    assert geo.country_counts(aff)["Chile"] == 2 and geo.country_name("DE") == "Alemania"
    assert geo.parse("Universidad de Sevilla, Sevilla, España")[2] == "ES"
    assert sorted(["Nueva Zelanda", "Níger", "Ñandú", "Nigeria"], key=geo.es_key) == ["Níger", "Nigeria", "Nueva Zelanda", "Ñandú"] and geo.article_countries(aff, 3)[0] == {"CL", "US"}


def test_advanced_search_rows():
    assert ieee.qualify("submarine OR AUV", "Abstract") == '"Abstract":submarine OR "Abstract":AUV'
    assert ieee.qualify("electric ship", "Abstract") == '"Abstract":electric AND "Abstract":ship'
    assert ieee.qualify('(a or "b c") not d*', "X") == '("X":a OR "X":"b c") NOT "X":d*'
    q = ieee.build_query([("NOT", "submarine OR AUV", "Abstract"), ("AND", "charging", "Todos los metadatos"),
                          ("OR", "  ", "Abstract"), ("NOT", "cable", "Título del documento")])
    assert q == ('(("Abstract":submarine OR "Abstract":AUV) AND ("All Metadata":charging)) '
                 'NOT ("Document Title":cable)')
    assert ieee.build_query([("AND", "", "Abstract")]) == ""


def test_survey_issue_and_submit():
    from sota import survey

    title, body = survey.issue({"edad": "25 a 34", "sector": "Energía", "usos": ["Docencia"], "mensaje": "",
                                "genero": None})
    assert title == "Encuesta: Energía · 25 a 34" and "Docencia" in body and "genero" not in body
    title, body = survey.issue({"mensaje": "¿Hay un SOTA de hidrógeno?\nGracias", "correo": "a@b.cl"})
    assert title.startswith("❓ ¿Hay un SOTA") and "> Gracias" in body and "contacten" in body

    sent = {}

    class S:
        def request(self, method, url, timeout, json, headers):
            sent.update(url=url, json=json, auth=headers["Authorization"])
            return FakeResp({}, 201)

    survey.submit("me/private", "TOKEN", {"edad": "18 a 24"}, session=S())
    assert sent["url"].endswith("/repos/me/private/issues") and sent["auth"] == "Bearer TOKEN"
