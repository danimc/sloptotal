"""A request can name the engines to run; the cache never mixes subsets and full reports.

Fake engines stand in for the models so this runs in CI: what is under test is
which engines run and which cached report a request may be served.
"""

import asyncio

import pytest
from fastapi.testclient import TestClient

from app import analyzer
from app.analyzer import SUBSET_TAG, _analyze_text_inner, select_engines
from app.cache import compute_text_hash
from app.database import get_report_by_hash, init_database
from app.main import app
from app.schemas import EngineResult, Verdict

TEXT = "Un texto de prueba lo bastante largo para pasar el minimo de caracteres de la API. " * 3


class FakeEngine:
    def __init__(self, name: str, score: float = 0.2):
        self.name = name
        self.description = ""
        self.score = score
        self.calls = 0

    def analyze(self, text: str) -> EngineResult:
        self.calls += 1
        return EngineResult(
            engine_name=self.name,
            score=self.score,
            verdict=list(Verdict)[0],
            details="ok",
        )


@pytest.fixture
def engines(monkeypatch):
    asyncio.run(init_database())
    fakes = [
        ("alpha_key", FakeEngine("Alpha")),
        ("beta_key", FakeEngine("Beta")),
        ("gamma_key", FakeEngine("Gamma")),
    ]
    monkeypatch.setattr(analyzer, "_engines", fakes)
    monkeypatch.setattr(analyzer, "CACHE_ENABLED", True)
    return fakes


def names(report):
    return sorted(r.engine_name for r in report.engine_results)


def calls(fakes):
    return {key: eng.calls for key, eng in fakes}


def fresh(tag: str) -> str:
    return f"{tag} " + TEXT


def test_select_engines_accepts_names_and_keys(engines):
    assert [k for k, _ in select_engines(["Gamma", "alpha_key"])] == ["alpha_key", "gamma_key"]
    assert len(select_engines(None)) == 3


def test_select_engines_rejects_unknown_and_empty(engines):
    with pytest.raises(ValueError) as e:
        select_engines(["Alpha", "Nope"])
    assert "Nope" in str(e.value) and "Alpha, Beta, Gamma" in str(e.value)
    with pytest.raises(ValueError):
        select_engines([])


def test_subset_runs_only_those_engines(engines):
    async def main():
        report = await _analyze_text_inner(
            fresh("subset"), "text", "", selected=select_engines(["Beta"]), subset=True
        )
        assert names(report) == ["Beta"]
        assert calls(engines) == {"alpha_key": 0, "beta_key": 1, "gamma_key": 0}

    asyncio.run(main())


def test_full_still_runs_every_engine(engines):
    async def main():
        report = await _analyze_text_inner(fresh("full"), "text", "")
        assert names(report) == ["Alpha", "Beta", "Gamma"]
        assert calls(engines) == {"alpha_key": 1, "beta_key": 1, "gamma_key": 1}

    asyncio.run(main())


def test_cached_full_report_serves_a_subset_filtered(engines):
    async def main():
        text = fresh("full then subset")
        full = await _analyze_text_inner(text, "text", "")
        sub = await _analyze_text_inner(
            text, "text", "", selected=select_engines(["Alpha", "Gamma"]), subset=True
        )
        assert names(sub) == ["Alpha", "Gamma"]
        assert sub.id == full.id
        assert calls(engines) == {"alpha_key": 1, "beta_key": 1, "gamma_key": 1}

    asyncio.run(main())


def test_subset_report_is_never_served_to_a_full_request(engines):
    async def main():
        text = fresh("subset then full")
        sub = await _analyze_text_inner(
            text, "text", "", selected=select_engines(["Alpha"]), subset=True
        )
        full = await _analyze_text_inner(text, "text", "")
        assert full.id != sub.id
        assert names(full) == ["Alpha", "Beta", "Gamma"]
        assert calls(engines)["alpha_key"] == 2

    asyncio.run(main())


def test_subset_does_not_shadow_a_cached_full_report(engines):
    async def main():
        text = fresh("shadow")
        full = await _analyze_text_inner(text, "text", "")
        await _analyze_text_inner(text, "text", "", selected=select_engines(["Beta"]), subset=True)
        again = await _analyze_text_inner(text, "text", "")
        assert again.id == full.id
        assert calls(engines) == {"alpha_key": 1, "beta_key": 1, "gamma_key": 1}

    asyncio.run(main())


def test_subset_report_is_stored_apart_from_the_calibration_tag(engines):
    async def main():
        text = fresh("tag")
        sub = await _analyze_text_inner(
            text, "text", "", selected=select_engines(["Beta"]), subset=True
        )
        h = compute_text_hash(text)
        assert (await get_report_by_hash(h, SUBSET_TAG)).id == sub.id
        assert await get_report_by_hash(h, analyzer.CALIBRATION_VERSION) is None

    asyncio.run(main())


def test_endpoint_lists_valid_engines_on_unknown_name(engines):
    client = TestClient(app)
    r = client.post("/api/analyze", json={"text": TEXT, "engines": ["Nope"]})
    assert r.status_code == 400
    assert "Nope" in r.json()["error"] and "Alpha" in r.json()["error"]
    r = client.post("/api/analyze", json={"text": TEXT, "engines": []})
    assert r.status_code == 400


def test_endpoint_runs_the_subset(engines):
    client = TestClient(app)
    r = client.post("/api/analyze", json={"text": fresh("http"), "engines": ["Gamma"]})
    assert r.status_code == 200, r.text
    assert [e["engine_name"] for e in r.json()["engine_results"]] == ["Gamma"]
    assert calls(engines) == {"alpha_key": 0, "beta_key": 0, "gamma_key": 1}
