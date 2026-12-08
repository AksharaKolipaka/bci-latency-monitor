"""Cloud runtime checks that require no historical research archive."""
import subprocess

from streamlit.testing.v1 import AppTest

from experiments.runtime_study import environment


def test_environment_capture_survives_missing_sysctl(monkeypatch):
    def unavailable(*args, **kwargs):
        raise FileNotFoundError("sysctl is unavailable")

    monkeypatch.setattr(subprocess, "run", unavailable)
    manifest = environment()
    assert manifest["python"]
    assert manifest["packages"]["numpy"]
    assert all(query["value"] is None and "sysctl" in query["error"]
               for query in manifest["cpu_queries"].values())


def test_optional_diagnostics_without_research_archive(monkeypatch, tmp_path):
    from src.education import study_page

    monkeypatch.setattr(study_page, "ROOT", tmp_path)
    app = AppTest.from_string(
        "from src.education.study_page import diagnostics\ndiagnostics()"
    ).run()
    assert not app.exception
    assert "unavailable on this deployment" in app.info[0].value
    assert not app.button
