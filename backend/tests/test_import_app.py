from __future__ import annotations


def test_import_app():
    from app.main import app

    assert app.title
