from auditus import __version__, main


def test_version() -> None:
    assert __version__ == "0.1.0-alpha.1"


def test_main_requires_command(monkeypatch) -> None:
    called = {}

    def fake_cli() -> None:
        called["ok"] = True

    monkeypatch.setattr("auditus.cli.main", fake_cli)
    main()
    assert called["ok"] is True
