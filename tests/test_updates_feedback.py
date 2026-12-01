"""Updates (pedido 41) and beta feedback (pedido 42)."""

import json
import zipfile

from fea3d import __version__
from fea3d.feedback import system_info, write_feedback
from fea3d.updates import check, newer, version_key


def test_version_order():
    assert __version__ == "1.0.0"
    order = ["1.0.0.dev0", "1.0.0rc1", "1.0.0", "1.0.1", "1.9", "1.10.2", "2.0"]
    assert sorted(order, key=version_key) == order


def test_newer_release_from_the_feed(tmp_path):
    assert newer({"version": "1.0.1", "url": "u"}, "1.0.0").version == "1.0.1"
    assert newer({"version": "1.0.0"}, "1.0.0") is None
    feed = tmp_path / "feed.json"
    feed.write_text(json.dumps({"version": "1.2.0", "url": "https://x/FEA3D.dmg", "notes": "n"}))
    release = check(feed.as_uri(), current="1.0.0")
    assert release.url == "https://x/FEA3D.dmg"
    assert check((tmp_path / "missing.json").as_uri()) is None  # offline: quietly nothing
    assert check("") is None


def test_feedback_zip(tmp_path):
    results = tmp_path / "res"
    results.mkdir()
    (results / "results.yaml").write_text("safety_factor: 2\n")
    path = write_feedback(tmp_path / "out", "The legend covers the part.", "log line", results)
    with zipfile.ZipFile(path) as archive:
        assert sorted(archive.namelist()) == [
            "feedback.txt",
            "log.txt",
            "results.yaml",
            "system.json",
        ]
        assert archive.read("feedback.txt").decode() == "The legend covers the part."
    assert system_info()["fea3d"] == "1.0.0"


def test_download_the_installer(tmp_path):
    from fea3d.updates import Release, download

    source = tmp_path / "FEA3D-1.0.1.dmg"
    source.write_bytes(b"disk image")
    path = download(Release("1.0.1", source.as_uri()), tmp_path / "Downloads")
    assert path.name == "FEA3D-1.0.1.dmg"
    assert path.read_bytes() == b"disk image"
