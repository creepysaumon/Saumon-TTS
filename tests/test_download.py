"""Téléchargements : reprise, empreinte, place sur le disque, avancement."""

import hashlib
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from saumon_tts import download, light

DATA = bytes(range(256)) * 30000  # 7,7 Mo : assez gros pour l'avancement
SHA = hashlib.sha256(DATA).hexdigest()


@pytest.fixture
def site(monkeypatch):
    """Site local qui sait reprendre, et coupe la connexion après `cuts` octets (un par demande)."""
    state = SimpleNamespace(cuts=[], ranges=[], headers=[], resume=True, status=None)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            asked = self.headers.get("Range")
            state.ranges.append(asked)
            state.headers.append(dict(self.headers))
            if state.status:
                self.send_error(state.status)
                return
            start = int(asked[6:-1]) if asked and state.resume else 0
            if start >= len(DATA):
                self.send_error(416)
                return
            body = DATA[start:]
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body[: state.cuts.pop(0)] if state.cuts else body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state.url = f"http://127.0.0.1:{server.server_port}/modele.bin"
    state.waits = []
    monkeypatch.setattr(download, "time", SimpleNamespace(sleep=state.waits.append))
    monkeypatch.setattr(download, "on_progress", None)
    yield state
    server.shutdown()
    server.server_close()


def test_resumes_after_a_cut(site, tmp_path):
    site.cuts = [3_000_000, 1_000_000]
    download.fetch(site.url, tmp_path / "m.bin", SHA, len(DATA))
    assert (tmp_path / "m.bin").read_bytes() == DATA
    assert site.ranges == [None, "bytes=3000000-", "bytes=4000000-"] and site.waits == [2, 2]
    assert [p.name for p in tmp_path.iterdir()] == ["m.bin"]


def test_resumes_after_the_app_was_closed(site, tmp_path):
    site.cuts = [2_000_000] + [0] * 4
    with pytest.raises(download.DownloadError):
        download.fetch(site.url, tmp_path / "m.bin", SHA, len(DATA))
    assert not (tmp_path / "m.bin").exists()
    site.ranges.clear()
    download.fetch(site.url, tmp_path / "m.bin", SHA, len(DATA))
    assert site.ranges == ["bytes=2000000-"] and (tmp_path / "m.bin").read_bytes() == DATA


def test_site_that_cannot_resume(site, tmp_path):
    site.resume, site.cuts = False, [3_000_000]
    download.fetch(site.url, tmp_path / "m.bin", SHA, len(DATA))
    assert (tmp_path / "m.bin").read_bytes() == DATA


@pytest.mark.parametrize("junk", [b"x" * 1000, b"x" * len(DATA), b"x" * (len(DATA) + 5)])
@pytest.mark.parametrize("size", [0, len(DATA)])
def test_damaged_piece_is_thrown_away(site, tmp_path, junk, size):
    dest = tmp_path / "m.bin"
    download.part_path(dest, SHA).write_bytes(junk)
    download.fetch(site.url, dest, SHA, size)
    assert dest.read_bytes() == DATA


def test_wrong_file_is_refused(site, tmp_path):
    with pytest.raises(download.DownloadError, match="incomplet"):
        download.fetch(site.url, tmp_path / "m.bin", "0" * 64, len(DATA))
    assert list(tmp_path.iterdir()) == [] and len(site.ranges) == 1


def test_missing_file_is_not_asked_again(site, tmp_path):
    site.status = 404
    with pytest.raises(download.DownloadError, match="plus sur le site"):
        download.fetch(site.url, tmp_path / "m.bin", SHA, len(DATA))
    assert len(site.ranges) == 1 and site.waits == []


def test_no_connection_fails_at_once(tmp_path, site):
    with pytest.raises(download.DownloadError):
        download.fetch("http://127.0.0.1:9/rien", tmp_path / "m.bin", SHA, len(DATA))
    assert site.waits == []


def test_never_sends_a_token(site, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    download.fetch(site.url, tmp_path / "m.bin", SHA)
    assert not any("secret" in str(h) or "Authorization" in h for h in site.headers)


def test_progress(site, tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(download, "on_progress", lambda p, total: seen.append((p, total)))
    download.fetch(site.url, tmp_path / "m.bin", SHA, len(DATA))
    shown = [p for p, _ in seen[:-1]]
    assert seen[-1] == (None, 0) and shown == sorted(set(shown)) and len(shown) > 3 and shown[-1] == 99
    assert seen[0][1] == len(DATA)


def test_full_disk_is_announced_before_downloading(site, tmp_path, monkeypatch):
    monkeypatch.setattr(download.shutil, "disk_usage", lambda p: SimpleNamespace(free=2_000_000_000))
    files = [download.File("a.bin", 1_500_000_000, SHA), download.File("b.bin", 1_000_000_000, SHA)]
    with pytest.raises(download.DownloadError, match=r"2\.8 Go libres, il en reste 2\.0"):
        download.fetch_all(site.url, files, tmp_path / "modele")
    assert site.ranges == []


# --------------------------------------------------------------------------- moteur léger incomplet
@pytest.fixture
def runtime(tmp_path, monkeypatch):
    """Archive llama.cpp locale : le serveur, ses bibliothèques, un outil inutile."""
    monkeypatch.undo()  # les vraies fonctions
    names = [light._server_name(), "ggml-rpc.dll", "llama-bench-impl.dll", "llama-bench.exe", "llama-server-impl.dll"]
    names += [f"ggml-{i}.dll" for i in range(10)]
    archive = tmp_path / "llama.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for name in names:
            z.writestr(name, "programme " + name)
    monkeypatch.setattr(light, "MODEL_DIR", tmp_path / "qwen")
    monkeypatch.setattr(light, "RUNTIME_URL", tmp_path.as_uri() + "/")
    monkeypatch.setattr(light, "_installed_at", float("-inf"))
    entry = ("llama.zip", hashlib.sha256(archive.read_bytes()).hexdigest())
    monkeypatch.setattr(light, "RUNTIMES", dict.fromkeys(light.RUNTIMES, entry))
    light.ensure_runtime_downloaded()
    light._installed_at = float("-inf")
    return tmp_path / "qwen" / f"llama-{light.RUNTIME_VERSION}"


@pytest.mark.parametrize("damage", ["server", "library", "truncated"])
def test_incomplete_runtime_is_repaired(runtime, damage):
    victim = runtime / (light._server_name() if damage == "server" else "ggml-3.dll")
    victim.write_text("") if damage == "truncated" else victim.unlink()
    assert light.ensure_runtime_downloaded().is_file()
    assert victim.read_text() == "programme " + victim.name


def test_useless_tools_may_be_removed_by_the_antivirus(runtime, monkeypatch):
    for name in ("ggml-rpc.dll", "llama-bench.exe", "llama-bench-impl.dll"):
        (runtime / name).unlink()
    monkeypatch.setattr(light, "_download", lambda *a: pytest.fail("retéléchargé"))
    light.ensure_runtime_downloaded()


def test_file_removed_again_is_explained(runtime, monkeypatch):
    (runtime / light._server_name()).unlink()
    light.ensure_runtime_downloaded()
    (runtime / light._server_name()).unlink()
    monkeypatch.setattr(light, "_download", lambda *a: pytest.fail("retéléchargé à chaque message"))
    with pytest.raises(download.DownloadError, match="antivirus"):
        light.ensure_runtime_downloaded()


def test_runtime_installed_by_an_older_version(runtime, monkeypatch):
    (runtime / light.RUNTIME_LIST).unlink()
    monkeypatch.setattr(light, "_download", lambda *a: pytest.fail("retéléchargé"))
    assert light.ensure_runtime_downloaded().is_file()


def test_truncated_model_is_downloaded_again(tmp_path, monkeypatch):
    monkeypatch.undo()
    monkeypatch.setattr(light, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(light, "MODEL_SIZES", dict.fromkeys(light.MODEL_FILES, 4))
    asked = []
    monkeypatch.setattr(light, "_download", lambda url, dest, sha: asked.append(dest.name) or dest.write_bytes(b"abcd"))
    (tmp_path / light.MODEL_FILE).write_bytes(b"ab")
    (tmp_path / light.CODEC_FILE).write_bytes(b"abcd")
    light.ensure_model_downloaded()
    assert asked == [light.MODEL_FILE]


def test_every_model_has_a_fixed_version():
    from saumon_tts import classic, expressive

    files = [*expressive.MODEL_FILES, *(f for _, _, fs in classic.MODEL_REPOS for f in fs)]
    assert all(len(f.sha256) == 64 and f.size > 0 for f in files)
    assert all(len(rev) == 40 for rev in (expressive.REVISION, *(r for _, r, _ in classic.MODEL_REPOS)))
