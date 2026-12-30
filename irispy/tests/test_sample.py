import threading
from functools import partial
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler

import pytest

import sunpy

from irispy.data import sample


# parfive leaves its event loops open, and Python can clean one up in the thread of the server
@pytest.mark.filterwarnings("ignore:Exception ignored.*BaseEventLoop:pytest.PytestUnraisableExceptionWarning")
def test_sample_file_is_downloaded_once_and_from_the_mirror_when_needed(tmp_path, monkeypatch):
    folder = tmp_path / "samples"
    monkeypatch.delenv("SUNPY_SAMPLEDIR", raising=False)
    monkeypatch.setitem(sunpy.config["downloads"], "sample_dir", str(folder))
    (tmp_path / "mirror").mkdir()
    mirrored = tmp_path / "mirror" / "iris_l2_20211001_060925_3683602040_SJI_1330_t000.fits.gz"
    mirrored.write_bytes(b"abc")
    with ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=tmp_path)) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base_url = f"http://127.0.0.1:{server.server_port}"
        monkeypatch.setattr(sample, "_BASE_URLS", (f"{base_url}/missing/", f"{base_url}/mirror/"))
        assert sample.SJI_1330.read_bytes() == b"abc"
        with pytest.raises(RuntimeError, match=r"SJI_1400.*404"):
            _ = sample.SJI_1400
        server.shutdown()
    # The file on disk does not need the server.
    assert folder / mirrored.name == sample.SJI_1330
