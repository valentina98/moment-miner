"""A video loses its name to another file while a command reads it: what is found in
that file is never stored for the video."""
import os
import sqlite3

import pytest
from click.testing import CliRunner

from moment_miner import alongside, asr, batches, frames, indexer
from moment_miner.captions import CaptionCache
from moment_miner.cli import main
from moment_miner.manifest import Manifest

from .conftest import record_again, requires_ffmpeg, requires_unix
from .test_alongside import _both, _with, archive  # noqa: F401
from .test_batches import api  # noqa: F401
from .test_captions import CAPTION, Recording, _api, _bought, _indexed, _mm

pytestmark = requires_ffmpeg
WHY = "another file has this name since the run began"


def _give_name_away(video):
    """Its name goes to another video."""
    if not (moved := video.with_suffix(".moved")).exists():
        content = video.read_bytes()
        os.rename(video, moved)
        video.write_bytes(content)
        record_again(video)


def _renamed_before(monkeypatch, module, name, video):
    read = getattr(module, name)

    def renamed(*args, **kwargs):
        _give_name_away(video)
        return read(*args, **kwargs)

    monkeypatch.setattr(module, name, renamed)


def _index_noted_it(monkeypatch, tmp_path, video):
    """`mm index` ran in another window after the name was given away."""
    check = Manifest.check_still

    def after_the_scan(self, *args):
        Manifest(tmp_path / "data" / "manifest.db").scan(video.parent)
        check(self, *args)

    monkeypatch.setattr(Manifest, "check_still", after_the_scan)


@pytest.mark.parametrize("command, reply", [("caption", CAPTION), ("mark", "cut 1-10\nbest 1-10")])
@pytest.mark.parametrize("noted", [False, True])
def test_nothing_is_asked_about_a_file_that_took_the_name(
        tmp_path, synthetic_video, monkeypatch, command, reply, noted):
    _indexed(tmp_path, synthetic_video)
    if noted:
        _index_noted_it(monkeypatch, tmp_path, synthetic_video)
    _renamed_before(monkeypatch, indexer, "extract_stills", synthetic_video)
    with _api(monkeypatch, _bought(reply)) as seen:
        result = _mm(monkeypatch, tmp_path, command, synthetic_video.parent)
    assert seen == [] and result.exit_code == 1 and WHY in result.output


@pytest.mark.parametrize("command", ["caption", "mark"])
@pytest.mark.parametrize("module, step", [(indexer, "extract_stills"), (frames, "_still")])
def test_a_video_renamed_during_the_run_is_named_as_gone(
        tmp_path, synthetic_video, monkeypatch, command, module, step):
    """Before its first still, and before the second."""
    _indexed(tmp_path, synthetic_video)
    read, calls = getattr(module, step), []

    def renamed(path, *args, **kwargs):
        calls.append(path)
        if len(calls) == (2 if step == "_still" else 1):
            synthetic_video.rename(tmp_path / "renamed.mp4")
        return read(path, *args, **kwargs)

    monkeypatch.setattr(module, step, renamed)
    with _api(monkeypatch, _bought(CAPTION)) as seen:
        result = _mm(monkeypatch, tmp_path, command, synthetic_video.parent)
    assert seen == [] and result.exit_code == 1
    assert "ERROR: its file is gone; if it was renamed or moved, `mm index` its folder" in result.output


@pytest.mark.parametrize("command, reply", [("caption", CAPTION), ("mark", "best 1-10")])
def test_a_video_put_right_in_place_is_still_the_same(
        tmp_path, synthetic_video, monkeypatch, command, reply):
    _indexed(tmp_path, synthetic_video)
    st, content = synthetic_video.stat(), synthetic_video.read_bytes()
    # A free byte in the file's header, as a tool that corrects the rotation there changes some.
    at = content.index(b"isom")
    synthetic_video.write_bytes(content[:at] + b"iso2" + content[at + 4:])
    os.utime(synthetic_video, ns=(st.st_atime_ns, st.st_mtime_ns))
    with _api(monkeypatch, _bought(reply)) as seen:
        result = _mm(monkeypatch, tmp_path, command, synthetic_video.parent)
    assert result.exit_code == 0 and seen, result.output


def test_no_batch_holds_a_file_that_took_the_name(tmp_path, synthetic_video, monkeypatch, api):  # noqa: F811
    _indexed(tmp_path, synthetic_video)
    _renamed_before(monkeypatch, batches, "extract_stills", synthetic_video)
    result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent, "--batch")
    assert result.exit_code == 1 and WHY in result.output
    assert CaptionCache(tmp_path / "data").rows() == []


def test_the_speech_of_a_file_that_took_the_name_is_not_kept(tmp_path, synthetic_video, monkeypatch):
    monkeypatch.setattr(asr, "transcribe", lambda *_, **__: [(0.0, 2.0, "not said here")])
    _renamed_before(monkeypatch, asr, "transcribe", synthetic_video)
    result = CliRunner().invoke(main, [
        "--data-dir", str(tmp_path / "data"), "index", str(synthetic_video.parent),
        "--backend", "mock", "--no-estimate"])
    assert result.exit_code == 1 and "the file changed while it was read" in result.output
    with sqlite3.connect(tmp_path / "data" / "manifest.db") as db:
        assert db.execute("SELECT * FROM transcripts").fetchall() == []


@requires_unix  # Windows renames no file that ffmpeg is reading.
def test_mm_process_goes_on_with_the_captions_of_the_next_video(archive, tmp_path, monkeypatch):  # noqa: F811
    asked, read = _with(monkeypatch, Recording()), alongside.windows_and_stills

    def renamed_after_the_first(path, *args, **kwargs):
        for i, window in enumerate(read(path, *args, **kwargs)):
            if i == 1 and path.endswith("long.mp4"):
                _give_name_away(archive / "a/b/long.mp4")
            yield window

    monkeypatch.setattr(alongside, "windows_and_stills", renamed_after_the_first)
    result = _both(monkeypatch, tmp_path, archive)
    assert result.exit_code == 1 and "the file changed while it was read" in result.output
    assert len(asked.shapes) == len(CaptionCache(tmp_path / "data").rows()) == 1 + 2
