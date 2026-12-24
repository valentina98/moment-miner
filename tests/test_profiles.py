import json

import pytest
from click.testing import CliRunner

from moment_miner.cli import _option_names, _profile_section, main
from moment_miner.embeddings.mock import MockBackend
from moment_miner.profiles import load_profile, profile_names
from moment_miner.store import SegmentStore


def _mm(data_dir, *args):
    return CliRunner().invoke(main, ["--data-dir", str(data_dir), *args])


def _own(data_dir, name, text):
    (data_dir / "profiles").mkdir(parents=True, exist_ok=True)
    (data_dir / "profiles" / f"{name}.yaml").write_text(text)


def test_parkour_ships_and_every_key_is_an_option_of_its_command():
    assert "parkour" in profile_names()
    for command, keys in load_profile("parkour", "/nonexistent").items():
        assert set(keys) <= set(_option_names(main.commands[command])), command


INDEXED_NOTHING = {"indexed": 0, "errors": 0, "segments": 0, "not_found": 0, "speech_failed": 0}


def test_parkour_leaves_out_losslesscut_exports(tmp_path, monkeypatch):
    from moment_miner import cli

    monkeypatch.setattr(cli, "_report_stale_elsewhere", lambda *a: None)
    monkeypatch.setattr("moment_miner.indexer.index_pending",
                        lambda *a, **kw: INDEXED_NOTHING)
    footage = tmp_path / "footage"
    footage.mkdir()
    for name in ("2M4A8050.MP4", "2M4A8050-00.00.23.993-00.00.28.358.MP4",
                 "2M4A8050-merged-1760000000000.MP4"):
        (footage / name).write_bytes(b"x" * 64)
    r = _mm(tmp_path / "data", "index", str(footage), "--backend", "mock", "--no-estimate",
            "--profile", "parkour")
    assert r.exit_code == 0, r.output
    assert "skipped: 2 video(s) matching --skip" in r.output


def test_every_command_but_help_takes_a_profile():
    for name, cmd in main.commands.items():
        assert ("--profile" in {o for p in cmd.params for o in p.opts}) == (name != "help"), name


def test_a_profile_sets_defaults_and_the_command_line_wins(tmp_path, monkeypatch):
    from moment_miner import cli

    seen = {}
    monkeypatch.setattr(cli, "_report_stale_elsewhere", lambda *a: None)

    def fake_index_pending(manifest, store, be, **kw):
        seen.update(win=kw["win"], stride=kw["stride"], asr=kw["use_asr"])
        return INDEXED_NOTHING

    monkeypatch.setattr("moment_miner.indexer.index_pending", fake_index_pending)
    _own(tmp_path / "data", "wide", "index:\n  window: 12\n  stride: 6\n  asr: false\n")
    footage = tmp_path / "footage"
    footage.mkdir()
    # `mm index` refuses a folder with no videos, as an unmounted drive.
    (footage / "a.mp4").write_bytes(b"x" * 64)
    base = ["index", str(footage), "--backend", "mock", "--no-estimate"]
    assert _mm(tmp_path / "data", *base, "--profile", "wide").exit_code == 0
    assert seen == {"win": 12.0, "stride": 6.0, "asr": False}
    assert _mm(tmp_path / "data", *base, "--profile", "wide", "--stride", "3").exit_code == 0
    assert seen == {"win": 12.0, "stride": 3.0, "asr": False}
    assert _mm(tmp_path / "data", *base, "--no-asr").exit_code == 0
    assert seen == {"win": 8.0, "stride": 4.0, "asr": False}


def test_a_profile_sets_the_still_rate_and_the_flag_wins(tmp_path, monkeypatch):
    seen = {}

    def fake_caption_indexed(*a, **kw):
        seen["rate"] = kw["stills_per_second"]
        return {}

    monkeypatch.setattr("moment_miner.indexer.caption_indexed", fake_caption_indexed)
    _own(tmp_path / "data", "sparse", "caption:\n  stills-per-second: 0.25\n")
    base = ["caption", str(tmp_path), "--model", "mock", "--backend", "mock"]
    assert _mm(tmp_path / "data", *base).exit_code == 0
    assert seen == {"rate": 1.0}
    assert _mm(tmp_path / "data", *base, "--profile", "sparse").exit_code == 0
    assert seen == {"rate": 0.25}
    r = _mm(tmp_path / "data", *base, "--profile", "sparse", "--stills-per-second", "2")
    assert r.exit_code == 0, r.output
    assert seen == {"rate": 2.0}
    assert _mm(tmp_path / "data", *base, "--stills-per-second", "0").exit_code != 0
    for bad in ("nan", "inf"):
        r = _mm(tmp_path / "data", *base, "--stills-per-second", bad)
        assert r.exit_code == 2 and "Traceback" not in r.output, r.output


def test_the_users_own_profile_wins_over_a_shipped_one_of_the_same_name(tmp_path):
    _own(tmp_path / "data", "parkour", "annotate:\n  template: wedding\n")
    assert load_profile("parkour", tmp_path / "data") == {"annotate": {"template": "wedding"}}


def test_a_profile_file_can_be_named_by_path(tmp_path):
    p = tmp_path / "mine.yaml"
    p.write_text("search:\n  pad: 2.5\n")
    assert load_profile(str(p), tmp_path / "data") == {"search": {"pad": 2.5}}


def test_a_profile_can_say_yes_without_quotes(tmp_path):
    path = tmp_path / "again.yaml"
    path.write_text("index:\n  yes: true\n")
    section = load_profile(str(path), tmp_path)["index"]
    assert _profile_section("index", section) == {"yes": True}


@pytest.mark.parametrize("text, message", [
    ("index:\n  strid: 4\n", "has no option strid"),
    ("index:\n  no: 4\n", "has no option False"),
    ("indx:\n  stride: 4\n", "'indx' is not a command"),
    ("index: 4\n", "one section per command"),
    ("index: [\n", "not valid YAML"),
    ("mark:\n  keep: [the couple, speeches]\n", "keep takes one value, not a list"),
])
def test_a_wrong_profile_fails_naming_the_fix(tmp_path, text, message):
    _own(tmp_path / "data", "bad", text)
    result = _mm(tmp_path / "data", "status", "--profile", "bad")
    assert result.exit_code == 2 and message in result.output, result.output


def test_an_unknown_profile_names_the_shipped_ones(tmp_path):
    result = _mm(tmp_path / "data", "status", "--profile", "nope")
    assert result.exit_code == 2 and "parkour" in result.output


def test_a_profile_adds_the_axes_its_caption_prompt_asks_beyond_the_default():
    from moment_miner.captions import profile_axes

    assert profile_axes("general") == ()
    assert profile_axes("parkour") == ("move",)
    assert "move" in profile_axes()


def test_an_unreadable_prompt_in_a_profile_ends_in_one_error_line(tmp_path, monkeypatch):
    from moment_miner import captions

    def unreadable(name):
        raise PermissionError(13, "Permission denied", name)

    monkeypatch.setattr(captions, "load_prompt", unreadable)
    _own(tmp_path / "data", "locked", "caption:\n  caption-prompt: /data/locked.txt\n")
    result = _mm(tmp_path / "data", "search", "kong", "--profile", "locked")
    assert result.exit_code == 2 and "Permission denied" in result.output
    assert "Traceback" not in result.output


def test_only_the_searches_take_several_profiles(tmp_path):
    _own(tmp_path / "data", "wide", "index:\n  stride: 2.0\n")
    several = _mm(tmp_path / "data", "status", "--profile", "parkour,wide")
    assert several.exit_code == 2 and "takes one profile" in several.output
    unknown = _mm(tmp_path / "data", "search", "kong", "--profile", "parkour,nosuch")
    assert unknown.exit_code == 2 and "unknown profile 'nosuch'" in unknown.output


def test_several_profiles_set_no_option(tmp_path):
    data = tmp_path / "data"
    _own(data, "few", "search:\n  k: 1\n")
    _own(data, "many", "search:\n  k: 7\n")
    store = SegmentStore(data, "mock")
    be = MockBackend()
    store.add([{"id": f"v:{i}", "video_id": "v", "path": "/x/v.mp4", "t0": float(i),
                "t1": i + 1.0, "text": "kong vault", "vector": be.embed_text(["kong vault"])[0]}
               for i in range(3)])
    store.rebuild_fts()
    hits = lambda *profile: len(json.loads(_mm(
        data, "search", "kong", "--backend", "mock", "--json", *profile).stdout))
    assert hits("--profile", "few") == 1
    assert hits("--profile", "few,many") == hits("--profile", "many,few") == hits() == 3


def test_an_axis_the_model_answered_none_is_stored_empty_for_search():
    from moment_miner.captions import search_fields

    axes = {"action": "walks", "who": "a man", "scene": "a park", "light": "sunny",
            "things": "", "move": "None"}
    assert search_fields(axes) == ("walks, a man, a park, sunny", {"move": ""})
    assert search_fields({**axes, "move": "kong vault"})[1] == {"move": "kong vault"}


def test_a_prompt_file_out_of_reach_stops_a_search_and_no_other_command(tmp_path):
    data = tmp_path / "data"
    _own(data, "lost", "caption:\n  caption-prompt: /nowhere/lost.txt\n")
    assert _mm(data, "status", "--profile", "lost").exit_code == 0
    search = _mm(data, "search", "kong", "--profile", "lost")
    assert search.exit_code == 2 and "/nowhere/lost.txt" in search.output


def test_an_index_without_a_profile_column_is_not_emptied(tmp_path):
    import lancedb

    be = MockBackend()
    lancedb.connect(str(tmp_path / "lance")).create_table("segments_mock", [{
        "id": "v:0", "video_id": "v", "path": "/x/v.mp4", "t0": 0.0, "t1": 8.0, "text": "",
        "vector": be.embed_text(["x"])[0]}])
    store = SegmentStore(tmp_path, "mock")
    with pytest.raises(RuntimeError, match="no column for move"):
        store.delete_path("/x/v.mp4")
    assert store.count() == 1
