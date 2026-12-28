import json
import re

import click
import pytest
from click.testing import CliRunner

from moment_miner.cli import _defaults, _option_names, _profile_section, main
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
        params = main.commands[command].get_params(click.Context(main))
        assert set(keys) <= set(_option_names(params)), command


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
        return {"errors": 0, "without_caption": 0, "older_kept": 0}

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
    assert _profile_section(click.Context(main), "index", section) == {"yes": True}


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
    from moment_miner.axes import Axes

    profile_axes = Axes().profile_axes
    assert profile_axes("general") == ()
    assert profile_axes("parkour") == ("move",)
    assert "move" in profile_axes()


def test_an_unreadable_prompt_in_a_profile_ends_in_one_error_line(tmp_path, monkeypatch):
    from moment_miner.axes import Axes

    def unreadable(self, name):
        raise PermissionError(13, "Permission denied", name)

    monkeypatch.setattr(Axes, "prompt", unreadable)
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
    from moment_miner.axes import Axes

    search_fields = Axes().search_fields
    axes = {"action": "walks", "who": "a man", "scene": "a park", "light": "sunny",
            "things": "", "move": "None"}
    assert search_fields(axes) == ("walks, a man, a park, sunny", {**axes, "move": ""})
    assert search_fields({**axes, "move": "kong vault"})[1]["move"] == "kong vault"


def test_a_prompt_file_out_of_reach_stops_a_search_and_no_other_command(tmp_path):
    data = tmp_path / "data"
    _own(data, "lost", "caption:\n  caption-prompt: /nowhere/lost.txt\n")
    assert _mm(data, "status", "--profile", "lost").exit_code == 0
    search = _mm(data, "search", "kong", "--profile", "lost")
    assert search.exit_code == 2 and "/nowhere/lost.txt" in search.output


def test_the_example_config_changes_nothing_and_names_real_options():
    from importlib.resources import files

    import yaml

    text = (files("moment_miner") / "templates" / "config.yaml").read_text()
    commands = {name: cmd for name, cmd in main.commands.items() if name != "help"}
    for section, keys in yaml.safe_load(text).items():
        for name in commands if section == "all" else [section]:
            ctx = click.Context(commands[name], info_name=name)
            for key, param in _option_names(commands[name].params).items():
                if key in keys:
                    default = next(p for p in commands[name].params if p.name == param).default
                    assert default == keys[key], (name, key)
    # The lines that wait for a value of one's own are options too.
    filled = yaml.safe_load(re.sub(r"^  # ([a-z-]+: \S+)$", r"  \1", text, flags=re.M))
    assert "speech-language" in filled["index"] and "paid-budget-usd" in filled["caption"]
    _defaults(ctx, filled)


def _config(data_dir, text):
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "config.yaml").write_text(text)


def test_the_config_applies_to_every_command_a_profile_wins_and_then_what_is_typed(
        tmp_path, monkeypatch):
    seen = {}

    def fake_caption_indexed(*a, **kw):
        seen.update(rate=kw["stills_per_second"], backend=a[1].backend, set=kw["caption_set"])
        return {"errors": 0, "without_caption": 0, "older_kept": 0}

    monkeypatch.setattr("moment_miner.indexer.caption_indexed", fake_caption_indexed)
    monkeypatch.setattr("moment_miner.store.SegmentStore.__init__",
                        lambda self, data_dir, backend: setattr(self, "backend", backend))
    data = tmp_path / "data"
    _config(data, "all:\n  backend: mock\ncaption:\n  model: mock\n  stills-per-second: 0.5\n"
                  "  caption-set: from-config\nindex:\n")
    _own(data, "sparse", "caption:\n  stills-per-second: 0.25\n")
    assert _mm(data, "caption", str(tmp_path)).exit_code == 0
    assert seen == {"rate": 0.5, "backend": "mock", "set": "from-config"}
    assert _mm(data, "caption", str(tmp_path), "--profile", "sparse").exit_code == 0
    assert seen == {"rate": 0.25, "backend": "mock", "set": "from-config"}
    assert _mm(data, "caption", str(tmp_path), "--profile", "sparse", "--backend", "siglip",
               "--stills-per-second", "2").exit_code == 0
    assert seen == {"rate": 2.0, "backend": "siglip", "set": "from-config"}


@pytest.mark.parametrize("text, message", [
    ("all:\n  bakend: gemma\n", "section 'all' takes only backend"),
    # `mm locate` reads frames at this rate, `mm cut` writes them at it.
    ("all:\n  fps: 10\n", "section 'all' takes only backend"),
    ("index:\n  strid: 4\n", "has no option strid"),
    ("backend: gemma\n", "one section per command"),
    ("all: [\n", "not valid YAML"),
    ("caption:\n  model: mock\nindex:\ncaption:\n  caption-set: b\n", "caption is there twice"),
    ("index:\n  asr:\n", "asr has no value"),
    ("all:\n  backend:\n", "backend has no value"),
    ("index:\n  skip: [raw, ~]\n", "skip has no value"),
    ("caption:\n  caption-set: 2024_05\n", "put the value in quotes"),
    ("search:\n  k: ten\n", "section 'search': k: 'ten' is not a valid integer"),
    ("search:\n  k: 2.7\n", "k: '2.7' is not a valid integer"),
    ("caption:\n  paid-budget-usd: yes\n", "paid-budget-usd: 'True' is not a valid float"),
    # `false` would mean --moving, and nothing that is typed takes either back.
    ("search:\n  static: false\n", "has no option static"),
    ("index:\n  help: true\n", "has no option help"),
])
def test_a_wrong_config_stops_a_command_and_names_the_file(tmp_path, text, message):
    _config(tmp_path / "data", text)
    result = _mm(tmp_path / "data", "status")
    assert result.exit_code == 1 and message in result.output, result.output
    assert f"{tmp_path / 'data' / 'config.yaml'}: " in result.output
    assert _mm(tmp_path / "data", "status", "--help").exit_code == 0


@pytest.mark.parametrize("wrong", ["link", "folder"])
def test_a_config_that_cannot_be_read_stops_a_command(tmp_path, wrong):
    data = tmp_path / "data"
    data.mkdir()
    if wrong == "folder":
        (data / "config.yaml").mkdir()
    else:
        try:
            (data / "config.yaml").symlink_to(tmp_path / "elsewhere.yaml")
        except OSError:
            pytest.skip("Windows makes links only for an administrator")
    result = _mm(data, "status")
    assert result.exit_code == 1 and f"{data / 'config.yaml'}: " in result.output, result.output


def test_a_path_in_the_config_out_of_reach_leaves_a_typed_one_alone(tmp_path):
    ctx = click.Context(main.commands["search"], info_name="search")
    assert _defaults(ctx, {"search": {"output": "/nowhere/x"}}) == {"output": "/nowhere/x"}


def test_the_command_own_sections_win_over_the_one_for_all(tmp_path):
    ctx = click.Context(main.commands["process"], info_name="process")
    # The captions go into the index that `index` names.
    written = {"all": {"backend": "gemma"}, "index": {"backend": "siglip"},
               "caption": {"yes": True, "model": "mock", "backend": "gemma"}}
    assert _defaults(ctx, written) == {"backend": "siglip", "model": "mock"}
    assert _defaults(ctx, {"all": {"backend": "gemma"}}) == {"backend": "gemma"}
    assert _defaults(ctx, {"all": {"backend": "gemma"}, "caption": {"backend": "siglip"}}) == {
        "backend": "gemma"}
    ctx = click.Context(main.commands["shorten"], info_name="shorten")
    assert _defaults(ctx, {"all": {"backend": "gemma"}}) == {}


def test_a_prompt_of_the_config_out_of_reach_stops_no_search(tmp_path):
    data = tmp_path / "data"
    _config(data, "all:\n  backend: mock\ncaption:\n  caption-prompt: /nowhere/lost.txt\n")
    SegmentStore(data, "mock").add([{
        "id": "a:0.0", "video_id": "a", "path": "/videos/a.mp4", "t0": 0.0, "t1": 8.0, "text": "",
        "vector": MockBackend().embed_text(["kong"])[0], "motion": 0.5}])
    result = _mm(data, "search", "kong")
    assert result.exit_code == 0, result.output
    assert "without the parts that config.yaml adds" in result.output
    assert "/nowhere/lost.txt" in result.output


def _defaults_of(data_dir, command, profile):
    from moment_miner.cli import _profile

    ctx = click.Context(main.commands[command], info_name=command, obj=data_dir)
    _profile(ctx, None, profile)
    return ctx.default_map


def test_a_profile_adds_to_the_videos_that_the_config_protects(tmp_path):
    _config(tmp_path, "shorten:\n  protect: [wedding*]\n")
    _own(tmp_path, "trip", "shorten:\n  protect: '*-final*'\n")
    _own(tmp_path, "plain", "shorten: {}\n")
    assert _defaults_of(tmp_path, "shorten", "trip") == {"protect": ["wedding*", "*-final*"]}
    assert _defaults_of(tmp_path, "shorten", "plain") == {"protect": ["wedding*"]}


def test_a_profile_takes_back_a_list_of_the_config_with_an_empty_one(tmp_path):
    _config(tmp_path, "index:\n  skip: [raw]\n")
    _own(tmp_path, "whole", "index:\n  skip: []\n")
    _own(tmp_path, "commented", "index:\n  skip:\n  #  - raw\n")
    assert _defaults_of(tmp_path, "index", "whole") == {"skip": []}
    assert _defaults_of(tmp_path, "index", "commented") == {"skip": ["raw"]}


def test_a_profile_takes_back_what_stops_process(tmp_path):
    _config(tmp_path, "caption:\n  only-marked: true\n")
    _own(tmp_path, "full", "caption:\n  only-marked: false\n")
    with pytest.raises(click.UsageError, match="captions every segment"):
        _defaults_of(tmp_path, "process", None)
    assert _defaults_of(tmp_path, "process", "full") == {"only_marked": False}


def test_every_switch_can_be_turned_off_on_the_command_line():
    """`config.yaml` applies to every run, so what is on there needs an off."""
    lacks = [(name, p.name) for name, cmd in main.commands.items() for p in cmd.params
             if isinstance(p, click.Option) and p.is_bool_flag and not p.secondary_opts
             and p.name != "help"]
    assert lacks == []


def test_a_search_reads_the_axes_of_the_config_and_of_the_profile(tmp_path):
    from moment_miner.cli import SEARCHED_AXES, _profile

    _config(tmp_path, "caption:\n  caption-prompt: parkour\n")
    ctx = click.Context(main.commands["search"], info_name="search", obj=tmp_path)
    assert _profile(ctx, None, None) is None and ctx.meta[SEARCHED_AXES] == ("move",)
