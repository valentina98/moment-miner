import itertools
import json
import re
from pathlib import Path

import click
import pytest
from click.testing import CliRunner

from moment_miner.axes import TAKEN, Axes
from moment_miner.captions import CaptionCache, ClaudeCaptionBackend, caption_values
from moment_miner.cli import PART, _option_names, main
from moment_miner.embeddings.mock import MockBackend
from moment_miner.store import SegmentStore

from .conftest import requires_ffmpeg
from .test_captions import _indexed, fake_client, frames

WEDDING = """\
axes:
  moment:
    values: [vows, first dance, cake cutting, none]
    per-clip: 80%
  guests:
    list: |
      who can be seen,
      by their role
prompts:
  wedding: [action, who, scene, light, moment, guests]
"""


def _define(data_dir, text):
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "axes.yaml").write_text(text)


def test_a_prompt_is_built_from_the_data_folders_own_axes(tmp_path):
    _define(tmp_path, WEDDING)
    client = fake_client("toast, a man, hall, indoors, the vows, Bride, groom")
    backend = ClaudeCaptionBackend("claude-haiku-5-5", client=client, prompt="wedding",
                                   data_dir=tmp_path)
    caption = backend.caption(frames(8), 8.0)
    text = client.messages.calls[0]["messages"][0]["content"][-1]["text"]
    assert "the six parts below" in text
    assert ("- light: one of: sunny, overcast, golden hour, dusk/dawn, night, floodlit, indoors.\n"
            "- moment: one of: vows, first dance, cake cutting, none.\n"
            "- guests: who can be seen, by their role\n\nPlain words") in text
    assert caption == {"action": "toast", "who": "a man", "scene": "hall", "light": "indoors",
                       "moment": "unclear", "guests": "bride, groom"}
    axes = Axes(tmp_path)
    assert caption_values('{"moment": "First Dance"}', ("moment",), axes) == {"moment": "first dance"}
    assert caption_values('{"moment": "cake"}', ("moment",), axes) == {"moment": "cake cutting"}
    assert Axes().prompts == {n: p for n, p in axes.prompts.items() if n != "wedding"}


def test_an_answer_that_an_axis_does_not_apply_is_not_searched_text(tmp_path):
    _define(tmp_path, WEDDING.replace("wedding:", "general:"))
    values = {"action": "toast", "moment": "None", "guests": "bride", "move": "none."}
    text, fields = Axes(tmp_path).search_fields(values)
    assert text == "toast, bride" and {a: v for a, v in fields.items() if v} == {
        "action": "toast", "guests": "bride"}


@pytest.mark.parametrize("reply", ["vows.", "Vows, guests"])
def test_a_closed_axis_in_the_last_place_takes_its_answer_from_a_longer_reply(tmp_path, reply):
    _define(tmp_path, "axes:\n  moment:\n    values: [the vows, first dance]\n")
    assert caption_values(f"toast, {reply}", ("action", "moment"), Axes(tmp_path)) == {
        "action": "toast", "moment": "the vows"}


@requires_ffmpeg
def test_an_axis_added_in_the_data_folder_reaches_the_captions_and_the_search(tmp_path, synthetic_video):
    """On an index made before, whose table has no column for it."""
    data = tmp_path / "data"
    _, store = _indexed(tmp_path, synthetic_video)
    folder = str(synthetic_video.parent)

    def mm(*args):
        result = CliRunner().invoke(main, ["--data-dir", str(data), *args])
        assert result.exit_code == 0, result.output
        return result

    outputs = (str(tmp_path / f"found{n}") for n in itertools.count())

    def hits(*args):
        found = json.loads(mm("search", "guests", "--backend", "mock", "--json",
                              "-o", next(outputs), *args).stdout)
        return [c["text"] for h in found for c in h["captions"]]

    _define(data, WEDDING)
    (data / "profiles").mkdir()
    (data / "profiles" / "wedding.yaml").write_text("caption:\n  caption-prompt: wedding\n")
    # Nothing has been written since, so there is no column yet.
    assert hits("--profile", "wedding") == []
    helped = " ".join(mm("help", "search").output.split())
    assert "--guests" in helped and "'moment': vows, first dance, cake cutting." in helped
    assert "refreshed: 2 segment(s)" in mm("index", folder, "--backend", "mock", "--no-asr").output
    assert store.lacking("guests") == 0 and hits("--guests", "bride") == []

    mm("caption", folder, "--model", "mock", "--backend", "mock", "--profile", "wedding")
    for r in CaptionCache(data).rows():
        assert (r["moment"], r["guests"]) == ("mock moment", "mock guests")
    assert all("mock guests" in t for t in hits("--profile", "wedding"))
    assert hits() and not any("guests" in t for t in hits())
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("moment\n")
    probe = ("probe", str(prompts), "--backend", "mock", "--axis")
    assert "mock moment" in mm(*probe, "moment").output
    wrong = CliRunner().invoke(main, ["--data-dir", str(data), *probe, "mood"])
    assert wrong.exit_code == 2 and "'mood' is none of caption, action," in wrong.output

    # In every search once the default prompt asks for it, without a model.
    _define(data, WEDDING.replace("wedding:", "general:"))
    assert "refreshed: 2 segment(s)" in mm("index", folder, "--backend", "mock", "--no-asr").output
    assert all(t.endswith("daylight, mock moment, mock guests") for t in hits())
    # Dropped again: it leaves search and stays in the captions until deleted.
    (data / "axes.yaml").unlink()
    assert "refreshed: 2 segment(s)" in mm("index", folder, "--backend", "mock", "--no-asr").output
    found = store.search(MockBackend().embed_text(["moment"])[0], "moment")
    assert len(found) == 2 and all(h["text_score"] == 0 and "moment" not in h["text"] for h in found)
    assert CaptionCache(data).rows()[0]["moment"] == "mock moment"
    mm("index", folder, "--backend", "mock", "--no-asr", "--reindex")
    mm("caption-drop", "moment", "--yes")
    assert "moment" not in CaptionCache(data).rows()[0]


def test_a_segment_of_an_index_without_the_column_is_replaced(tmp_path):
    def row(**fields):
        return {"id": "v:0", "video_id": "v", "path": "/x/v.mp4", "t0": 0.0, "t1": 8.0, "text": "",
                "vector": MockBackend().embed_text(["x"])[0], **fields}

    SegmentStore(tmp_path, "mock").add([row()])
    _define(tmp_path, WEDDING)
    store = SegmentStore(tmp_path, "mock")
    [segment] = store.segments()
    store.set_texts([{**segment, "text": "toast"}])
    store.delete_path("/x/v.mp4")
    store.add([row(moment="vows")])
    store.rebuild_fts()
    [segment] = store.segments()
    assert segment["moment"] == "vows" and segment["move"] == ""


def test_a_search_keeps_only_what_a_part_of_the_caption_says(tmp_path):
    _define(tmp_path, WEDDING)
    captions = {"a": ("a man and a woman", "golden hour", "vows"), "b": ("a woman", "sunny", ""),
                "c": ("a man", "dusk/dawn", "first dance"), "d": ("", "", "")}
    SegmentStore(tmp_path, "mock").add([
        {"id": f"{v}:0", "video_id": v, "path": f"/x/{v}.mp4", "t0": 0.0, "t1": 8.0, "text": "toast",
         "vector": MockBackend().embed_text(["toast"])[0], "who": who, "light": light,
         "moment": moment} for v, (who, light, moment) in captions.items()])

    outputs = (str(tmp_path / f"found{n}") for n in itertools.count())

    def search(*args):
        return CliRunner().invoke(main, ["--data-dir", str(tmp_path), "search", "toast", "--json",
                                         "--backend", "mock", "-o", next(outputs), *args])

    def found(*args):
        result = search(*args)
        assert result.exit_code == 0, result.output
        return {Path(h["path"]).stem for h in json.loads(result.stdout)}

    assert found() == {"a", "b", "c", "d"}
    assert found("--who", "a  Woman") == {"a", "b"} and found("--who", "man") == {"a", "c"}
    assert found("--light", "dusk") == {"c"} and found("--moment", "first dance") == {"c"}
    assert found("--who", "woman", "--light", "sunny") == {"b"}
    assert found("--who", "o'(brien") == set()
    (tmp_path / "profiles").mkdir()
    (tmp_path / "profiles" / "evening.yaml").write_text("search:\n  light: golden hour\n")
    assert found("--profile", "evening") == {"a"}
    assert found("--profile", "evening", "--light", "sunny") == {"b"}
    for args, message in ((("--light", "dark"), "'light' is one of sunny, overcast, golden hour"),
                          (("--moment", "none"), "one of vows, first dance, cake cutting, not"),
                          (("--who", " "), "'who' needs a word")):
        assert search(*args).exit_code == 1 and message in search(*args).output
    # `not` and `null` are words of the language the index is asked in.
    _define(tmp_path, "axes:\n  mood:\n    text: calm or lively\n  not:\n    text: x\n  'null':\n    text: x\n")
    missing = search("--mood", "calm")
    assert missing.exit_code == 1 and "the index holds no 'mood' yet: `mm index`" in missing.output
    assert "without captions, run `mm caption`" in missing.output
    SegmentStore(tmp_path, "mock").add([
        {"id": "e:0", "video_id": "e", "path": "/x/e.mp4", "t0": 0.0, "t1": 8.0, "text": "toast",
         "vector": MockBackend().embed_text(["toast"])[0], "mood": "calm", "not": "calm",
         "null": "calm"}])
    later = search("--mood", "calm")
    assert found("--mood", "calm") == found("--not", "calm") == found("--null", "calm") == {"e"}
    assert "left out: 4 segment(s) indexed before the index held 'mood'" in later.stderr


def test_no_part_can_have_the_name_of_another_option_of_a_search():
    params = [p for p in main.commands["search"].get_params(click.Context(main))
              if isinstance(p, click.Option) and not p.name.startswith(PART)]
    names = {o[2:] for p in params for o in p.opts + p.secondary_opts if o.startswith("--")}
    in_a_profile = set(_option_names(params))
    assert {o for o in names | in_a_profile if re.fullmatch("[a-z0-9_]+", o)} <= TAKEN


@pytest.mark.parametrize("text, message", [
    ("axes: [moment]\n", "expected the sections"),
    ("axis:\n  moment:\n    text: x\n", "expected the sections"),
    ("axes:\n  ceremony moment:\n    text: x\n", "axis 'ceremony moment' needs another name"),
    ("axes:\n  caption:\n    text: x\n", "axis 'caption' needs another name"),
    ("axes:\n  moment: what happens\n", "axis 'moment' takes one of"),
    ("axes:\n  moment:\n    text: x\n    list: y\n", "axis 'moment' takes one of"),
    ("axes:\n  moment:\n    list: x\n    per-clip: 80%\n", "axis 'moment' takes one of"),
    ("axes:\n  moment:\n    text: x\n    per-clip: 80\n", "from 51% to 100%"),
    ("axes:\n  moment:\n    text: x\n    per-clip: 50%\n", "from 51% to 100%"),
    ("axes:\n  moment:\n    values: [yes, no]\n", "yes, no, on and off need quotes"),
    ("axes:\n  on:\n    text: x\n", "yes, no, on and off need quotes"),
    ("axes:\n\tmoment:\n", "cannot start any token"),
    ("axes:\n  moment:\n    values: ['vows, rings']\n", "axis 'moment' takes one of"),
    ("prompts:\n  wedding: moment\n", "prompt 'wedding' takes a list"),
    ("prompts:\n  wedding: [action, moment]\n", "asks moment; it can ask action, who"),
    ("prompts:\n  wedding: [things, action]\n", "asks things before the last place"),
    ("axes:\n  moment: [\n", "axes.yaml: while parsing"),
])
def test_a_wrong_axes_file_is_one_error_line_before_anything_is_bought(tmp_path, text, message):
    _define(tmp_path, text)
    result = CliRunner().invoke(main, ["--data-dir", str(tmp_path), "caption", str(tmp_path),
                                       "--model", "mock"])
    assert result.exit_code == 1 and isinstance(result.exception, SystemExit), result.exception
    assert result.output.startswith(f"Error: {tmp_path / 'axes.yaml'}: ") and message in result.output
    assert result.output.count("\n") == 1
