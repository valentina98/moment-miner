import itertools
import json

import pytest
from click.testing import CliRunner

from moment_miner.axes import Axes
from moment_miner.captions import CaptionCache, ClaudeCaptionBackend, caption_values
from moment_miner.cli import main
from moment_miner.embeddings.mock import MockBackend
from moment_miner.store import SegmentStore

from .conftest import requires_ffmpeg
from .test_captions import _indexed, fake_client, frames

WEDDING = """\
axes:
  moment:
    values: [vows, first dance, cake cutting, none]
    per-clip: true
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
    assert Axes(tmp_path).search_fields(values) == ("toast, bride", {"things": "", "move": ""})


@pytest.mark.parametrize("reply", ["vows.", "Vows, guests"])
def test_a_closed_axis_in_the_last_place_takes_its_answer_from_a_longer_reply(tmp_path, reply):
    _define(tmp_path, "axes:\n  moment:\n    values: [the vows, first dance]\n")
    assert caption_values(f"toast, {reply}", ("action", "moment"), Axes(tmp_path)) == {
        "action": "toast", "moment": "the vows"}


def test_a_list_axis_made_per_clip_keeps_only_the_voted_value(tmp_path):
    for t0, things in ((0.0, "boat, tower"), (4.0, "boat, tower"), (8.0, "boat")):
        CaptionCache(tmp_path).put(f"v:{t0}", t0, t0 + 8, {"things": things}, "m")
    _define(tmp_path, "axes:\n  things:\n    text: the main thing\n    per-clip: true\n")
    cache = CaptionCache(tmp_path)
    cache.vote("v")
    assert [r["things"] for r in cache.rows()] == ["boat, tower"] * 3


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


@pytest.mark.parametrize("text, message", [
    ("axes: [moment]\n", "expected the sections"),
    ("axis:\n  moment:\n    text: x\n", "expected the sections"),
    ("axes:\n  ceremony moment:\n    text: x\n", "axis 'ceremony moment' needs another name"),
    ("axes:\n  caption:\n    text: x\n", "axis 'caption' needs another name"),
    ("axes:\n  moment: what happens\n", "axis 'moment' takes one of"),
    ("axes:\n  moment:\n    text: x\n    list: y\n", "axis 'moment' takes one of"),
    ("axes:\n  moment:\n    list: x\n    per-clip: true\n", "axis 'moment' takes one of"),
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
