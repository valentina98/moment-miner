"""Clips from a video whose picture changes its size on the way, from 320x240 to
480x270 at 4 s, as a TV recording or a shared screen does."""
import subprocess

import pytest

from moment_miner.export import Encode, export_clip, join_project, write_project

from .conftest import requires_ffmpeg

pytestmark = requires_ffmpeg


@pytest.fixture(scope="module")
def videos(tmp_path_factory):
    folder = tmp_path_factory.mktemp("sizes")

    def ffmpeg(*args):
        subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True, cwd=folder)

    for name, size, seconds in (("a", "320x240", 4), ("b", "480x270", 6)):
        ffmpeg("-f", "lavfi", "-i", f"testsrc2=duration={seconds}:size={size}:rate=25",
               "-c:v", "libx264", "-preset", "ultrafast", "-g", "25", "-bf", "2", f"{name}.ts")
    ffmpeg("-i", "concat:a.ts|b.ts", "-c", "copy", "video.ts")
    ffmpeg("-i", "video.ts", "-c", "copy", "video.mp4")
    ffmpeg("-display_rotation", "90", "-i", "video.mp4", "-c", "copy", "turned.mp4")
    ffmpeg("-i", "concat:a.ts|b.ts|a.ts", "-c", "copy", "-bsf:v",
           "setts=pts=N/25/TB+PTS-DTS:dts=N/25/TB", "there_and_back.mp4")
    ffmpeg("-i", "there_and_back.mp4", "-c", "copy", "there_and_back.mkv")
    return folder


def _sizes(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "frame=width,height", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return [line.strip(",") for line in out.split()]


@pytest.mark.parametrize("suffix", [".ts", ".mp4"])
def test_a_clip_encoded_again_has_the_size_of_its_part(videos, tmp_path, suffix):
    video = str(videos / f"video{suffix}")
    # The second begins less than a second after the change, so ffmpeg decodes frames
    # of the old size first.
    for start, end, size in ((0.5, 2.3, "320,240"), (4.5, 5.9, "480,270"), (6.6, 7.8, "480,270")):
        clip = tmp_path / f"{start}{suffix}"
        export_clip(video, start, end, str(clip), encode=Encode())
        assert _sizes(clip) == [size] * round((end - start) * 25)


@pytest.mark.parametrize("suffix, start", [(".mp4", 10.5), (".mkv", 11.5)])
def test_a_clip_from_after_the_old_size_is_back_has_that_size(videos, tmp_path, suffix, start):
    clip = tmp_path / f"clip{suffix}"
    # 480x270 up to 10 s; what ffmpeg decodes for these clips begins at 9 s.
    export_clip(str(videos / f"there_and_back{suffix}"), start, start + 1, str(clip),
                encode=Encode())
    assert _sizes(clip) == ["320,240"] * 25


@pytest.mark.parametrize("rotation, size", [(None, "270,480"), (0, "480,270"), (90, "270,480")])
def test_a_turned_picture_is_not_squashed(videos, tmp_path, rotation, size):
    clip = tmp_path / "clip.mp4"
    export_clip(str(videos / "turned.mp4"), 6.5, 7.5, str(clip), encode=Encode(),
                rotation=rotation)
    assert _sizes(clip) == [size] * 25


@pytest.mark.parametrize("suffix", [".ts", ".mp4"])
def test_a_clip_across_the_change_is_refused_and_told_where_it_is(videos, tmp_path, suffix):
    video, clip = str(videos / f"video{suffix}"), str(tmp_path / f"clip{suffix}")
    for way in ({}, {"encode": Encode()}):
        with pytest.raises(RuntimeError, match=r"from 320x240 to 480x270 at 4\.000 s"):
            export_clip(video, 2.5, 5.5, clip, **way)
    # Up to the change and from it on are parts of one size.
    export_clip(video, 2.5, 4.0, clip, encode=Encode())
    export_clip(video, 4.0, 5.5, str(tmp_path / f"after{suffix}"), encode=Encode())
    assert set(_sizes(clip)) == {"320,240"}


@pytest.mark.parametrize("suffix", [".ts", ".mp4"])
def test_the_default_cut_leaves_a_part_of_another_size_to_the_others(videos, tmp_path, suffix):
    pytest.importorskip("smartcut")
    video, clip = str(videos / f"video{suffix}"), tmp_path / f"clip{suffix}"
    with pytest.raises(RuntimeError, match="480x270 here and 320x240 at the video's start"):
        export_clip(video, 4.5, 5.9, str(clip))
    export_clip(video, 4.5, 5.9, str(clip), smart=False)
    assert set(_sizes(clip)) == {"480,270"}
    export_clip(video, 0.5, 2.3, str(tmp_path / f"before{suffix}"))
    project = videos / f"parts{suffix}.llc"
    write_project(project, video, [{"start": 0.5, "end": 1.5, "name": ""},
                                   {"start": 6.0, "end": 7.0, "name": ""}])
    with pytest.raises(Exception, match="480x270 here"):
        join_project(project, tmp_path)
