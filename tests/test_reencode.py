import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from moment_miner.cli import main
from moment_miner.export import Encode, _timecode, export_clip, shift_timecode
from moment_miner.ffbin import ffmpeg_exe, ffprobe_exe
from moment_miner.probe import interlaced, probe

from .conftest import requires_ffmpeg

W, H = 320, 240


def _frames(path) -> np.ndarray:
    raw = subprocess.run(
        [ffmpeg_exe(), "-v", "error", "-i", str(path), "-map", "0:v:0", "-vf", f"scale={W}:{H}",
         "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W).astype(np.int16)


def _closest(frame, source) -> int:
    return int(np.argmin(np.abs(source - frame).mean(axis=(1, 2))))


@pytest.fixture
def stamped_video(tmp_path):
    """50 fps with a start timecode and a creation time, as a camera writes them."""
    out = tmp_path / "stamped.mp4"
    subprocess.run(
        [ffmpeg_exe(), "-v", "error", "-y", "-f", "lavfi",
         "-i", "testsrc=duration=6:size=320x240:rate=50", "-f", "lavfi",
         "-i", "sine=frequency=440:duration=6", "-c:v", "libx264", "-preset", "ultrafast",
         "-g", "25", "-c:a", "aac", "-shortest", "-timecode", "10:00:00:00",
         "-metadata", "creation_time=2026-01-01T12:00:00Z", str(out)],
        check=True, capture_output=True)
    return out


@requires_ffmpeg
def test_a_re_encoded_clip_starts_and_ends_on_the_exact_frames(tmp_path, fast_video):
    out, a0, a1 = export_clip(str(fast_video), 2.2, 4.0, str(tmp_path), encode=Encode())
    source, clip = _frames(fast_video), _frames(out)
    assert (a0, a1) == (2.2, 4.0)
    assert len(clip) == 90
    assert _closest(clip[0], source) == 110 and _closest(clip[-1], source) == 199


@requires_ffmpeg
@pytest.mark.parametrize("ext, start, end, first, last, audio", [
    ("ts", 1.2, 1.8, 59, 88, True), ("ts", 2.31, 2.6, 115, 128, False),
    ("mkv", 2.31, 2.6, 115, 128, True), ("mp4", 2.31, 2.6, 116, 129, True),
    ("mp4", 0.013, 0.3, 1, 14, True), ("flv", 1.2, 1.8, 59, 88, True)])
def test_a_re_encoded_clip_is_exact_in_every_container(tmp_path, ext, start, end, first, last,
                                                       audio):
    """Keyframes 2 s apart, and starts between two frames. The picture of the TS,
    the MKV and the FLV begins about 0.02 s into the file, behind the sound."""
    video = tmp_path / f"v.{ext}"
    subprocess.run(
        [ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "testsrc2=duration=3:size=320x240:rate=50",
         "-f", "lavfi", "-i", "sine=duration=3:sample_rate=44100", "-c:v", "libx264",
         "-preset", "ultrafast", "-bf", "2", "-g", "100", "-c:a", "aac", str(video)],
        check=True, capture_output=True)
    if ext == "mkv" and probe(str(video))["start_time"] == 0:  # FFmpeg 9 writes the picture as in an MP4.
        first, last = first + 1, last + 1
    out, _, _ = export_clip(str(video), start, end, str(tmp_path), encode=Encode(audio=audio))
    source, clip = _frames(video), _frames(out)
    assert (len(clip), _closest(clip[0], source), _closest(clip[-1], source)) == (
        last - first + 1, first, last)

    streams = json.loads(subprocess.run(
        [ffprobe_exe(), "-v", "error", "-show_entries", "stream=codec_type,start_time", "-of", "json",
         out], capture_output=True, check=True).stdout)["streams"]
    begins = {s["codec_type"]: float(s["start_time"]) for s in streams}
    assert set(begins) == ({"video", "audio"} if audio else {"video"})
    one_aac_frame = 1024 / 44100 + 0.002
    assert abs(begins.get("audio", begins["video"]) - begins["video"]) <= one_aac_frame


@requires_ffmpeg
def test_a_re_encoded_clip_between_two_frames_is_refused(tmp_path, fast_video):
    """The frames are at 2.20 and 2.22."""
    with pytest.raises(RuntimeError, match=r"no picture between 2\.205 and 2\.215 s"):
        export_clip(str(fast_video), 2.205, 2.215, str(tmp_path / "clip.mp4"), encode=Encode())
    with pytest.raises(RuntimeError, match=r"no picture between 900\.000 and 901\.000 s"):
        export_clip(str(fast_video), 900, 901, str(tmp_path / "clip.mp4"), encode=Encode())
    assert not (tmp_path / "clip.mp4").exists()


@requires_ffmpeg
def test_mm_cut_says_that_a_re_encoded_clip_has_no_subtitles(tmp_path, stamped_video):
    (tmp_path / "a.srt").write_text("1\n00:00:01,000 --> 00:00:03,000\nHello\n")
    video = tmp_path / "video.mkv"
    subprocess.run([ffmpeg_exe(), "-v", "error", "-i", str(stamped_video), "-i", str(tmp_path / "a.srt"),
                    "-map", "0:v", "-map", "0:a", "-map", "1", "-c:v", "copy", "-c:a", "copy", str(video)],
                   check=True, capture_output=True)
    project = tmp_path / "video-proj.llc"
    project.write_text(json.dumps({"version": 2, "mediaFileName": video.name, "cutSegments": [
        {"start": 1, "end": 2}, {"start": 3, "end": 4}]}))
    for ways, times in ((["--re-encode"], 1), ([], 0)):
        result = CliRunner().invoke(main, ["--data-dir", str(tmp_path / "data"), "cut", str(project),
                                           "-o", str(tmp_path / f"out{times}"), *ways])
        assert result.exit_code == 0, result.output
        assert result.output.count(f"left out of the clips: the subtitles of {video}") == times
        assert [probe(str(c))["subtitles"] for c in (tmp_path / f"out{times}").iterdir()] == [not times] * 2


@requires_ffmpeg
def test_every_setting_not_given_is_the_sources(tmp_path, stamped_video):
    out, _, _ = export_clip(str(stamped_video), 2.0, 3.0, str(tmp_path), encode=Encode())
    got, src = probe(out), probe(str(stamped_video))
    for key in ("codec", "pix_fmt", "width", "height", "fps", "has_audio", "audio_codec", "shot_at"):
        assert got[key] == src[key], key
    assert got["timecode"] == "10:00:02:00"


@requires_ffmpeg
def test_without_crf_the_clip_aims_at_the_sources_bitrate(tmp_path):
    # Noise, because on a clean test pattern x264 cannot spend the bitrate it
    # is given: a clip of plain testsrc lands at 0.4x the bitrate asked for.
    src = tmp_path / "noisy.mp4"
    subprocess.run(
        [ffmpeg_exe(), "-v", "error", "-y", "-f", "lavfi",
         "-i", "testsrc2=duration=3:size=320x240:rate=50,noise=alls=20:allf=t",
         "-c:v", "libx264", "-preset", "ultrafast", "-g", "25", str(src)],
        check=True, capture_output=True)
    rates = {}
    for name, encode in [("source", Encode()), ("crf", Encode(crf=35))]:
        (tmp_path / name).mkdir()
        out, _, _ = export_clip(str(src), 1.0, 3.0, str(tmp_path / name), encode=encode)
        rates[name] = probe(out)["bit_rate"] / probe(str(src))["bit_rate"]
    assert 0.8 < rates["source"] < 1.5 and rates["crf"] < 0.5, rates


@requires_ffmpeg
def test_given_settings_replace_the_sources(tmp_path, stamped_video):
    out, _, _ = export_clip(str(stamped_video), 1.0, 3.0, str(tmp_path),
                            encode=Encode(size=(160, 120), codec="h265", fps=25.0, audio=False))
    got = probe(out)
    assert (got["codec"], got["width"], got["height"], got["fps"], got["has_audio"]) == (
        "hevc", 160, 120, 25.0, False)
    assert abs(got["duration"] - 2.0) < 0.05


@requires_ffmpeg
@pytest.mark.parametrize("sound", ["pcm_s16le", "libmp3lame", "pcm_u8", "pcm_mulaw", "pcm_alaw",
                                   "adpcm_ms", "adpcm_ima_wav"])
def test_an_h265_clip_of_an_avi_is_an_mp4(tmp_path, sound):
    """ffmpeg writes H.265 into an AVI too, but nothing can read it there."""
    source = tmp_path / "old.avi"
    subprocess.run(
        [ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=25:duration=3",
         "-f", "lavfi", "-i", "sine=duration=3", "-c:v", "mpeg4", "-c:a", sound, str(source)],
        check=True)
    out = export_clip(str(source), 1.0, 2.0, str(tmp_path), encode=Encode(codec="h265"))[0]
    assert out.endswith(".mp4") and len(_frames(out)) == 25 and probe(out)["has_audio"]


def _tag(path) -> str:
    return subprocess.run([ffprobe_exe(), "-v", "error", "-select_streams", "v", "-show_entries",
                           "stream=codec_tag_string", "-of", "csv=p=0", path],
                          check=True, capture_output=True, text=True).stdout.strip()


def _decode_errors(path) -> str:
    return subprocess.run([ffmpeg_exe(), "-v", "error", "-i", path, "-f", "null", "-"],
                          capture_output=True, text=True).stderr


@requires_ffmpeg
@pytest.mark.parametrize("codec, ext, sound, tag", [
    ("prores", ".mov", "pcm_s24le", "apch"), ("h264", ".mp4", "aac", "avc1"),
    ("h265", ".mp4", "aac", "hvc1")])
def test_a_clip_of_a_wmv_plays_with_its_sound(tmp_path, codec, ext, sound, tag):
    """ffmpeg writes its sound to a MOV without an error, and nothing can read it
    there. Apple's players need the tag hvc1, which ffmpeg does not choose."""
    source = tmp_path / "old.wmv"
    subprocess.run(
        [ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=25:duration=3",
         "-f", "lavfi", "-i", "sine=duration=3", "-c:v", "wmv2", "-c:a", "wmav2", str(source)],
        check=True)
    out = export_clip(str(source), 1.0, 2.0, str(tmp_path), encode=Encode(codec=codec))[0]
    assert out.endswith(ext) and _tag(out) == tag and probe(out)["audio_codecs"] == [sound]
    assert not _decode_errors(out)


@requires_ffmpeg
def test_only_the_sound_track_that_a_mov_cannot_hold_is_converted(tmp_path):
    source = tmp_path / "two.mkv"
    subprocess.run(
        [ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=25:duration=3",
         "-f", "lavfi", "-i", "sine=duration=3", "-map", "0", "-map", "1", "-map", "1",
         "-c:v", "libx264", "-c:a:0", "aac", "-c:a:1", "wmav2", str(source)], check=True)
    out = export_clip(str(source), 1.0, 2.0, str(tmp_path), encode=Encode(codec="prores"))[0]
    assert probe(out)["audio_codecs"] == ["aac", "pcm_s24le"] and not _decode_errors(out)


@requires_ffmpeg
@pytest.mark.parametrize("size, pix_fmt, asked, want", [
    ("160x120", "yuv422p10le", Encode(codec="h264"), (".mp4", "yuv420p", 160, 120)),
    ("161x121", "yuv444p", Encode(codec="h264"), (".mp4", "yuv420p", 160, 120)),
    ("160x120", "yuv420p", Encode(codec="h264", size=(107, 81)), (".mp4", "yuv420p", 106, 80)),
    ("161x121", "yuv444p", Encode(), (".mkv", "yuv444p", 161, 121))])
def test_asking_for_h264_gives_a_clip_for_phones(tmp_path, size, pix_fmt, asked, want):
    source = tmp_path / "camera.mkv"
    subprocess.run(
        [ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", f"testsrc=size={size}:rate=25:duration=3",
         "-c:v", "libx264", "-pix_fmt", pix_fmt, str(source)], check=True)
    out = export_clip(str(source), 1.0, 2.0, str(tmp_path), encode=asked)[0]
    got = probe(out)
    assert (Path(out).suffix, got["pix_fmt"], got["width"], got["height"]) == want


@requires_ffmpeg
def test_asking_for_h264_works_for_an_interlaced_video_of_486_lines(tmp_path):
    """Each half of its frame has 243 lines, which 8-bit H.264 cannot halve again."""
    source = tmp_path / "ntsc.mov"
    subprocess.run(
        [ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "testsrc=size=160x486:rate=50:duration=2",
         "-vf", "interlace=lowpass=0", "-c:v", "prores_ks", "-pix_fmt", "yuv422p10le",
         "-flags", "+ildct+ilme", str(source)], check=True)
    out = export_clip(str(source), 0.4, 1.4, str(tmp_path), encode=Encode(codec="h264"))[0]
    assert (probe(out)["pix_fmt"], probe(out)["height"]) == ("yuv420p", 484)


@requires_ffmpeg
def test_a_clip_in_the_same_kind_of_file_keeps_its_sound(tmp_path):
    source = tmp_path / "film.mp4"
    subprocess.run(
        [ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=25:duration=3",
         "-f", "lavfi", "-i", "sine=duration=3", "-c:v", "libx264", "-c:a", "eac3", str(source)],
        check=True)
    out = export_clip(str(source), 1.0, 2.0, str(tmp_path), encode=Encode())[0]
    assert probe(out)["audio_codecs"] == ["eac3"]


def _marks(path) -> set[str]:
    """How the frames say they are stored: "0,0" is progressive, "1,1" has the
    upper field first and "1,0" the lower one."""
    lines = subprocess.run(
        [ffprobe_exe(), "-v", "error", "-select_streams", "v:0", "-show_entries",
         "frame=interlaced_frame,top_field_first", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True).stdout.split()
    return {line.rstrip(",") for line in lines}  # ffprobe adds a comma to some


@requires_ffmpeg
@pytest.mark.parametrize("name, field, gop, mark", [("camcorder.mp4", "tff", "25", "1,1"),
                                                    ("recording.ts", "bff", "250", "1,0")])
def test_an_interlaced_video_stays_interlaced_or_is_deinterlaced(tmp_path, name, field, gop, mark):
    """A player shows both fields at once, as comb lines, where a frame made of
    two says that it is progressive."""
    source = tmp_path / name
    subprocess.run(
        [ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=50:duration=6",
         "-vf", f"interlace=scan={field}:lowpass=0", "-c:v", "libx264", "-flags", "+ildct+ilme",
         "-g", gop, str(source)], check=True)
    assert _marks(source) == {mark}
    pytest.importorskip("av")
    for way, kept, how in [("default", True, {}), ("again", True, {"encode": Encode()}),
                           ("prores", True, {"encode": Encode(codec="prores")}),
                           ("hevc", False, {"encode": Encode(codec="h265")}),
                           ("small", False, {"encode": Encode(size=(160, 120))}),
                           ("rate", False, {"encode": Encode(fps=50)})]:
        out = tmp_path / way
        out.mkdir()
        clip = export_clip(str(source), 1.52, 4.32, str(out), **how)[0]
        assert _marks(clip) == {mark if kept else "0,0"}, way
        if way not in ("small", "rate"):
            frames, whole = _frames(clip), _frames(source)
            assert len(frames) == 70, way
            assert _closest(frames[0], whole) == 38 and _closest(frames[-1], whole) == 107, way


@requires_ffmpeg
def test_an_interlaced_h265_video_is_only_copied(tmp_path):
    source = tmp_path / "tv.mkv"
    subprocess.run(
        [ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=50:duration=3",
         "-vf", "interlace=scan=tff,separatefields", "-c:v", "libx265", "-x265-params",
         "log-level=none:interlace=tff:keyint=50", str(source)], check=True)
    pytest.importorskip("av")
    for how in ({}, {"encode": Encode()}, {"encode": Encode(codec="h264", size=(160, 120))}):
        with pytest.raises(RuntimeError, match="half its height.*--no-smart") as e:
            export_clip(str(source), 0.7, 2.2, str(tmp_path), **how)
        assert "--re-encode" not in str(e.value)
    assert [p.name for p in tmp_path.iterdir()] == ["tv.mkv"]
    assert _marks(export_clip(str(source), 0.7, 2.2, str(tmp_path), smart=False)[0]) == {"1,1", "1,0"}


@requires_ffmpeg
def test_an_h265_video_of_whole_interlaced_frames_is_cut(tmp_path):
    source = tmp_path / "whole.mkv"
    subprocess.run(
        [ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=50:duration=3",
         "-vf", "interlace=scan=tff", "-c:v", "libx265", "-x265-params", "log-level=none:keyint=50",
         str(source)], check=True)
    assert interlaced(str(source), 0, 1) and not interlaced(str(source), 0, 1, frames_only=True)
    clip, _, _ = export_clip(str(source), 0.7, 2.2, str(tmp_path), encode=Encode())
    assert probe(clip)["height"] == 240


@requires_ffmpeg
def test_a_prores_clip_keeps_the_colours_of_the_two_halves_apart(tmp_path):
    """Its pixel format has more lines of colour than the camera's."""
    source = tmp_path / "camcorder.mp4"
    subprocess.run(
        [ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i",
         "color=red:size=320x240:rate=50:duration=2,drawbox=color=blue:t=fill:enable='mod(n,2)',"
         "interlace=scan=tff:lowpass=0", "-c:v", "libx264", "-crf", "5", "-pix_fmt", "yuv420p",
         "-flags", "+ildct+ilme", str(source)], check=True)
    clip = export_clip(str(source), 0.4, 1.2, str(tmp_path), encode=Encode(codec="prores"))[0]
    raw = subprocess.run([ffmpeg_exe(), "-v", "error", "-i", clip, "-frames:v", "1", "-pix_fmt",
                          "yuv422p", "-f", "rawvideo", "-"], check=True, capture_output=True).stdout
    lines = np.frombuffer(raw, np.uint8)[320 * 240:][:160 * 240].reshape(240, 160).mean(axis=1)
    assert np.minimum(abs(lines - 90), abs(lines - 240)).max() < 5  # red or blue, nothing between


@requires_ffmpeg
def test_prores_is_written_as_mov(tmp_path, fast_video):
    out, _, _ = export_clip(str(fast_video), 1.0, 1.5, str(tmp_path), encode=Encode(codec="prores"))
    assert out.endswith(".mov") and probe(out)["codec"] == "prores"


@requires_ffmpeg
@pytest.mark.parametrize("codec, ext, sound", [("h264", ".mp4", "opus"), ("prores", ".mov", "pcm_s24le")])
def test_a_webm_with_sound_can_be_re_encoded(tmp_path, codec, ext, sound):
    video = tmp_path / "talk.webm"
    subprocess.run(
        [ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "testsrc=duration=4:size=320x240:rate=25",
         "-f", "lavfi", "-i", "sine=duration=4", "-c:v", "libvpx", "-c:a", "libopus", str(video)],
        check=True, capture_output=True)
    out, _, _ = export_clip(str(video), 1, 3, str(tmp_path), encode=Encode(codec=codec))
    assert out.endswith(ext) and len(_frames(out)) == 50
    assert probe(out)["codec"] == codec and probe(out)["audio_codec"] == sound


@pytest.mark.parametrize("tc, fps, seconds, want", [
    ("17:22:15:48", 50, 0.04, "17:22:16:00"),
    ("23:59:59:24", 25, 0.04, "00:00:00:00"),
    ("00:00:59;29", 29.97, 1 / 29.97, "00:01:00;02"),
    ("00:09:59;29", 29.97, 1 / 29.97, "00:10:00;00"),
    ("00:00:00;00", 29.97, 600, "00:10:00;00"),
    ("00:00:59;59", 59.94, 1 / 59.94, "00:01:00;04"),
])
def test_timecode_moves_on_by_the_cut_start(tc, fps, seconds, want):
    assert shift_timecode(tc, fps, seconds) == want


@requires_ffmpeg
@pytest.mark.parametrize("fps, gop, damage, start, end, encoder", [
    (25, 25, .16, 8, 10, ["libx264"]),
    (25, 25, .16, 8, 10, ["mpeg2video", "-b:v", "1M", "-bf", "2"]),
    (25, 25, .16, 8, 8.6, ["mpeg2video", "-b:v", "1M", "-bf", "2"]),
    (25, 25, .16, 7.88, 9.4, ["libx264"]),  # its keyframe is the first behind the damage
    (25, 75, .34, 11.4, 12, ["libx264"]),  # with a keyframe every three seconds
    (10, 10, .16, 7.2, 9, ["libx264"]),
])
def test_a_part_right_after_a_damaged_place_of_a_ts_is_cut(tmp_path, fps, gop, damage, start, end, encoder):
    """The part and its keyframe are whole, what comes before them is not."""
    video, whole = _damaged_ts(tmp_path, fps, gop, damage, encoder)
    out, _, _ = export_clip(str(video), start, end, str(tmp_path / "clip.ts"), encode=Encode(codec="h264"))
    clip, first, n = _frames(out), round(start * fps), round((end - start) * fps)
    assert (len(clip), _closest(clip[0], whole), _closest(clip[-1], whole)) == (n, first, first + n - 1)


def _damaged_ts(tmp_path, fps, gop, damage, encoder):
    """A video of 12 s in which a part is zeros, and the frames that it had."""
    video = tmp_path / "a.ts"
    subprocess.run(
        [ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", f"testsrc2=s=320x240:r={fps}:d=12", "-f", "lavfi",
         "-i", "sine=440:d=12", "-c:v", *encoder, "-pix_fmt", "yuv420p", "-g", str(gop), "-c:a", "aac", str(video)],
        check=True, capture_output=True)
    whole, data = _frames(video), bytearray(video.read_bytes())
    at, long = int(len(data) * .4), int(len(data) * damage)
    data[at:at + long] = bytes(long)
    video.write_bytes(data)
    return video, whole


@requires_ffmpeg
@pytest.mark.parametrize("encode", [Encode(codec="h264"), None])
@pytest.mark.parametrize("fps, encoder, next_keyframe", [
    (25, ["libx264"], 175), (25, ["mpeg2video", "-b:v", "1M", "-bf", "2"], 171), (10, ["libx264"], 70)])
def test_a_part_whose_keyframe_is_lost_in_a_damaged_place_is_refused(tmp_path, fps, encoder, next_keyframe, encode):
    """The error names a time from which the part can be cut."""
    video, whole = _damaged_ts(tmp_path, fps, fps, .16, encoder)
    for start in (6, 6.6, 6.8):  # in the damage, and before the next keyframe
        with pytest.raises(RuntimeError, match="is damaged between") as said:
            export_clip(str(video), start, 9, str(tmp_path / "clip.ts"), smart=False, encode=encode)
    start = float(re.search(r"and ([\d.]+) s,", str(said.value))[1])
    out, _, _ = export_clip(str(video), start, start + 1, str(tmp_path / "clip.ts"), smart=False, encode=encode)
    assert _closest(_frames(out)[0], whole) == next_keyframe


@requires_ffmpeg
@pytest.mark.parametrize("encode, want", [(None, "10:00:02:00"), (Encode(), "10:00:02:10")])
def test_the_timecode_of_a_clip_is_that_of_its_first_picture(tmp_path, stamped_video, encode, want):
    """The MKV names the timecode of its start on the video track, and its sound
    begins one AAC frame before the picture, which is one picture here. FFmpeg 9 lets both begin at once."""
    video = tmp_path / "stamped.mkv"
    subprocess.run([ffmpeg_exe(), "-v", "error", "-i", str(stamped_video), "-map", "0:v", "-map", "0:a",
                    "-c", "copy", str(video)], check=True, capture_output=True)
    source = probe(str(video))
    assert source["timecode"] == "10:00:00:00" and source["video_start"] >= source["start_time"]
    start = 2.2 + source["video_start"] - source["start_time"]
    out, _, _ = export_clip(str(video), start, start + 1, str(tmp_path / "clip.mkv"),
                            smart=False, encode=encode)
    assert probe(out)["timecode"] == want


@pytest.mark.parametrize("said, fps", [(None, 25), ("10:20:30", 25), ("tape 4", 25), ("10:20:30:00", 0.2)])
def test_a_clip_gets_no_timecode_where_the_video_has_no_usable_one(said, fps):
    assert _timecode({"timecode": said, "fps": fps}, 8) == []


@pytest.mark.parametrize("args, message", [
    (["--crf", "18"], "need --re-encode"),
    (["--no-audio"], "need --re-encode"),
    (["--re-encode", "--no-smart"], "pick one"),
    (["--re-encode", "--codec", "prores", "--crf", "18"], "prores has no --crf"),
])
def test_settings_that_cannot_apply_stop_before_any_cut(tmp_path, args, message):
    project = tmp_path / "p.llc"
    project.write_text('{"version": 2, "mediaFileName": "v.mp4", "cutSegments": []}')
    result = CliRunner().invoke(main, ["--data-dir", str(tmp_path / "data"), "cut",
                                       str(project), *args])
    assert result.exit_code == 2 and message in result.output, result.output


@pytest.mark.parametrize("args", [["--no-re-encode"], ["--codec", "prores"]])
def test_a_quality_from_the_config_does_not_stop_a_cut_that_has_none(tmp_path, args, monkeypatch):
    from moment_miner import export

    seen = {}
    monkeypatch.setattr(export, "cut_project",
                        lambda *a, **kw: (seen.update(kw), ([], [], []))[1])
    (tmp_path / "config.yaml").write_text("cut:\n  re-encode: true\n  crf: 18\n  no-audio: true\n")
    project = tmp_path / "p.llc"
    project.write_text('{"version": 2, "mediaFileName": "v.mp4", "cutSegments": []}')
    result = CliRunner().invoke(main, ["--data-dir", str(tmp_path), "cut", str(project), *args])
    assert "need --re-encode" not in result.output and "no --crf" not in result.output
    assert seen["encode"] == (None if args == ["--no-re-encode"]
                              else export.Encode(codec="prores", audio=False))


@pytest.mark.parametrize("args, said", [([], True), (["--no-re-encode"], False)])
def test_a_setting_of_the_config_that_does_not_apply_is_named(tmp_path, args, said, monkeypatch):
    from moment_miner import export

    monkeypatch.setattr(export, "cut_project", lambda *a, **kw: ([], [], []))
    (tmp_path / "config.yaml").write_text("cut:\n  size: 640x360\n  no-audio: true\n")
    project = tmp_path / "p.llc"
    project.write_text('{"version": 2, "mediaFileName": "v.mp4", "cutSegments": []}')
    result = CliRunner().invoke(main, ["--data-dir", str(tmp_path), "cut", str(project), *args])
    assert ("do not get the size, no-audio of the profile" in result.output) is said, result.output
