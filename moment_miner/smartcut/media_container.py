import functools
import re
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np
from av import AudioStream, Packet, VideoStream
from av import open as av_open
from av import time_base as AV_TIME_BASE
from av.bitstream import BitStreamFilterContext
from av.container.input import InputContainer
from av.stream import Disposition, Stream

from .. import ffbin
from ..probe import HELD_S, ROUNDED_S
from .nal_tools import (
    CLEAN,
    IDR,
    get_h264_nal_unit_type,
    get_h265_nal_unit_type,
    is_leading_picture_nal_type,
    is_rasl_nal_type,
    is_safe_h264_keyframe_nal,
    is_safe_h265_keyframe_nal,
)


# Stands for the decode time of a packet that has none.
NO_DTS = -100_000_000

@dataclass
class AudioTrack:
    media_container: "MediaContainer"
    av_stream: AudioStream
    path: str
    index: int

    packets: list[Packet] = field(default_factory = lambda: [])
    frame_times_pts: np.ndarray = field(default_factory = lambda: np.empty(()))
    frame_times: np.ndarray = field(default_factory = lambda: np.empty(()))

class MediaContainer:
    av_container: InputContainer
    video_stream: VideoStream
    path: str

    video_frame_times_pts: np.ndarray
    video_frame_times: np.ndarray
    video_keyframe_indices: list[int]
    first_keyframe_time: Fraction
    gop_start_times_pts_s: list[int] # Smallest pts in a GOP, in seconds

    gop_start_times_dts: list[int]
    gop_end_times_dts: list[int]
    gop_start_nal_types: list[int | None]  # NAL type of first picture frame after each GOP boundary
    gop_leading_end_dts: list[int | None]  # DTS of first non-leading picture in GOP (None if no leading pics)
    gop_has_rasl: list[bool]  # True if GOP has RASL frames (need priming/hybrid recode)

    audio_tracks: list[AudioTrack]
    subtitle_tracks: list

    duration: Fraction
    start_time: Fraction

    starts_beside: bool  # The file starts within its first GOP, or with sound alone

    # Set by the caller, in the source's time: where a part starts while a frame is
    # held, and where one ends so. That frame is then shown again there.
    held_starts: set[Fraction]
    held_ends: set[Fraction]
    repeated: int  # How many frames were shown again before an end

    def __init__(self, path: str) -> None:
        self.path = path

        frame_pts = []
        self.video_keyframe_indices = []

        self.av_container = av_container = av_open(path, 'r', metadata_errors='ignore')

        self.held_starts, self.held_ends, self.repeated = set(), set(), 0
        self.start_time = Fraction(av_container.start_time, AV_TIME_BASE) if av_container.start_time is not None else Fraction(0)
        manual_duration_calc = av_container.duration is None
        self.duration = Fraction(av_container.duration , AV_TIME_BASE) if av_container.duration is not None else Fraction(0)

        # A cover can come first.
        self.video_stream = next(s for s in av_container.streams.video
                                 if not s.disposition & Disposition.attached_pic)
        self.video_stream.thread_type = "FRAME"
        is_h264 = self.video_stream.codec_context.name == 'h264'
        is_h265 = self.video_stream.codec_context.name == 'hevc'
        # Without the sound that ffmpeg cannot read, such as an iPhone's spatial one.
        sounds = [s for s in av_container.streams.audio if s.codec_context is not None]
        streams: list[Stream] = [self.video_stream, *sounds]

        self.audio_tracks = []
        stream_index_to_audio_track = {}
        for i, audio_stream in enumerate(sounds):
            if audio_stream.time_base is None:
                continue
            audio_stream.codec_context.thread_type = "FRAME"
            track = AudioTrack(self, audio_stream, path, i)
            self.audio_tracks.append(track)
            stream_index_to_audio_track[audio_stream.index] = track

        self.subtitle_tracks = []
        stream_index_to_subtitle_track = {}
        for i, s in enumerate(av_container.streams.subtitles):
            streams.append(s)
            stream_index_to_subtitle_track[s.index] = i
            self.subtitle_tracks.append([])

        first_keyframe = True  # Always allow the first keyframe regardless of NAL type

        self.gop_start_times_dts = []
        self.gop_end_times_dts = []
        self.gop_start_nal_types = []
        self.gop_leading_end_dts = []
        self.gop_has_rasl = []
        last_seen_video_dts = None
        # Track leading pictures in current CRA GOP
        tracking_leading_in_cra = False
        current_gop_has_leading = False
        current_gop_has_rasl = False

        for packet in av_container.demux(streams):
            if packet.pts is None:
                continue

            if manual_duration_calc and (packet.pts is not None and packet.duration is not None):
                self.duration = max(self.duration, (packet.pts + packet.duration) * packet.time_base)
            if packet.stream.type == 'video':

                if packet.is_keyframe:
                    nal_type = None
                    if is_h265:
                        nal_type = get_h265_nal_unit_type(bytes(packet))
                    elif is_h264:
                        nal_type = get_h264_nal_unit_type(bytes(packet))

                    # Always allow the first keyframe regardless of NAL type (may be SEI, parameter sets, etc.)
                    is_safe_keyframe = True
                    if first_keyframe:
                        first_keyframe = False  # Only apply to the very first keyframe
                        self.first_keyframe_time = packet.pts * packet.time_base
                    # Use centralized helper functions for NAL type safety checks
                    elif is_h265:
                        is_safe_keyframe = is_safe_h265_keyframe_nal(nal_type)
                    elif is_h264:
                        is_safe_keyframe = is_safe_h264_keyframe_nal(nal_type)
                    if is_safe_keyframe:
                        # Finalize previous GOP's leading picture tracking
                        if tracking_leading_in_cra:
                            # Previous GOP was CRA but we never found non-leading picture
                            # This means all frames after CRA were leading (unusual but possible)
                            self.gop_leading_end_dts.append(None if not current_gop_has_leading else last_seen_video_dts)
                            self.gop_has_rasl.append(current_gop_has_rasl)

                        self.video_keyframe_indices.append(len(frame_pts))
                        dts = packet.dts if packet.dts is not None else NO_DTS
                        self.gop_start_times_dts.append(dts)
                        self.gop_start_nal_types.append(nal_type)

                        if last_seen_video_dts is not None:
                            self.gop_end_times_dts.append(last_seen_video_dts)

                        # Start tracking leading pictures if this is a CRA GOP
                        if is_h265 and nal_type == 21:  # CRA frame
                            tracking_leading_in_cra = True
                            current_gop_has_leading = False
                            current_gop_has_rasl = False
                        else:
                            # Not a CRA, no leading pictures to track
                            tracking_leading_in_cra = False
                            current_gop_has_leading = False
                            current_gop_has_rasl = False
                            self.gop_leading_end_dts.append(None)
                            self.gop_has_rasl.append(False)

                elif tracking_leading_in_cra and is_h265:
                    # Check if this non-keyframe packet is a leading picture
                    packet_nal_type = get_h265_nal_unit_type(bytes(packet))
                    if is_leading_picture_nal_type(packet_nal_type):
                        current_gop_has_leading = True
                        if is_rasl_nal_type(packet_nal_type):
                            current_gop_has_rasl = True
                    else:
                        # Found first non-leading picture
                        if current_gop_has_leading:
                            # Record boundary only if there were actual leading pictures
                            dts = packet.dts if packet.dts is not None else NO_DTS
                            self.gop_leading_end_dts.append(dts)
                        else:
                            # No leading pictures in this CRA GOP
                            self.gop_leading_end_dts.append(None)
                        self.gop_has_rasl.append(current_gop_has_rasl)
                        tracking_leading_in_cra = False

                last_seen_video_dts = packet.dts
                frame_pts.append(packet.pts)
            elif packet.stream.type == 'audio':
                track = stream_index_to_audio_track[packet.stream_index]
                # NOTE: storing the audio packets like this keeps the whole compressed audio loaded in RAM
                track.packets.append(packet)
            elif packet.stream.type == 'subtitle':
                self.subtitle_tracks[stream_index_to_subtitle_track[packet.stream_index]].append(packet)

        # Finalize last GOP's leading picture tracking if still active
        if tracking_leading_in_cra:
            self.gop_leading_end_dts.append(None if not current_gop_has_leading else last_seen_video_dts)
            self.gop_has_rasl.append(current_gop_has_rasl)
        if last_seen_video_dts is not None:
            self.gop_end_times_dts.append(last_seen_video_dts)
        frame_pts_sorted = np.sort(np.array(frame_pts))
        self.video_frame_times_pts = frame_pts_sorted
        self.video_frame_times = frame_pts_sorted * self.video_stream.time_base

        self.gop_start_times_pts_s = list(self.video_frame_times[self.video_keyframe_indices])

        for t in self.audio_tracks:
            frame_pts_array = np.array(list(map(lambda p: p.pts, t.packets)))
            t.frame_times_pts = frame_pts_array
            t.frame_times = frame_pts_array * t.av_stream.time_base

    def close(self) -> None:
        self.av_container.close()

    def start_where_the_file_does(self) -> None:
        """A recording can start between two keyframes, or with sound alone, which
        is then left out. A video trimmed without encoding starts at a keyframe
        before its start and hides what comes too early. The GOP that the file
        starts in is encoded from there, as one with those before it when its
        first frames can need them."""
        # What comes before the first keyframe ended a GOP that never started.
        if len(self.gop_end_times_dts) > len(self.gop_start_times_dts):
            del self.gop_end_times_dts[0]
        gops, start = self.gop_start_times_pts_s, self.start_time
        clean = CLEAN.get(self.video_stream.codec_context.name)
        while len(gops) > 1 and gops[1] <= start:
            joined = clean and self.gop_start_nal_types[1] not in clean
            for of_each in (gops, self.gop_start_times_dts, self.gop_start_nal_types,
                            self.gop_leading_end_dts, self.gop_has_rasl):
                del of_each[1 if joined else 0]
            del self.gop_end_times_dts[0]
        self.starts_beside = bool(gops[0] < start - ROUNDED_S or (gops[0] - start > HELD_S and clean))
        if self.starts_beside:
            gops[0] = start

    def mark_open_gops(self, start: float, end: float) -> None:
        """Find out which H.264 GOPs between `start` and `end` begin with an IDR
        frame, and which show frames before their first one. The type was read at
        the start of a packet, where an MP4 can hold something else."""
        if (self.video_stream.codec_context.name != "h264"
                or all(nal == IDR for nal in self.gop_start_nal_types)):
            return
        shown = np.array([float(t) for t in self.gop_start_times_pts_s])
        first = int(np.searchsorted(shown, start, side="right")) - 1
        seen = set()
        with av_open(self.path, metadata_errors="ignore") as source:
            video = source.streams[self.video_stream.index]
            annexb = BitStreamFilterContext("h264_mp4toannexb", video)
            if first > 0:
                source.seek(self.gop_start_times_dts[first], stream=video)
            for packet in source.demux(video):
                if packet.pts is None or not packet.is_keyframe:
                    continue
                t = float(packet.pts * packet.time_base)
                gop = max(0, int(np.searchsorted(shown, t, side="right")) - 1)  # 0 if hidden
                if shown[gop] > end:
                    break
                if gop not in seen:
                    seen.add(gop)
                    nal = get_h264_nal_unit_type(b"".join(map(bytes, annexb.filter(packet))))
                    self.gop_start_nal_types[gop] = nal
                    self.gop_has_rasl[gop] = nal != IDR and t > shown[gop]

    def starts_clean(self, start: float, end: float) -> bool:
        """Whether no GOP between `start` and `end` needs the one before it, as in
        the files of most cameras."""
        clean = CLEAN.get(self.video_stream.codec_context.name, ())
        shown = [float(t) for t in self.gop_start_times_pts_s]
        first = max(0, int(np.searchsorted(shown, start, side="right")) - 1)
        return all(nal in clean
                   for nal, t in zip(self.gop_start_nal_types[first:], shown[first:]) if t < end)

    @functools.cached_property
    def lossless(self) -> bool:
        """Whether an H.264 video is stored without loss, which only its headers say."""
        codec = self.video_stream.codec_context
        if codec.name != "h264" or "4:4:4" not in (codec.profile or ""):
            return False
        said = ffbin.run([ffbin.ffmpeg_exe(), "-v", "info", "-nostats", "-i", self.path, "-map", "0:V:0",
                          "-c", "copy", "-frames:v", "1", "-bsf:v", "trace_headers", "-f", "null", "-"],
                         check=True, capture_output=True, text=True, errors="replace").stderr
        return re.search(r"qpprime_y_zero_transform_bypass_flag\s+1 = 1", said) is not None
