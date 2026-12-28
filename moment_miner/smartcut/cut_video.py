import heapq
import math
from collections.abc import Generator
from dataclasses import dataclass
from fractions import Fraction
from typing import cast

import av
import av.bitstream
import numpy as np
from av import VideoCodecContext, VideoStream
from av.codec.context import CodecContext, Flags
from av.container.input import InputContainer
from av.container.output import OutputContainer
from av.packet import Packet
from av.stream import Disposition
from av.video.frame import PictureType, VideoFrame

from ..probe import H265_FIELDS, HELD_S
from .media_container import NO_DTS, MediaContainer
from .nal_tools import CLEAN, IDR, get_h265_nal_unit_type, is_leading_picture_nal_type

COLORS = ("color_range", "color_primaries", "color_trc", "colorspace")
# Near-lossless. The newer codecs need less for the same picture.
CRF = {"hevc": 7, "av1": 7, "vp9": 7}
CRF_OTHERS = 3
# Stands for the decode time of the last packet before there is one.
NOTHING_WRITTEN = -100_000_000


@dataclass
class CutSegment:
    require_recode: bool
    start_time: Fraction
    end_time: Fraction
    gop_start_dts: int
    gop_end_dts: int
    gop_index: int


@dataclass
class FrameHeapItem:
    """Wrapper for frames in the heap, sorted by PTS"""
    pts: int | None
    frame: VideoFrame

    def __lt__(self, other: 'FrameHeapItem') -> bool:
        # Handle None PTS values by treating them as -1 (earliest)
        self_pts = self.pts if self.pts is not None else -1
        other_pts = other.pts if other.pts is not None else -1
        return self_pts < other_pts

def is_annexb(packet: Packet | bytes | None) -> bool:
        if packet is None:
            return False
        data = bytes(packet)
        return data[:3] == b'\0\0\x01' or data[:4] == b'\0\0\0\x01'

def copy_packet(p: Packet) -> Packet:
    packet = Packet(bytes(p))
    packet.pts = p.pts
    packet.dts = p.dts
    packet.duration = p.duration
    packet.time_base = p.time_base
    packet.stream = p.stream
    packet.is_keyframe = p.is_keyframe
    for side_data in p.iter_sidedata():
        packet.set_sidedata(side_data)
    return packet

def make_adjusted_segment_times(positive_segments: list[tuple[Fraction, Fraction]], media_container: MediaContainer) -> list[tuple[Fraction, Fraction]]:
    adjusted_segment_times = []
    EPSILON = Fraction(1, 1_000_000)
    for (s, e) in positive_segments:
        if s <= EPSILON:
            s = -10
        if e >= media_container.duration - EPSILON:
            e = media_container.duration + 10
        adjusted_segment_times.append((s + media_container.start_time, e + media_container.start_time))
    return adjusted_segment_times

def make_cut_segments(media_container: MediaContainer,
        positive_segments: list[tuple[Fraction, Fraction]]) -> list[CutSegment]:
    cut_segments = []
    source_cutpoints = [*media_container.gop_start_times_pts_s, media_container.start_time + media_container.duration + Fraction(1,10000)]
    p = 0
    for gop_idx, (i, o, i_dts, o_dts) in enumerate(zip(source_cutpoints[:-1], source_cutpoints[1:], media_container.gop_start_times_dts, media_container.gop_end_times_dts)):
        while p < len(positive_segments) and positive_segments[p][1] <= i:
            p += 1

        # Three cases: no overlap, complete overlap, and partial overlap
        if p == len(positive_segments) or o <= positive_segments[p][0]:
            pass
        elif i >= positive_segments[p][0] and o <= positive_segments[p][1]:
            cut_segments.append(CutSegment(False, i, o, i_dts, o_dts, gop_idx))
        else:
            if i > positive_segments[p][0]:
                cut_segments.append(CutSegment(True, i, positive_segments[p][1], i_dts, o_dts, gop_idx))
                p += 1
            while p < len(positive_segments) and positive_segments[p][1] < o:
                cut_segments.append(CutSegment(True, positive_segments[p][0], positive_segments[p][1], i_dts, o_dts, gop_idx))
                p += 1
            if p < len(positive_segments) and positive_segments[p][0] < o:
                cut_segments.append(CutSegment(True, positive_segments[p][0], o, i_dts, o_dts, gop_idx))

    return cut_segments

class PassthruAudioCutter:
    def __init__(self, media_container: MediaContainer, output_av_container: OutputContainer,
                 track_index: int) -> None:
        self.track = media_container.audio_tracks[track_index]

        self.out_stream = output_av_container.add_stream_from_template(self.track.av_stream, options={'x265-params': 'log_level=error'})

        self.out_stream.metadata.update(self.track.av_stream.metadata)
        self.out_stream.disposition = cast(Disposition, self.track.av_stream.disposition.value)
        self.segment_start_in_output = 0
        self.prev_dts = -100_000
        self.prev_pts = -100_000

    def segment(self, cut_segment: CutSegment) -> list[Packet]:
        in_tb = cast(Fraction, self.track.av_stream.time_base)
        if cut_segment.start_time <= 0:
            start = 0
        else:
            start_pts = round(cut_segment.start_time / in_tb)
            start = np.searchsorted(self.track.frame_times_pts, start_pts)
        end_pts = round(cut_segment.end_time / in_tb)
        end = np.searchsorted(self.track.frame_times_pts, end_pts)
        in_packets = self.track.packets[start : end]
        packets = []
        for p in in_packets:
            if p.dts is None or p.pts is None:
                continue
            packet = copy_packet(p)
            packet.stream = self.out_stream
            packet.pts = int(p.pts + (self.segment_start_in_output - cut_segment.start_time) / in_tb)
            packet.dts = int(p.dts + (self.segment_start_in_output - cut_segment.start_time) / in_tb)
            if packet.pts <= self.prev_pts:
                packet.pts = self.prev_pts + 1
            if packet.dts <= self.prev_dts:
                packet.dts = self.prev_dts + 1
            self.prev_pts = packet.pts
            self.prev_dts = packet.dts
            packets.append(packet)

        self.segment_start_in_output += cut_segment.end_time - cut_segment.start_time
        return packets

    def finish(self) -> list[Packet]:
        return []

class SubtitleCutter:
    def __init__(self, media_container: MediaContainer, output_av_container: OutputContainer, subtitle_track_index: int) -> None:
        self.track_i = subtitle_track_index
        self.packets = media_container.subtitle_tracks[subtitle_track_index]

        self.in_stream = media_container.av_container.streams.subtitles[subtitle_track_index]
        self.out_stream = output_av_container.add_stream_from_template(self.in_stream)
        self.out_stream.metadata.update(self.in_stream.metadata)
        self.out_stream.disposition = cast(Disposition, self.in_stream.disposition.value)
        self.segment_start_in_output = 0
        self.prev_pts = -100_000

        self.current_packet_i = 0

    def segment(self, cut_segment: CutSegment) -> list[Packet]:
        in_tb = cast(Fraction, self.in_stream.time_base)
        segment_start_pts = int(cut_segment.start_time / in_tb)
        segment_end_pts = int(cut_segment.end_time / in_tb)

        out_packets = []

        # TODO: This is the simplest implementation of subtitle cutting. Investigate more complex logic.
        # We include subtitles for the whole original time if the subtitle start time is included in the output
        # Good: simple, Bad: 1) if start is cut it's not shown at all 2) we can show a subtitle for too long if there is cut after it's shown
        while self.current_packet_i < len(self.packets):
            p = self.packets[self.current_packet_i]
            if p.pts < segment_start_pts:
                self.current_packet_i += 1
            elif p.pts >= segment_start_pts and p.pts < segment_end_pts:
                out_packets.append(p)
                self.current_packet_i += 1
            else:
                break

        for packet in out_packets:
            packet.stream = self.out_stream
            packet.pts = int(packet.pts - segment_start_pts + self.segment_start_in_output / in_tb)

            if packet.pts < self.prev_pts:
                packet.pts = self.prev_pts + 1
            packet.dts = packet.pts
            self.prev_pts = packet.pts
            self.prev_dts = packet.dts

        self.segment_start_in_output += cut_segment.end_time - cut_segment.start_time
        return out_packets

    def finish(self) -> list[Packet]:
        return []


class VideoCutter:
    def __init__(self, media_container: MediaContainer, output_av_container: OutputContainer) -> None:
        self.media_container = media_container
        self.encoder_inited = False

        self.enc_codec = None

        self.in_stream = media_container.video_stream
        # Assert time_base is not None once at initialization
        assert self.in_stream.time_base is not None, "Video stream must have a time_base"
        self.in_time_base: Fraction = self.in_stream.time_base

        # Open another container because seeking to beginning of the file is unreliable...
        self.input_av_container: InputContainer = av.open(media_container.path, 'r', metadata_errors='ignore')

        self.demux_iter = self.input_av_container.demux(self.in_stream)
        self.demux_saved_packet = None

        # Frame buffering for fetch_frame (using heap for efficient PTS ordering)
        self.frame_buffer = []
        self.frame_buffer_gop_dts = -1
        self.decoder = self.in_stream.codec_context

        codec = self.in_stream.codec_context
        self.codec_name = {'libdav1d': 'libaom-av1'}.get(codec.name, codec.name)  # AV1 is encoded by another library
        if self.codec_name != codec.name:
            # A template would name the decoder, which cannot encode.
            self.out_stream = cast(VideoStream, output_av_container.add_stream(self.codec_name, rate=self.in_stream.guessed_rate))
            self.out_stream.width = self.in_stream.width
            self.out_stream.height = self.in_stream.height
            if self.in_stream.sample_aspect_ratio is not None:
                self.out_stream.sample_aspect_ratio = self.in_stream.sample_aspect_ratio
        else:
            self.out_stream = output_av_container.add_stream_from_template(self.in_stream, options={'x265-params': 'log_level=error'})
        self.out_stream.metadata.update(self.in_stream.metadata)
        self.out_stream.disposition = cast(Disposition, self.in_stream.disposition.value)
        self.out_stream.time_base = self.in_stream.time_base
        if self.codec_name != codec.name:
            # It would encode 8-bit 4:2:0 without color tags.
            for part in ("pix_fmt", *COLORS):
                setattr(self.out_stream.codec_context, part, getattr(codec, part))

        filter_name = 'null'
        if codec.name in ('h264', 'hevc') and not is_annexb(codec.extradata):
            filter_name = f'{codec.name}_mp4toannexb'
        # MPEG-4 Visual family: optional filters for robustness (ASF/AVI tend to need this)
        elif codec.name in {'mpeg4', 'msmpeg4v3', 'msmpeg4v2', 'msmpeg4v1'}:
            filter_name = 'dump_extra'
        self.remux_bitstream_filter = av.bitstream.BitStreamFilterContext(filter_name, self.in_stream, self.out_stream)
        if 0 < (self.out_stream.codec_context.bit_rate or 0) < 1000:
            # The filter has just copied the source's values here. x264 counts in thousands and
            # does not open with 0 of them, although this encoder only gives the file its header.
            self.out_stream.codec_context.bit_rate = 1000

        self._normalize_output_codec_tag(output_av_container)

        # Assert out_stream time_base is not None once at initialization
        assert self.out_stream.time_base is not None, "Output stream must have a time_base"
        self.out_time_base: Fraction = self.out_stream.time_base

        self.last_dts = NOTHING_WRITTEN
        self.is_mp4_or_mov = output_av_container.format.name in ("mp4", "mov", "ipod")

        self.segment_start_in_output = 0

        # Which GOP was copied last, because the next one can need its frames
        self.last_remuxed_segment_gop_index = None
        self.is_first_remuxed_segment = True
        # Track decoder continuity between GOPs: last GOP end DTS consumed
        self._last_fetch_end_dts: int | None = None

        # While a segment is cut: the source's time at which a frame is still held
        # from before its start, and up to which its last one is held.
        self.held_start: Fraction | None = None
        self.held_end: Fraction | None = None

    def _normalize_output_codec_tag(self, output_av_container: OutputContainer) -> None:
        """Ensure codec tags are compatible with output container format."""

        container_name = output_av_container.format.name.lower() if output_av_container.format.name else ''
        out_codec_ctx = cast(CodecContext, self.out_stream.codec_context)
        # Use input codec name since output codec_context.name may be encoder name (e.g., 'libx265')
        in_codec_name = self.in_stream.codec_context.name

        is_mp4_mov_mkv = any(name in container_name for name in ('mp4', 'mov', 'matroska', 'webm'))
        is_mp4_or_mov = any(name in container_name for name in ('mp4', 'mov'))

        # Normalize MPEG-TS codec tags for MP4/MOV/MKV containers
        if is_mp4_mov_mkv and in_codec_name == 'h264' and self._is_mpegts_h264_tag(out_codec_ctx.codec_tag):
            out_codec_ctx.codec_tag = 'avc1'

        # For HEVC in MP4/MOV: use hev1 to keep VPS/SPS/PPS inline in the bitstream.
        # hvc1 strips parameter sets to extradata, but smartcut's x265-encoded segments
        # need their own VPS/SPS/PPS inline (via repeat-headers=1) since they differ from
        # the source encoder's. hev1 allows both extradata and inline parameter sets.
        if is_mp4_or_mov and in_codec_name in ('hevc', 'h265'):
            out_codec_ctx.codec_tag = 'hev1'
        elif is_mp4_mov_mkv and in_codec_name in ('hevc', 'h265') and self._is_mpegts_hevc_tag(out_codec_ctx.codec_tag):
            out_codec_ctx.codec_tag = 'hvc1'

    @staticmethod
    def _is_mpegts_h264_tag(codec_tag: str) -> bool:
        """Check if codec tag is MPEG-TS style H.264 tag."""
        return codec_tag == '\x1b\x00\x00\x00'

    @staticmethod
    def _is_mpegts_hevc_tag(codec_tag: str) -> bool:
        """Check if codec tag is MPEG-TS style HEVC tag."""
        return codec_tag in ('HEVC', '\x24\x00\x00\x00')

    def init_encoder(self) -> None:
        self.encoder_inited = True
        profile = self.out_stream.codec_context.profile

        codec_name = self.codec_name or ''
        if 'av1' in codec_name:
            self.codec_name = 'av1'
            profile = None
        if self.codec_name == 'vp9':
            if profile is not None:
                profile = profile[-1:]
                if int(profile) > 1:
                    raise ValueError("VP9 Profile 2 and Profile 3 are not supported by the encoder. Please select cutting on keyframes mode.")
        elif profile is not None:
            if 'Baseline' in profile:
                profile = 'baseline'
            elif 'High 4:4:4' in profile:
                profile = 'high444'
            elif 'Rext' in profile or 'Simple' in profile: # This is some sort of h265 extension. This might be the source of some issues I've had?
                profile = None
            else:
                profile = profile.lower().replace(':', '').replace(' ', '')

        self.encoding_options = {'crf': str(CRF.get(self.codec_name, CRF_OTHERS))}
        if profile is not None:
            self.encoding_options['profile'] = profile

        if self.codec_name == 'h264':
            # sps-id = 3. We try to avoid collisions with the existing SPS ids.
            # Particularly 0 is very commonly used. Technically we should probably try
            # to dynamically set this to a safe number, but it can be difficult to know
            # our detection is robust / correct.
            self.encoding_options['x264-params'] = 'sps-id=3'

        elif self.codec_name == 'hevc':
            # Get the encoder settings from input stream extradata.
            # In theory this should not work. The stuff in extradata is technically just comments set by the encoder.
            # Another issue is that the extradata format is going to be different depending on the encoder.
            # So this will likely only work if the input stream is encoded with x265 ¯\_(ツ)_/¯
            # However, this does make the testcases from fails -> passes.
            # And I've tested that it works on some real videos as well.
            # Maybe there is some option that I'm not setting correctly and there is a better way to get the correct value?

            assert self.in_stream is not None
            assert self.in_stream.codec_context is not None
            extradata = self.in_stream.codec_context.extradata
            x265_params = []
            try:
                if extradata is None:
                    raise ValueError("No extradata")
                options_str = str(extradata.split(b'options: ')[1][:-1], 'ascii')
                x265_params = options_str.split(' ')
                for i, o in enumerate(x265_params):
                    if ':' in o:
                        x265_params[i] = o.replace(':', ',')
                    if '=' not in o:
                        x265_params[i] = o + '=1'
            except Exception:
                pass

            # Repeat headers. This should be the same as `global_headers = False`,
            # but for some reason setting this explicitly is necessary with x265.
            x265_params.append('repeat-headers=1')

            # Disable encoder info SEI. Since smartcut only re-encodes frames at cut points,
            # having x265 write its encoding settings would be misleading - it doesn't
            # represent the original video's settings.
            x265_params.append('info=0')

            x265_params.append('log_level=error')

            # Not held down to the bit rate of the source, which encoded a second
            # time looks worse. The same for AV1 and VP9 below.
            x265_params += [f"crf={self.encoding_options['crf']}", 'strict-cbr=0', 'vbv-maxrate=0', 'vbv-bufsize=0']
            if self.media_container.held_ends:
                x265_params.append('bframes=0')  # these hold the source's own number
            self.encoding_options['x265-params'] = ':'.join(x265_params)

        if self.media_container.lossless:
            # ffmpeg's H.264 decoder, which many players use, shows garbage when
            # lossless frames follow others.
            del self.encoding_options['crf']  # which goes before `qp`, and at 10 bits has loss at 0
            self.encoding_options['qp'] = '0'
        if self.codec_name == 'av1':
            # At the default speed a frame takes seconds. The fastest normal one is
            # seven times as slow as the realtime mode, which also keeps the picture
            # better at the same `crf`, with 5% more bytes for these frames.
            self.encoding_options |= {'usage': 'realtime', 'cpu-used': '8'}
            self.encoding_options |= {part: str(int(getattr(self.in_stream.codec_context, part)))
                                      for part in COLORS}
        if self.codec_name in ('av1', 'vp9'):
            self.encoding_options['b'] = '0'
        if self.media_container.held_ends:
            # An MP4 ends with the frame that is decoded last, which has to be the
            # one that is shown last: with B-frames it is not.
            self.encoding_options['bf'] = '0'

    def one_frame(self) -> Fraction | float:
        """How long a frame lasts."""
        lasts = 1 / self.in_stream.guessed_rate
        # A frame that is repeated before an end has to come after the one it repeats.
        return min(lasts, HELD_S / 2) if self.media_container.held_ends else lasts

    def _fix_packet_timestamps(self, packet: Packet) -> None:
        """Fix packet DTS/PTS to ensure monotonic increase and PTS >= DTS."""
        packet.stream = self.out_stream
        packet.time_base = self.out_time_base

        # Treat garbage DTS values as None (can occur during encoder flush due to PyAV
        # reading uninitialized memory when frame is None during flush)
        # See: https://github.com/PyAV-Org/PyAV/issues/397
        #      https://github.com/PyAV-Org/PyAV/discussions/933
        if packet.dts is not None and (packet.dts < -900_000 or packet.dts > 1_000_000_000_000):
            packet.dts = None

        if packet.dts is not None:
            if packet.dts <= self.last_dts:
                packet.dts = self.last_dts + 1
            # Ensure PTS >= DTS (required by all container formats)
            # This check is separate from the monotonicity check above because
            # remux_segment may produce packets with DTS > PTS when adjusting
            # for B-frame delays after an encoded segment.
            if packet.pts is not None and packet.pts < packet.dts:
                packet.pts = packet.dts
            self.last_dts = packet.dts
        if packet.dts is None:
            # When DTS is None, use PTS as fallback (common for keyframes without B-frame reordering)
            # Ensure we don't use the sentinel value to avoid extremely negative DTS
            pts_value = packet.pts if packet.pts is not None else 0
            if self.last_dts < 0:
                # First packet with None DTS, use PTS
                packet.dts = pts_value
            else:
                # Subsequent packets, ensure monotonic increase
                # Don't jump DTS up to match PTS - just increment minimally to preserve PTS >= DTS
                packet.dts = self.last_dts + 1
            self.last_dts = packet.dts

    def _ensure_enc_codec(self) -> None:
        """Initialize enc_codec if not already set."""
        if self.enc_codec is not None:
            return

        muxing_codec = self.out_stream.codec_context
        enc_codec = cast(VideoCodecContext, CodecContext.create(self.codec_name, 'w'))

        if muxing_codec.rate is not None:
            enc_codec.rate = muxing_codec.rate
        enc_codec.options.update(self.encoding_options)

        # Leaving this here for future consideration: manually setting the bframe count seems to make sense in principle.
        # But atleast in the test suite, it seemed to cause more issues that in solves.
        # metadata_b_frames = max(self.in_stream.codec_context.max_b_frames, 1 if self.in_stream.codec_context.has_b_frames else 0)
        # enc_codec.max_b_frames = metadata_b_frames

        enc_codec.width = muxing_codec.width
        enc_codec.height = muxing_codec.height
        enc_codec.pix_fmt = muxing_codec.pix_fmt

        if muxing_codec.sample_aspect_ratio is not None:
            enc_codec.sample_aspect_ratio = muxing_codec.sample_aspect_ratio
        if self.codec_name == 'mpeg2video':
            enc_codec.time_base = Fraction(1, muxing_codec.rate)
        else:
            enc_codec.time_base = self.out_time_base

        if muxing_codec.bit_rate is not None:
            enc_codec.bit_rate = muxing_codec.bit_rate
        if muxing_codec.bit_rate_tolerance is not None:
            enc_codec.bit_rate_tolerance = muxing_codec.bit_rate_tolerance
        enc_codec.codec_tag = muxing_codec.codec_tag
        enc_codec.thread_type = "FRAME"
        self.enc_last_pts = -1
        self.enc_codec = enc_codec

    def _needs_the_gop_before(self, gop: int) -> bool:
        """Whether a GOP that is copied would lack frames, because it does not
        start with an IDR frame and the GOP before it is not in the clip."""
        source = self.media_container
        if self.last_remuxed_segment_gop_index == gop - 1:
            return False
        if self.codec_name == 'h264' and not source.gop_has_rasl[gop]:
            # Behind other frames its B-frames are put in the wrong order.
            return (source.gop_start_nal_types[gop] != IDR and self.segment_start_in_output > 0
                    and self.in_stream.codec_context.has_b_frames)
        # hybrid_recode_cra_segment tells the frames apart by decode times, which
        # the first GOP of an MKV can lack, and by types that only HEVC has.
        untimed = source.gop_start_times_dts[gop - 1] == NO_DTS
        return source.gop_has_rasl[gop] and (self.codec_name == 'h264' or untimed)

    def segment(self, cut_segment: CutSegment) -> list[Packet]:
        source = self.media_container
        self.held_start = cut_segment.start_time if cut_segment.start_time in source.held_starts else None
        self.held_end = cut_segment.end_time if cut_segment.end_time in source.held_ends else None
        if (self._needs_the_gop_before(cut_segment.gop_index)
                or (cut_segment.gop_index == 0 and source.starts_beside)
                or (self.held_end is not None and self.codec_name in CLEAN)):
            cut_segment.require_recode = True
        if not cut_segment.require_recode:  # a copied frame keeps the time it has in the source
            self.held_end = None

        if cut_segment.require_recode:
            packets = self.recode_segment(cut_segment)
        elif self._should_hybrid_recode_cra(cut_segment):
            # CRA GOP with leading pictures: recode leading pics, remux rest
            # Don't flush encoder - leading frames continue into existing encoder
            packets = self.hybrid_recode_cra_segment(cut_segment)
            # Update tracking variables (same as remux path)
            self.last_remuxed_segment_gop_index = cut_segment.gop_index
            self.is_first_remuxed_segment = False
        else:
            packets = self.flush_encoder()
            packets.extend(self.remux_segment(cut_segment))
            # Update tracking variables for the GOP that follows
            self.last_remuxed_segment_gop_index = cut_segment.gop_index
            self.is_first_remuxed_segment = False

        self.segment_start_in_output += cut_segment.end_time - cut_segment.start_time

        # FFmpeg lets an MP4 begin with its first stored picture. One that is stored
        # later and shown before it is hidden, unless it is decoded at 0 or earlier.
        if packets and self.is_mp4_or_mov and self.last_dts == NOTHING_WRITTEN:
            first = min(range(len(packets)), key=lambda i: packets[i].pts)
            if first and (packets[first].dts is None or packets[first].dts > 0):
                # The first decode time stays, because the clip's length counts from it. The
                # others follow at once: FFmpeg shows the picture too early by their distance.
                begin = min(packets[0].dts or 0, -first)
                for i, packet in enumerate(packets[:first + 1]):
                    packet.dts = begin + i

        for packet in packets:
            self._fix_packet_timestamps(packet)

        return self._with_durations(packets)

    def _with_durations(self, packets: list[Packet]) -> list[Packet]:
        """The encoder gives no durations. The MP4's last sample would then last 0,
        its edit list end where that sample starts, and every decoder drop the last
        frame of a cut that ends between keyframes. A copied frame's duration is
        the time until the next is decoded, not shown."""
        frame = round(self.one_frame() / self.out_time_base)
        for packet in packets:
            packet.duration = packet.duration or frame
        shown = sorted(packets, key=lambda p: p.pts)
        for packet, following in zip(shown, shown[1:]):
            packet.duration = max(1, min(packet.duration, following.pts - packet.pts))
        return packets

    def finish(self) -> list[Packet]:
        packets = self.flush_encoder()
        for packet in packets:
            self._fix_packet_timestamps(packet)

        self.input_av_container.close()

        return self._with_durations(packets)

    def recode_segment(self, s: CutSegment) -> list[Packet]:
        if not self.encoder_inited:
            self.init_encoder()
        result_packets = []

        self._ensure_enc_codec()
        assert self.enc_codec is not None

        # Prime decoder from previous GOP if this GOP has RASL frames
        # (RASL frames reference frames from before the CRA, so decoder needs previous GOP)
        decoder_priming_dts = None
        if (
            s.gop_index > 0
            and s.gop_index < len(self.media_container.gop_has_rasl)
            and self.media_container.gop_has_rasl[s.gop_index]
        ):
            decoder_priming_dts = self.media_container.gop_start_times_dts[s.gop_index - 1]

        for frame in self.fetch_frame(s.gop_start_dts, s.gop_end_dts, s.end_time, decoder_priming_dts):
            assert frame.pts is not None, "Frame pts should not be None after decoding"
            in_tb = frame.time_base if frame.time_base is not None else self.in_time_base
            if frame.pts * in_tb < s.start_time:
                continue
            if frame.pts * in_tb >= s.end_time:
                break

            out_tb = self.out_time_base if self.codec_name != 'mpeg2video' else self.enc_codec.time_base

            frame.pts = int(frame.pts - s.start_time / in_tb)

            frame.pts = int(frame.pts * in_tb / out_tb)
            frame.time_base = out_tb
            frame.pts = int(frame.pts + self.segment_start_in_output / out_tb)

            if frame.pts <= self.enc_last_pts:
                frame.pts = int(self.enc_last_pts + 1)
            self.enc_last_pts = frame.pts

            frame.pict_type = PictureType.NONE
            result_packets.extend(self.enc_codec.encode(frame))

        if self.codec_name == 'mpeg2video':
            for p in result_packets:
                p.pts = p.pts * p.time_base / self.out_time_base
                p.dts = p.dts * p.time_base / self.out_time_base
                p.time_base = self.out_time_base
        return result_packets

    def remux_segment(self, s: CutSegment) -> list[Packet]:
        result_packets = []
        segment_start_pts = int(s.start_time / self.in_time_base)

        for packet in self.fetch_packet(s.gop_start_dts, s.gop_end_dts):
            # Apply timing adjustments
            segment_start_offset = self.segment_start_in_output / self.out_time_base
            pts = packet.pts if packet.pts else 0
            packet.pts = int((pts - segment_start_pts) * self.in_time_base / self.out_time_base + segment_start_offset)
            if packet.dts is not None:
                packet.dts = int((packet.dts - segment_start_pts) * self.in_time_base / self.out_time_base + segment_start_offset)

            result_packets.extend(self.remux_bitstream_filter.filter(packet))

        result_packets.extend(self.remux_bitstream_filter.filter(None))

        self.remux_bitstream_filter.flush()

        # With B-frames, the first frames are decoded at the times of frames before
        # the clip. Behind a frame that was held for a minute that is a minute
        # before the start, and the file counts it into its length.
        frame = round(self.one_frame() / self.out_time_base)
        early = [p for p in result_packets if p.dts is not None and p.dts < 0]
        for i, p in enumerate(early):
            p.dts = max(p.dts, (i - len(early)) * frame)
        return result_packets

    def _should_hybrid_recode_cra(self, s: CutSegment) -> bool:
        """
        Check if this segment should use hybrid recode (recode leading pictures only).
        This is needed when:
        1. GOP has RASL frames (they reference frames before the CRA)
        2. There's discontinuity before this point (content was skipped/cut)
        """
        # Check 1: GOP must have RASL frames
        if s.gop_index < 0 or s.gop_index >= len(self.media_container.gop_has_rasl):
            return False
        if not self.media_container.gop_has_rasl[s.gop_index]:
            return False

        # Check 2: Must have discontinuity before this point
        has_discontinuity = (
            (self.is_first_remuxed_segment and s.gop_index > 0) or
            (self.last_remuxed_segment_gop_index is not None and s.gop_index > self.last_remuxed_segment_gop_index + 1)
        )
        return has_discontinuity

    def hybrid_recode_cra_segment(self, s: CutSegment) -> list[Packet]:
        """
        Hybrid recode for CRA GOPs: recode only leading pictures (RASL/RADL),
        remux CRA + trailing pictures unchanged.
        """
        if not self.encoder_inited:
            self.init_encoder()

        result_packets: list[Packet] = []

        # Same reference point as remux_segment
        segment_start_pts = int(s.start_time / self.in_time_base)
        segment_start_offset = self.segment_start_in_output / self.out_time_base

        # Get leading boundary
        leading_end_dts = self.media_container.gop_leading_end_dts[s.gop_index]
        assert leading_end_dts is not None, "hybrid_recode_cra_segment called without leading pictures"

        self._ensure_enc_codec()
        assert self.enc_codec is not None

        # Decoder priming for RASL reference frames
        decoder_priming_dts = None
        if s.gop_index > 0:
            decoder_priming_dts = self.media_container.gop_start_times_dts[s.gop_index - 1]

        # Decode leading + CRA frames, collect packets for later remux
        collected_packets: list[Packet] = []
        all_frames: list[VideoFrame] = []

        for frame in self.fetch_frame(s.gop_start_dts, leading_end_dts, s.end_time,
                                       decoder_priming_dts, collected_packets):
            if frame.pts is not None:
                all_frames.append(frame)

        # Get CRA PTS (collected_packets has only non-leading packets, i.e., just CRA)
        assert len(collected_packets) > 0, "No CRA packet found in GOP"
        cra_pts = collected_packets[0].pts
        assert cra_pts is not None, "CRA packet has no PTS"

        # Get GOP start time to filter out priming frames from previous GOPs
        gop_start_time = self.media_container.gop_start_times_pts_s[s.gop_index]

        # Leading frames: PTS >= GOP start AND PTS < CRA PTS (will be encoded)
        # Filter by GOP start to exclude priming frames from previous GOPs
        leading_frames = [
            f for f in all_frames
            if f.pts is not None
            and f.pts * (f.time_base if f.time_base is not None else self.in_time_base) >= gop_start_time
            and f.pts < cra_pts
        ]
        leading_frames.sort(key=lambda f: f.pts if f.pts is not None else 0)

        # Encode leading frames with same timing formula as remux_segment
        for frame in leading_frames:
            assert frame.pts is not None
            # Same formula as remux_segment
            frame.pts = int((frame.pts - segment_start_pts) * self.in_time_base / self.out_time_base + segment_start_offset)
            frame.time_base = self.out_time_base

            if frame.pts <= self.enc_last_pts:
                frame.pts = int(self.enc_last_pts + 1)
            self.enc_last_pts = frame.pts

            frame.pict_type = PictureType.NONE
            result_packets.extend(self.enc_codec.encode(frame))

        result_packets.extend(self.flush_encoder())

        # Fix encoder DTS
        for p in result_packets:
            if p.dts is None or p.dts > 1_000_000_000_000:
                p.dts = p.pts

        # Remux: collected packets (CRA, leading already filtered in fetch_frame) + trailing
        # Handle in one loop with same timing as remux_segment
        remux_packets = list(collected_packets)
        remux_packets.extend(self.fetch_packet(leading_end_dts, s.gop_end_dts))

        for packet in remux_packets:
            pts = packet.pts if packet.pts else 0
            packet.pts = int((pts - segment_start_pts) * self.in_time_base / self.out_time_base + segment_start_offset)
            if packet.dts is not None:
                packet.dts = int((packet.dts - segment_start_pts) * self.in_time_base / self.out_time_base + segment_start_offset)
            result_packets.extend(self.remux_bitstream_filter.filter(packet))

        result_packets.extend(self.remux_bitstream_filter.filter(None))
        self.remux_bitstream_filter.flush()

        return result_packets

    def flush_encoder(self) -> list[Packet]:
        if self.enc_codec is None:
            return []

        result_packets = self.enc_codec.encode()

        if self.codec_name == 'mpeg2video':
            for p in result_packets:
                if p.time_base is not None:
                    if p.pts is not None:
                        p.pts = int(p.pts * p.time_base / self.out_time_base)
                    if p.dts is not None:
                        p.dts = int(p.dts * p.time_base / self.out_time_base)
                p.time_base = self.out_time_base

        self.enc_codec = None
        return result_packets

    def fetch_packet(self, target_dts: int, end_dts: int) -> Generator[Packet, None, None]:
        # First, check if we have a saved packet from previous call
        if self.demux_saved_packet is not None:
            saved_dts = self.demux_saved_packet.dts if self.demux_saved_packet.dts is not None else NO_DTS
            if saved_dts >= target_dts:
                if saved_dts <= end_dts:
                    packet = self.demux_saved_packet
                    self.demux_saved_packet = None
                    yield packet
                else:
                    # Saved packet is beyond our end range, don't yield it
                    return
            else:
                # Saved packet is before our target, clear it
                self.demux_saved_packet = None

        sought = False
        for packet in self.demux_iter:
            in_dts = packet.dts if packet.dts is not None else NO_DTS

            # Skip packets before target_dts
            if packet.pts is None or in_dts < target_dts:
                diff = (target_dts - in_dts) * self.in_time_base
                if in_dts > 0 and diff > 120:
                    # Once: where no keyframe lies in between, it is the same place
                    # again, and would be for ever.
                    if not sought:
                        sought = True
                        self.input_av_container.seek(int(target_dts - 30 / self.in_time_base), stream=self.in_stream)
                    # Clear saved packet after seek since iterator position changed
                    self.demux_saved_packet = None
                continue

            # Check if packet exceeds end_dts
            if in_dts > end_dts:
                # Save this packet for next call and stop iteration
                self.demux_saved_packet = packet
                return

            # Packet is in our target range, yield it
            yield packet

    def fetch_frame(self, *args) -> Generator[VideoFrame, None, None]:
        """The frames of `_decode`, and those that are held at the segment's start
        and end. A part that starts while a frame is held has no picture until the
        next one, and one that ends so is too short, because the frame gets the
        length of any other."""
        def shown_at(t: Fraction) -> VideoFrame:
            frame = self.shown
            frame.pts, frame.time_base = math.ceil(t / self.in_time_base), self.in_time_base
            return frame

        start = self.held_start
        for frame in self._decode(*args):
            if frame.interlaced_frame:
                if self.codec_name == 'hevc':
                    raise RuntimeError(H265_FIELDS)
                # Encoded as progressive, a player shows it with both fields at once.
                if not self.enc_codec.is_open:
                    self.enc_codec.flags |= Flags.interlaced_dct | Flags.interlaced_me
            if start is not None and frame.pts * (frame.time_base or self.in_time_base) >= start:
                yield shown_at(start)
                start = None
            # Kept for the next part too, which can start while it is still held.
            self.shown = frame
            yield frame
        if start is not None:
            yield shown_at(start)
        if self.held_end is not None:
            self.media_container.repeated += 1
            yield shown_at(self.held_end - self.one_frame())

    def _decode(self, gop_start_dts: int, gop_end_dts: int, end_time: Fraction, decoder_priming_dts: int | None = None, collect_packets: list[Packet] | None = None) -> Generator[VideoFrame, None, None]:
        # Check if previous iteration consumed exactly to this GOP start
        continuous = self._last_fetch_end_dts is not None and (self._last_fetch_end_dts in (gop_end_dts, gop_start_dts))
        self._last_fetch_end_dts = gop_end_dts

        # Choose actual start DTS. Allow priming from previous GOP unless we're either still in the same GOP or continuing to the next one.
        start_dts = gop_start_dts if continuous else (decoder_priming_dts if decoder_priming_dts is not None else gop_start_dts)

        # Initialize or reset for new GOP boundary unless continuous
        if self.frame_buffer_gop_dts != gop_start_dts and not continuous:
            self.frame_buffer = []
            self.frame_buffer_gop_dts = gop_start_dts
            self.decoder.flush_buffers()

        # If asked to start earlier than GOP, seek and clear state (skip if continuous)
        if start_dts < gop_start_dts and not continuous:
            try:
                self.decoder.flush_buffers()
                self.frame_buffer = []
                self.input_av_container.seek(start_dts, stream=self.in_stream)
                self.demux_saved_packet = None
              # Recreate demux iterator after an explicit seek to ensure position is honored
                self.demux_iter = self.input_av_container.demux(self.in_stream)

            except Exception:
                pass

        # Process packets and yield frames when safe
        current_dts = gop_start_dts

        for packet in self.fetch_packet(start_dts, gop_end_dts):
            current_dts = packet.dts if packet.dts is not None else current_dts

            # Collect packets for remuxing if requested (hybrid recode path)
            # Skip: priming packets (dts < gop_start_dts), leading pictures (RASL/RADL)
            if collect_packets is not None:
                packet_dts = packet.dts if packet.dts is not None else current_dts
                should_collect = packet_dts >= gop_start_dts  # Skip priming packets
                if should_collect and self.codec_name == 'hevc':
                    nal_type = get_h265_nal_unit_type(bytes(packet))
                    if is_leading_picture_nal_type(nal_type):
                        should_collect = False
                if should_collect:
                    collect_packets.append(copy_packet(packet))

            # Decode packet and add frames to buffer
            for frame in self.decoder.decode(packet):
                heap_item = FrameHeapItem(frame.pts, frame)
                heapq.heappush(self.frame_buffer, heap_item)

            # Release frames that are safe (buffer_lowest_pts <= current_dts)
            BUFFERED_FRAMES_COUNT = 15 # We need this to be quite high, b/c GENPTS is on and we can't know if the pts values are real or fake
            while len(self.frame_buffer) > BUFFERED_FRAMES_COUNT:
                lowest_heap_item = self.frame_buffer[0]  # Peek at heap minimum
                frame = lowest_heap_item.frame
                frame_pts = lowest_heap_item.pts if lowest_heap_item.pts is not None else -1
                frame_time_base = frame.time_base if frame.time_base is not None else self.in_time_base

                # Only process frames that are safe to release (frame_pts <= current_dts)
                if frame_pts <= current_dts:
                    if frame_pts * frame_time_base < end_time:
                        heapq.heappop(self.frame_buffer)  # Remove from heap
                        yield frame
                    else:
                        # Safe frame is beyond end_time - we're done since all frames from now would be beyond end time
                       return
                else:
                    break

        # Final flush of the decoder
        try:
            for frame in self.decoder.decode(None):
                heap_item = FrameHeapItem(frame.pts, frame)
                heapq.heappush(self.frame_buffer, heap_item)
        except Exception:
            pass

        # Yield remaining frames within time range
        while self.frame_buffer:
            # Peek at the next frame without popping it
            next_frame = self.frame_buffer[0]
            frame = next_frame.frame
            frame_time_base = frame.time_base if frame.time_base is not None else self.in_time_base

            if (next_frame.pts is not None and
                next_frame.pts * frame_time_base < end_time):
                # Frame is within time range, pop and yield it
                heapq.heappop(self.frame_buffer)
                yield frame
            else:
                # Frame is outside time range, stop processing (leave it in buffer)
                break

def smart_cut(media_container: MediaContainer, positive_segments: list[tuple[Fraction, Fraction]], out_path: str) -> None:
    adjusted_segment_times = make_adjusted_segment_times(positive_segments, media_container)
    cut_segments = make_cut_segments(media_container, adjusted_segment_times)

    with av.open(out_path, 'w') as output_av_container:
        output_av_container.metadata['ENCODED_BY'] = 'smartcut 1.7'
        if shot_at := media_container.av_container.metadata.get('creation_time'):
            output_av_container.metadata['creation_time'] = shot_at

        # Preserve container attachments (e.g., MKV attachments) when supported by the output format
        if any(x in output_av_container.format.name for x in ('matroska', 'webm')):
            for in_stream in media_container.av_container.streams:
                if in_stream.type == 'attachment':
                    output_av_container.add_stream_from_template(in_stream)

        generators = [
            VideoCutter(media_container, output_av_container),
            *(PassthruAudioCutter(media_container, output_av_container, i) for i in range(len(media_container.audio_tracks))),
            *(SubtitleCutter(media_container, output_av_container, i) for i in range(len(media_container.subtitle_tracks))),
        ]

        output_av_container.start_encoding()
        for s in cut_segments:
            assert s.start_time < s.end_time, f"Invalid segment: start_time {s.start_time} >= end_time {s.end_time}"
            for g in generators:
                for packet in g.segment(s):
                    if packet.dts is not None and packet.dts < -900_000:
                        packet.dts = None
                    output_av_container.mux(packet)
        for g in generators:
            for packet in g.finish():
                output_av_container.mux(packet)
