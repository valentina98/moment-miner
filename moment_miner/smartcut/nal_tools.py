# The type of an H.264 frame that nothing after it reaches behind, and those of
# HEVC.
IDR = 5
CLEAN = {"h264": (IDR,), "hevc": (19, 20)}


def get_h265_nal_unit_type(packet_data: bytes) -> int | None:
    """
    Extract NAL unit type from H.265/HEVC packet data.
    For packets with multiple NAL units, prioritizes picture NAL types (0-21)
    over metadata types (32-40). Returns safe keyframes first (16-20), then
    other picture types, then metadata.

    H.265 NAL unit types:
    - 0-21: Picture NAL types (actual video data, priority over metadata)
    - 16-18: BLA frames (safe cut points)
    - 19, 20: IDR frames (safe cut points)
    - 21: CRA frame (not safe for cutting due to RASL pictures)
    - 32-34: VPS, SPS, PPS (parameter sets)
    - 35: AUD (Access Unit Delimiter)
    """
    if not packet_data or len(packet_data) < 6:
        return None

    data = bytes(packet_data)

    # H.265 in MP4 containers uses length-prefixed NAL units, not Annex B start codes
    # Try MP4/ISOBMFF format first (4-byte length prefix)
    # But avoid false positive detection of Annex B start codes (0x00000001)
    if len(data) >= 6:
        # Read the first NAL unit length (big-endian 4 bytes)
        nal_length = int.from_bytes(data[:4], byteorder='big')
        # Avoid misinterpreting Annex B start codes as MP4 lengths
        # Annex B start codes are 0x00000001 or 0x000001, which would be lengths 1 or very small
        if nal_length > 4 and nal_length <= len(data) - 4:
            # Found valid length-prefixed NAL units - scan all of them
            nal_types_found = []
            i = 0
            while i < len(data) - 4:
                nal_len = int.from_bytes(data[i:i+4], byteorder='big')
                if nal_len < 2 or nal_len > len(data) - i - 4:
                    break  # Invalid NAL length
                if i + 5 < len(data):
                    nal_type = (data[i + 4] >> 1) & 0x3F
                    nal_types_found.append(nal_type)
                    # Found safe keyframe - prioritize these
                    if nal_type in [16, 17, 18, 19, 20]:  # BLA or IDR frames
                        return nal_type
                i += 4 + nal_len

            # No safe keyframes found, prioritize picture types (0-21) over metadata (32-40)
            if nal_types_found:
                # First check for CRA frames (21) - these are picture types but need special handling
                for nal_type in nal_types_found:
                    if nal_type == 21:  # CRA frame
                        return nal_type
                # Then check for any other picture NAL types (0-15)
                for nal_type in nal_types_found:
                    if 0 <= nal_type <= 15:  # Other picture types
                        return nal_type
                # Finally return first metadata type if no pictures found
                return nal_types_found[0]

    # Try Annex B format (start codes) - search entire packet for safe keyframes
    nal_types_found = []
    i = 0
    while i < len(data) - 5:  # H.265 needs 2 bytes for NAL header
        if data[i:i+4] == b'\x00\x00\x00\x01':
            if i + 6 <= len(data):
                nal_header = data[i+4:i+6]
                nal_type = (nal_header[0] >> 1) & 0x3F
                nal_types_found.append(nal_type)
                # Found safe keyframe - prioritize these
                if nal_type in [16, 17, 18, 19, 20]:  # BLA or IDR frames
                    return nal_type
            i += 4
        elif data[i:i+3] == b'\x00\x00\x01':
            if i + 5 <= len(data):
                nal_header = data[i+3:i+5]
                nal_type = (nal_header[0] >> 1) & 0x3F
                nal_types_found.append(nal_type)
                # Found safe keyframe - prioritize these
                if nal_type in [16, 17, 18, 19, 20]:  # BLA or IDR frames
                    return nal_type
            i += 3
        else:
            i += 1

    # No safe keyframes found, prioritize picture types (0-21) over metadata (32-40)
    if nal_types_found:
        # First check for CRA frames (21) - these are picture types but need special handling
        for nal_type in nal_types_found:
            if nal_type == 21:  # CRA frame
                return nal_type

        # Then check for any other picture NAL types (0-15)
        for nal_type in nal_types_found:
            if 0 <= nal_type <= 15:  # Other picture types
                return nal_type

        # Finally return first metadata type if no pictures found
        return nal_types_found[0]

    return None


def is_safe_h264_keyframe_nal(nal_type: int | None) -> bool:
    """
    Check if an H.264 NAL type represents a safe keyframe for cutting.

    Args:
        nal_type: H.264 NAL unit type (int)

    Returns:
        bool: True if this NAL type is safe for cutting
    """
    if nal_type is None:
        return True # Can't know for sure
    # Accept IDR frames (5), SEI (6), and parameter sets (7,8) as cutting points
    return nal_type in [5, 6, 7, 8]


def is_safe_h265_keyframe_nal(nal_type: int | None) -> bool:
    """
    Check if an H.265 NAL type represents a safe keyframe for cutting.

    Args:
        nal_type: H.265 NAL unit type (int)

    Returns:
        bool: True if this NAL type is safe for cutting
    """
    if nal_type is None:
        return True  # Can't know for sure
    # Accept BLA(16,17,18), IDR(19,20), CRA(21) frames and parameter sets (32,33,34)
    return nal_type in [16, 17, 18, 19, 20, 21, 32, 33, 34]


def is_rasl_nal_type(nal_type: int | None) -> bool:
    """
    Check if NAL type is RASL (Random Access Skipped Leading).

    RASL pictures (types 8-9) reference frames from before the associated CRA point.
    When cutting at a CRA frame, RASL pictures become undecodable because their
    reference frames are missing. They must be recoded to be properly displayed.

    Args:
        nal_type: H.265 NAL unit type (int)

    Returns:
        bool: True if this is a RASL NAL type
    """
    if nal_type is None:
        return False
    return nal_type in [8, 9]  # RASL_N (8), RASL_R (9)


def is_radl_nal_type(nal_type: int | None) -> bool:
    """
    Check if NAL type is RADL (Random Access Decodable Leading).

    RADL pictures (types 6-7) are leading pictures that do NOT reference frames
    before the associated IRAP point. They can be decoded without priming from
    a previous GOP.

    Args:
        nal_type: H.265 NAL unit type (int)

    Returns:
        bool: True if this is a RADL NAL type
    """
    if nal_type is None:
        return False
    return nal_type in [6, 7]  # RADL_N (6), RADL_R (7)


def is_leading_picture_nal_type(nal_type: int | None) -> bool:
    """
    Check if NAL type is a leading picture (RASL or RADL).

    Leading pictures are displayed before the associated IRAP in presentation order
    but decoded after. When cutting at an IRAP that has RASL pictures, all leading
    pictures (both RASL and RADL) should be recoded together for simplicity,
    especially when they are interleaved in PTS order.

    Args:
        nal_type: H.265 NAL unit type (int)

    Returns:
        bool: True if this is a leading picture NAL type (RASL or RADL)
    """
    return is_rasl_nal_type(nal_type) or is_radl_nal_type(nal_type)


def get_h264_nal_unit_type(packet_data: bytes) -> int | None:
    """
    Extract NAL unit type from H.264/AVC packet data.
    For packets with multiple NAL units, prioritizes picture NAL types (1-5)
    over metadata types (6-9). Returns type 5 (IDR) if found, otherwise
    returns the most important picture type, or first metadata type if no pictures.

    H.264 NAL unit types:
    - 5: IDR frame (safe cut point)
    - 1-4: Non-IDR slices (picture data, priority over metadata)
    - 7, 8: SPS, PPS (parameter sets)
    - 9: AUD (Access Unit Delimiter)
    """
    if not packet_data or len(packet_data) < 5:
        return None

    data = bytes(packet_data)

    # H.264 in MP4 containers uses length-prefixed NAL units, not Annex B start codes
    # Try MP4/ISOBMFF format first (4-byte length prefix)
    # But avoid false positive detection of Annex B start codes (0x00000001)
    if len(data) >= 5:
        # Read the first NAL unit length (big-endian 4 bytes)
        nal_length = int.from_bytes(data[:4], byteorder='big')
        # Avoid misinterpreting Annex B start codes as MP4 lengths
        # Annex B start codes are 0x00000001 or 0x000001, which would be lengths 1 or very small
        if nal_length > 4 and nal_length <= len(data) - 4:
            # Found valid length-prefixed NAL unit
            nal_header = data[4]
            nal_unit_type = nal_header & 0x1F  # H.264 uses lower 5 bits
            return nal_unit_type

    # Try Annex B format (start codes) - search for best NAL type
    nal_types_found = []
    i = 0
    while i < len(data) - 4:
        if data[i:i+4] == b'\x00\x00\x00\x01':
            if i + 4 < len(data):
                nal_header = data[i+4]
                nal_type = nal_header & 0x1F
                nal_types_found.append(nal_type)
                if nal_type == 5:  # Found IDR frame - highest priority!
                    return 5
            i += 4
        elif data[i:i+3] == b'\x00\x00\x01':
            if i + 3 < len(data):
                nal_header = data[i+3]
                nal_type = nal_header & 0x1F
                nal_types_found.append(nal_type)
                if nal_type == 5:  # Found IDR frame - highest priority!
                    return 5
            i += 3
        else:
            i += 1

    # No IDR found, prioritize picture types (1-4) over metadata types (6-9)
    if nal_types_found:
        # Look for any picture NAL types first
        for nal_type in nal_types_found:
            if 1 <= nal_type <= 4:  # Non-IDR picture types
                return nal_type
        # If no picture types, return first metadata type
        return nal_types_found[0]

    return None
