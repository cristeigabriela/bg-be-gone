"""The image formats bg-be-gone opens and saves, in one place.

The GTK frontend (system Python) and the worker (its own venv) both import
this module, so it uses only the standard library. The file dialog filters,
drag and drop, the batch folder scan and the save dialog all read from here.

The worker decodes every format in READ_FORMATS with Pillow, plus pi-heif for
HEIC/HEIF. The frontend previews with GdkPixbuf and asks the worker for a PNG
when no GdkPixbuf loader is installed for the format.
"""
import os
import struct
from dataclasses import dataclass
from enum import Enum
from typing import Optional


class Animation(Enum):
    """Whether an image has more than one frame, or a format can hold them."""

    STILL = "still"
    ANIMATED = "animated"


class Alpha(Enum):
    """Whether a result has a transparent background to keep."""

    TRANSPARENT = "transparent"
    FLATTENED = "flattened"


class Transparency(Enum):
    """How much of a cut-out's transparency a format keeps."""

    ALPHA = "alpha"          # an alpha channel: soft edges and all
    ON_OFF = "on_off"        # each pixel clear or opaque, so soft edges go jagged
    NONE = "none"            # every pixel opaque


@dataclass(frozen=True)
class ImageFormat:
    name: str              # shown in dialogs and messages
    suffixes: tuple        # lower case, with the dot; the first is the one we write
    mime_types: tuple
    animation: Animation
    transparency: Transparency

    @property
    def suffix(self):
        return self.suffixes[0]


PNG = ImageFormat("PNG", (".png", ".apng"), ("image/png",), Animation.STILL,
                  Transparency.ALPHA)
JPEG = ImageFormat("JPEG", (".jpg", ".jpeg", ".jpe"), ("image/jpeg",), Animation.STILL,
                   Transparency.NONE)
WEBP = ImageFormat("WebP", (".webp",), ("image/webp",), Animation.ANIMATED, Transparency.ALPHA)
AVIF = ImageFormat("AVIF", (".avif",), ("image/avif",), Animation.STILL, Transparency.ALPHA)
HEIF = ImageFormat("HEIF", (".heic", ".heif"), ("image/heic", "image/heif"), Animation.STILL,
                   Transparency.ALPHA)
TIFF = ImageFormat("TIFF", (".tif", ".tiff"), ("image/tiff",), Animation.STILL,
                   Transparency.ALPHA)
# Pillow writes an RGBA BMP as 32-bit BI_RGB, whose fourth byte is reserved:
# readers, Pillow included, show it opaque.
BMP = ImageFormat("BMP", (".bmp",), ("image/bmp",), Animation.STILL, Transparency.NONE)
GIF = ImageFormat("GIF", (".gif",), ("image/gif",), Animation.ANIMATED, Transparency.ON_OFF)

READ_FORMATS = (PNG, JPEG, WEBP, AVIF, HEIF, TIFF, BMP, GIF)
# What a batch can write a still as: what the Pillow wheels the worker installs
# encode. HEIF is read only, as pi-heif is libheif's decode-only build.
STILL_WRITE_FORMATS = (PNG, JPEG, WEBP, AVIF, TIFF, BMP, GIF)
READ_SUFFIXES = tuple(s for f in READ_FORMATS for s in f.suffixes)
MIME_TYPES = tuple(m for f in READ_FORMATS for m in f.mime_types)


def format_of(path):
    """The format a file name says it is, or None for one we don't read."""
    suffix = os.path.splitext(path)[1].lower()
    return next((f for f in READ_FORMATS if suffix in f.suffixes), None)


def is_readable(path):
    return format_of(path) is not None


def can_animate(path):
    fmt = format_of(path)
    return fmt is not None and fmt.animation is Animation.ANIMATED


def save_formats(alpha):
    """What a still result can be saved as. JPEG has no alpha channel, so it is
    offered only once the background is flattened."""
    if alpha is Alpha.TRANSPARENT:
        return (PNG, WEBP)
    return (PNG, WEBP, JPEG)


# What a batch writes, by the key its request and the settings file name it with.
BATCH_OUTPUTS = {"png": PNG, "webp": WEBP, "jpeg": JPEG}


def batch_output_key(fmt):
    """The key BATCH_OUTPUTS names `fmt` by."""
    return next(key for key, value in BATCH_OUTPUTS.items() if value is fmt)


# libwebp's ANIMATION_FLAG, in the flags byte of an extended (VP8X) header.
_WEBP_ANIMATION_FLAG = 0x02
# The PNG signature, and the chunks that settle it: the APNG spec puts acTL
# before the first IDAT, so reaching IDAT, or the end, first means a still.
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PNG_ANIMATION_CHUNK, _PNG_IMAGE_CHUNK, _PNG_END_CHUNK = b"acTL", b"IDAT", b"IEND"
# A chunk's header (its length and type) and its CRC, around its data.
_PNG_CHUNK_HEADER, _PNG_CHUNK_CRC = 8, 4
# A GIF's signatures, and the blocks that follow its header: an image (one
# frame), an extension (data about the next frame, or the file), the end.
_GIF_SIGNATURES = (b"GIF87a", b"GIF89a")
_GIF_IMAGE, _GIF_EXTENSION, _GIF_TRAILER = 0x2C, 0x21, 0x3B
# A colour table follows its descriptor when this flag is set. The low three
# bits give its size: 2^(bits + 1) colours, of 3 bytes each.
_GIF_COLOUR_TABLE_FLAG, _GIF_COLOUR_TABLE_SIZE_BITS = 0x80, 0x07
_GIF_BYTES_PER_COLOUR = 3


def animation_in(path):
    """Whether a PNG, WebP or GIF file animates, from its structure alone.

    Read by content, not by name, so a folder can be sorted without decoding
    it: only an extended (VP8X) WebP, a PNG with an acTL chunk or a GIF with
    a second image animates. A file that can't be read, or is none of these,
    counts as a still: a batch then reports it like any other image it can't
    read, or animates.
    """
    return Animation.STILL if animated_format(path) is None else Animation.ANIMATED


def animated_format(path):
    """The format an animated file is, by content as animation_in reads it;
    None for a still."""
    try:
        with open(path, "rb") as f:
            head = f.read(21)
            if head.startswith(_PNG_SIGNATURE):
                return PNG if _png_animates(f) else None
            if head[:6] in _GIF_SIGNATURES:
                return GIF if _gif_animation(f) is Animation.ANIMATED else None
    except OSError:
        return None
    if len(head) < 21 or head[0:4] != b"RIFF" or head[8:12] != b"WEBP" \
            or head[12:16] != b"VP8X":
        return None
    return WEBP if head[20] & _WEBP_ANIMATION_FLAG else None


def result_suffix(path, fmt):
    """The suffix a batch gives the result of `path`, written in its own
    format `fmt`: the source's own spelling when it names that format
    (".apng" stays ".apng", ".jpeg" stays ".jpeg"), else the format's."""
    suffix = os.path.splitext(path)[1].lower()
    return suffix if suffix in fmt.suffixes else fmt.suffix


def output_suffix(path, still):
    """The suffix a batch writes `path`'s result under: `still`'s, unless
    the file animates, which keeps its own format."""
    animated = animated_format(path)
    return still.suffix if animated is None else result_suffix(path, animated)


def _png_animates(f):
    """Walk a PNG's chunk headers, from just after its signature, to acTL,
    IDAT, IEND or the end of the file. Only the headers are read."""
    size = os.fstat(f.fileno()).st_size
    at = len(_PNG_SIGNATURE)
    while at + _PNG_CHUNK_HEADER <= size:
        f.seek(at)
        length, kind = struct.unpack(">I4s", f.read(_PNG_CHUNK_HEADER))
        if kind == _PNG_ANIMATION_CHUNK:
            return True
        if kind in (_PNG_IMAGE_CHUNK, _PNG_END_CHUNK):
            return False
        # Each step moves past at least a header, so the walk ends at the
        # file's end, even when a damaged length points far beyond it.
        at += _PNG_CHUNK_HEADER + length + _PNG_CHUNK_CRC
    return False


def _gif_animation(f):
    """Walk a GIF's blocks, from its start, to a second image or the end.

    Only the block sizes are read: each image's data is skipped, never decoded.
    """
    f.seek(10)                                  # signature, then screen width and height
    screen = f.read(3)                          # flags, background colour, aspect
    if len(screen) < 3:
        return Animation.STILL
    _skip_colour_table(f, screen[0])
    images = 0
    while True:
        block = f.read(1)
        if not block or block[0] == _GIF_TRAILER:
            return Animation.STILL
        if block[0] == _GIF_EXTENSION:
            f.seek(1, os.SEEK_CUR)              # its label
        elif block[0] == _GIF_IMAGE:
            images += 1
            if images == 2:
                return Animation.ANIMATED
            descriptor = f.read(9)              # position, size, then flags
            if len(descriptor) < 9:
                return Animation.STILL
            _skip_colour_table(f, descriptor[8])
            f.seek(1, os.SEEK_CUR)              # the LZW code size
        else:
            return Animation.STILL              # not a GIF block: damaged
        if not _skip_sub_blocks(f):
            return Animation.STILL


def _skip_colour_table(f, flags):
    if flags & _GIF_COLOUR_TABLE_FLAG:
        colours = 2 << (flags & _GIF_COLOUR_TABLE_SIZE_BITS)
        f.seek(_GIF_BYTES_PER_COLOUR * colours, os.SEEK_CUR)


def _skip_sub_blocks(f):
    """Skip a run of data sub-blocks; False if the file ends inside it."""
    while True:
        size = f.read(1)
        if not size:
            return False
        if size[0] == 0:
            return True
        f.seek(size[0], os.SEEK_CUR)


def default_save_format(source_path, choices):
    """The source's own format when it is one of `choices`, else the first."""
    source = format_of(source_path or "")
    return source if source in choices else choices[0]


class SuffixChange(Enum):
    """What save_target did to the name typed in the save dialog."""

    KEPT = "kept"            # its suffix names one of the choices
    ADDED = "added"          # no image suffix: the default's was appended
    REPLACED = "replaced"    # an image format this result can't be saved as


@dataclass(frozen=True)
class SaveTarget:
    path: str
    format: ImageFormat
    change: SuffixChange
    typed: Optional[ImageFormat]     # the format the typed suffix named


def save_target(path, choices, default):
    """Where and how to save, from the name typed in the save dialog.

    A suffix that names one of `choices` picks that format. A suffix naming
    another format is replaced by the default's, so `cutout.jpg` for a
    transparent result becomes `cutout.png`, not a JPEG without the
    transparency. Any other name gets the default's suffix appended.
    """
    typed = format_of(path)
    if typed in choices:
        return SaveTarget(path, typed, SuffixChange.KEPT, typed)
    if typed is not None:
        stem = os.path.splitext(path)[0]
        return SaveTarget(stem + default.suffix, default, SuffixChange.REPLACED, typed)
    return SaveTarget(path + default.suffix, default, SuffixChange.ADDED, None)


def overwrites_unasked(target):
    """Whether saving would replace a file nobody agreed to replace.

    The dialog asks before overwriting the name that was typed. When
    save_target changed that name, the file it now names wasn't asked about.
    """
    return target.change is not SuffixChange.KEPT and os.path.exists(target.path)
