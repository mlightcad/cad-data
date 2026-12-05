#!/usr/bin/env python3
"""Split large TrueType faces into a metrics manifest plus Unicode slices.

Large CJK faces (simsun, msyh, msgothic, ...) are 4-10 MB, yet a drawing
typically uses a few thousand characters. Viewers that understand the sliced
layout download a small manifest first (advance width and bounds for every
code point, plus which slice holds each glyph), lay text out from it right
away, and fetch only the slices that hold glyphs they actually draw.

For every mesh face in ``fonts/fonts.json`` larger than ``--min-size`` the
script writes::

    fonts/<face>/manifest.bin.gz   gzip of the binary manifest (see below)
    fonts/<face>/s00.ttf.gz ...    gzip of TrueType subsets, most common first

and adds a ``sliced`` block to the face's ``fonts.json`` entry. ``file`` is
left untouched, so clients that do not know the layout keep loading it.

Slice order: tier 0 is Latin, Greek, punctuation, CAD symbols and fullwidth
forms; tier 1 the common set of the face's language (GB2312 level 1, JIS X
0208 level 1 + kana, KS X 1001 Hangul); tier 2 the rest of that standard;
tier 3 every remaining code point (rare ideographs last). Within a tier the
order follows ``--frequency`` (a UTF-8 text file listing characters, most
frequent first) when given, else the code order of the source standard.

Manifest v1 (little-endian, after gunzip)::

    char[4]  magic 'MLFM'
    u16      version (1)
    u16      unitsPerEm
    i16      ascender, descender           (hhea)
    i16      underlinePosition, underlineThickness   (post)
    i16      xMin, yMin, xMax, yMax        (head)
    i16      yMax of the glyph mapped to 'A' (0 when absent)
    u16      slice count
    u32      code point count N
    u32      range count R
    u16      byte length L of the UTF-8 full name, then L bytes
    R x (u32 first code point, u32 count)  consecutive code point runs
    u8[N]    slice index of each code point (run order)
    u16[N]   advance width
    i16[N]   glyph xMin
    i16[N]   glyph xMax

Glyph outlines inside slices are the source outlines unchanged (hinting and
OpenType layout tables are dropped; the renderers do not use them).

Requires fontTools (``pip install fonttools``).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import struct
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from fontTools import subset
from fontTools.ttLib import TTFont

MANIFEST_MAGIC = b'MLFM'
MANIFEST_VERSION = 1
LAYOUT_VERSION = 1

# Faces whose language is not obvious from the common set they cover.
FACE_LANGUAGE = {
    'msgothic': 'ja',
    'msmincho': 'ja',
    'malgun': 'ko',
    'gulim': 'ko',
    'batang': 'ko',
}

# Code point blocks that CAD text uses constantly regardless of language:
# Latin, Greek (diameter / angle symbols), punctuation, letterlike and number
# forms, arrows, math operators, enclosed alphanumerics, geometric shapes,
# CJK punctuation and fullwidth forms.
TIER0_BLOCKS: Sequence[Tuple[int, int]] = (
    (0x0000, 0x024F),
    (0x02B0, 0x02FF),
    (0x0370, 0x03FF),
    (0x2000, 0x206F),
    (0x2070, 0x209F),
    (0x20A0, 0x20CF),
    (0x2100, 0x218F),
    (0x2190, 0x21FF),
    (0x2200, 0x22FF),
    (0x2300, 0x23FF),
    (0x2460, 0x24FF),
    (0x2500, 0x257F),
    (0x25A0, 0x25FF),
    (0x2600, 0x26FF),
    (0x3000, 0x303F),
    (0xFF00, 0xFFEF),
)

# Glyph counts per slice by tier. Common tiers use small slices so a drawing
# fetches only what it touches; rare tiers use big ones to bound the count.
SLICE_GLYPHS = {0: 600, 1: 192, 2: 320, 3: 600}


def double_byte_chars(codec: str, rows: Iterable[int]) -> List[str]:
    """Decodes every cell of the given 94x94 rows of an EUC code."""
    chars: List[str] = []
    for row in rows:
        for cell in range(1, 95):
            raw = bytes((0xA0 + row, 0xA0 + cell))
            try:
                ch = raw.decode(codec)
            except UnicodeDecodeError:
                continue
            if len(ch) == 1:
                chars.append(ch)
    return chars


def language_tiers(language: str) -> Tuple[List[str], List[str]]:
    """Returns (tier 1, tier 2) characters for a face language."""
    if language == 'ja':
        kana = double_byte_chars('euc_jp', (4, 5))
        return (
            kana + double_byte_chars('euc_jp', range(16, 48)),
            double_byte_chars('euc_jp', range(48, 85)),
        )
    if language == 'ko':
        return (
            double_byte_chars('euc_kr', range(16, 41)),
            double_byte_chars('euc_kr', range(42, 94)),
        )
    return (
        double_byte_chars('gb2312', range(16, 56)),
        double_byte_chars('gb2312', range(56, 88)),
    )


def detect_language(face: str, cmap: Dict[int, str]) -> str:
    if face in FACE_LANGUAGE:
        return FACE_LANGUAGE[face]
    scores = {}
    for language in ('zh', 'ja', 'ko'):
        tier1, _ = language_tiers(language)
        scores[language] = sum(1 for ch in tier1 if ord(ch) in cmap) / len(tier1)
    # Chinese faces also cover most JIS level-1 kanji; prefer zh unless the
    # face clearly targets another language (kana / Hangul coverage).
    if scores['ko'] > 0.9 and scores['zh'] < 0.5:
        return 'ko'
    if scores['ja'] > 0.95 and scores['zh'] < 0.9:
        return 'ja'
    return 'zh'


def read_frequency(path: Optional[str]) -> Dict[int, int]:
    if not path:
        return {}
    rank: Dict[int, int] = {}
    with open(path, encoding='utf-8') as f:
        for ch in f.read():
            cp = ord(ch)
            if cp > 0x20 and cp not in rank:
                rank[cp] = len(rank)
    return rank


def order_code_points(
    cmap: Dict[int, str], language: str, frequency: Dict[int, int]
) -> List[Tuple[int, int]]:
    """Returns (code point, tier) for every mapped code point, in slice order."""
    tier1, tier2 = language_tiers(language)
    order: Dict[int, Tuple[int, int]] = {}

    def add(cps: Iterable[int], tier: int) -> None:
        for position, cp in enumerate(cps):
            if cp in cmap and cp not in order:
                order[cp] = (tier, position)

    add(
        (cp for lo, hi in TIER0_BLOCKS for cp in range(lo, hi + 1)),
        0,
    )
    add((ord(ch) for ch in tier1), 1)
    add((ord(ch) for ch in tier2), 2)
    # Remaining BMP before supplementary planes; rare CJK extension B+ last.
    add(sorted(cmap), 3)

    def key(cp: int) -> Tuple[int, int, int]:
        tier, position = order[cp]
        if tier == 0:
            return (tier, 0, position)
        return (tier, frequency.get(cp, len(frequency)), position)

    return [(cp, order[cp][0]) for cp in sorted(order, key=key)]


def assign_slices(ordered: List[Tuple[int, int]]) -> Dict[int, int]:
    """Chunks code points in slice order; a slice never spans two tiers."""
    slice_of: Dict[int, int] = {}
    current = -1
    filled = 0
    last_tier = -1
    for cp, tier in ordered:
        if tier != last_tier or filled >= SLICE_GLYPHS[tier]:
            current += 1
            filled = 0
            last_tier = tier
        slice_of[cp] = current
        filled += 1
    if current >= 255:
        raise SystemExit('more than 255 slices; raise SLICE_GLYPHS')
    return slice_of


def glyph_bounds(glyf, name: str) -> Tuple[int, int, int]:
    glyph = glyf[name]
    # Empty glyphs (space) carry no bounds; opentype.js reports 0 for them.
    return (
        getattr(glyph, 'xMin', 0),
        getattr(glyph, 'xMax', 0),
        getattr(glyph, 'yMax', 0),
    )


def english_full_name(font: TTFont) -> str:
    name = font['name']
    for record in name.names:
        if record.nameID == 4 and record.platformID == 3 and record.langID == 0x409:
            return record.toUnicode()
    record = name.getName(4, 1, 0, 0) or name.getName(4, 3, 1)
    return record.toUnicode() if record else ''


def build_manifest(font: TTFont, cmap: Dict[int, str], slice_of: Dict[int, int]) -> bytes:
    head = font['head']
    hhea = font['hhea']
    post = font['post']
    hmtx = font['hmtx']
    glyf = font['glyf']

    cap_y_max = glyph_bounds(glyf, cmap[0x41])[2] if 0x41 in cmap else 0
    code_points = sorted(slice_of)

    ranges: List[Tuple[int, int]] = []
    for cp in code_points:
        if ranges and ranges[-1][0] + ranges[-1][1] == cp:
            ranges[-1] = (ranges[-1][0], ranges[-1][1] + 1)
        else:
            ranges.append((cp, 1))

    family = english_full_name(font).encode('utf-8')
    out = io.BytesIO()
    out.write(MANIFEST_MAGIC)
    out.write(
        struct.pack(
            '<HHhhhhhhhhhHIIH',
            MANIFEST_VERSION,
            head.unitsPerEm,
            hhea.ascent,
            hhea.descent,
            post.underlinePosition,
            post.underlineThickness,
            head.xMin,
            head.yMin,
            head.xMax,
            head.yMax,
            cap_y_max,
            max(slice_of.values()) + 1,
            len(code_points),
            len(ranges),
            len(family),
        )
    )
    out.write(family)
    for first, count in ranges:
        out.write(struct.pack('<II', first, count))
    out.write(bytes(slice_of[cp] for cp in code_points))
    advances = []
    x_mins = []
    x_maxs = []
    for cp in code_points:
        name = cmap[cp]
        advances.append(hmtx[name][0])
        x_min, x_max, _ = glyph_bounds(glyf, name)
        x_mins.append(x_min)
        x_maxs.append(x_max)
    out.write(struct.pack('<%dH' % len(advances), *advances))
    out.write(struct.pack('<%dh' % len(x_mins), *x_mins))
    out.write(struct.pack('<%dh' % len(x_maxs), *x_maxs))
    return out.getvalue()


def subset_options() -> subset.Options:
    options = subset.Options()
    options.layout_features = []
    options.hinting = False
    options.notdef_outline = True
    options.name_IDs = [1, 2, 4]
    options.name_languages = [0x409]
    options.glyph_names = False
    options.legacy_kern = False
    options.drop_tables += [
        'EBDT', 'EBLC', 'EBSC', 'vhea', 'vmtx', 'VORG', 'BASE', 'meta',
        'FFTM', 'gasp', 'GDEF', 'GPOS', 'GSUB', 'JSTF', 'DSIG', 'kern',
    ]
    return options


def gzip_bytes(data: bytes) -> bytes:
    # mtime=0 keeps rebuilds byte-identical, so unchanged slices do not churn.
    return gzip.compress(data, compresslevel=9, mtime=0)


def build_slice(args: Tuple[str, List[int]]) -> bytes:
    path, code_points = args
    font = TTFont(path)
    subsetter = subset.Subsetter(subset_options())
    subsetter.populate(unicodes=code_points)
    subsetter.subset(font)
    out = io.BytesIO()
    font.flavor = None
    font.save(out)
    return gzip_bytes(out.getvalue())


def build_face(
    fonts_dir: str,
    entry: dict,
    frequency: Dict[int, int],
    pool: ProcessPoolExecutor,
) -> dict:
    path = os.path.join(fonts_dir, entry['file'])
    face = os.path.splitext(entry['file'])[0].lower()
    with open(path, 'rb') as f:
        source = f.read()

    font = TTFont(io.BytesIO(source))
    if 'glyf' not in font:
        raise SystemExit(f'{entry["file"]}: only TrueType outlines are supported')
    cmap = font.getBestCmap()
    language = detect_language(face, cmap)
    ordered = order_code_points(cmap, language, frequency)
    slice_of = assign_slices(ordered)
    manifest = build_manifest(font, cmap, slice_of)

    slice_count = max(slice_of.values()) + 1
    members: List[List[int]] = [[] for _ in range(slice_count)]
    for cp, index in slice_of.items():
        members[index].append(cp)

    out_dir = os.path.join(fonts_dir, face)
    os.makedirs(out_dir, exist_ok=True)
    for name in os.listdir(out_dir):
        if name.startswith('s') and name.endswith('.ttf.gz'):
            os.remove(os.path.join(out_dir, name))

    slice_bytes = list(
        pool.map(build_slice, [(path, cps) for cps in members])
    )
    total = 0
    for index, data in enumerate(slice_bytes):
        with open(os.path.join(out_dir, f's{index:02d}.ttf.gz'), 'wb') as f:
            f.write(data)
        total += len(data)
    manifest_gz = gzip_bytes(manifest)
    with open(os.path.join(out_dir, 'manifest.bin.gz'), 'wb') as f:
        f.write(manifest_gz)

    # Ties cached manifests and slices to this exact build, so clients drop
    # stale IndexedDB entries whenever the source face or the layout changes.
    digest = hashlib.sha1()
    digest.update(source)
    digest.update(manifest)
    for data in slice_bytes:
        digest.update(data)

    tier_slices = {}
    for cp, tier in ordered:
        tier_slices.setdefault(tier, set()).add(slice_of[cp])
    print(
        f'{entry["file"]}: {len(source)} B -> manifest {len(manifest_gz)} B '
        f'({len(manifest)} raw), {slice_count} slices {total} B, lang {language}, '
        'slices per tier '
        + ', '.join(f't{t}={len(s)}' for t, s in sorted(tier_slices.items())),
        flush=True,
    )
    return {
        'version': LAYOUT_VERSION,
        'id': digest.hexdigest()[:12],
        'manifest': f'{face}/manifest.bin.gz',
        'slices': f'{face}/s{{nn}}.ttf.gz',
        'count': slice_count,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--fonts-dir', default=os.path.join(root, 'fonts'))
    parser.add_argument(
        '--min-size',
        type=int,
        default=1024 * 1024,
        help='only slice faces larger than this many bytes (default 1 MiB)',
    )
    parser.add_argument('--frequency', help='UTF-8 text file, characters by frequency')
    parser.add_argument(
        'faces', nargs='*', help='face file names to build (default: all large faces)'
    )
    args = parser.parse_args(argv)

    catalog_path = os.path.join(args.fonts_dir, 'fonts.json')
    with open(catalog_path, encoding='utf-8') as f:
        catalog = json.load(f)
    frequency = read_frequency(args.frequency)

    wanted = {name.lower() for name in args.faces}
    with ProcessPoolExecutor() as pool:
        for entry in catalog:
            file_name = entry['file']
            lower = file_name.lower()
            if entry.get('type') != 'mesh' or not lower.endswith(('.ttf', '.woff', '.otf')):
                continue
            if wanted and lower not in wanted:
                continue
            size = os.path.getsize(os.path.join(args.fonts_dir, file_name))
            if not wanted and size <= args.min_size:
                continue
            entry['sliced'] = build_face(args.fonts_dir, entry, frequency, pool)

    with open(catalog_path, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(catalog, f, ensure_ascii=False, indent=2)
        f.write('\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
