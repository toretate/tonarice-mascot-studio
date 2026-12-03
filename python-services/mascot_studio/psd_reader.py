"""外部依存なしで ComfyUI SeeThrough_SavePSD 等の複数レイヤー PSD / PSB を読み込むモジュール。"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import BinaryIO

import numpy as np

from .errors import InvalidInputError


@dataclass(frozen=True)
class PsdLayer:
    """PSD 内の 1 レイヤー情報（レイヤーローカル領域の BGRA 画像を含む）。"""

    name: str
    left: int
    top: int
    right: int
    bottom: int
    opacity: int
    visible: bool
    bgra: np.ndarray

    def to_canvas_bgra(self, canvas_w: int, canvas_h: int) -> np.ndarray:
        """PSD キャンバス座標系 (canvas_w x canvas_h) へレイヤーを配置した BGRA 画像を返す。"""
        canvas = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)
        if not self.visible or self.opacity <= 0 or self.bgra.size == 0:
            return canvas

        lh, lw = self.bgra.shape[:2]
        src_x1 = max(0, -self.left)
        src_y1 = max(0, -self.top)
        dst_x1 = max(0, self.left)
        dst_y1 = max(0, self.top)
        dst_x2 = min(canvas_w, self.left + lw)
        dst_y2 = min(canvas_h, self.top + lh)

        copy_w = dst_x2 - dst_x1
        copy_h = dst_y2 - dst_y1
        if copy_w <= 0 or copy_h <= 0:
            return canvas

        patch = self.bgra[src_y1 : src_y1 + copy_h, src_x1 : src_x1 + copy_w].copy()
        if self.opacity < 255:
            scale = float(self.opacity) / 255.0
            patch[:, :, 3] = np.clip(patch[:, :, 3].astype(np.float32) * scale, 0, 255).astype(np.uint8)
        canvas[dst_y1:dst_y2, dst_x1:dst_x2] = patch
        return canvas


def _read_exact(fp: BinaryIO, size: int, label: str) -> bytes:
    """指定バイト数を読み取り、不足時は InvalidInputError を送出する。"""
    data = fp.read(size)
    if len(data) != size:
        raise InvalidInputError(f"PSD データが途中で途切れています ({label}): expected={size}, actual={len(data)}")
    return data


def _read_u8(fp: BinaryIO) -> int:
    return struct.unpack(">B", _read_exact(fp, 1, "u8"))[0]


def _read_u16(fp: BinaryIO) -> int:
    return struct.unpack(">H", _read_exact(fp, 2, "u16"))[0]


def _read_u32(fp: BinaryIO) -> int:
    return struct.unpack(">I", _read_exact(fp, 4, "u32"))[0]


def _read_i16(fp: BinaryIO) -> int:
    return struct.unpack(">h", _read_exact(fp, 2, "i16"))[0]


def _read_i32(fp: BinaryIO) -> int:
    return struct.unpack(">i", _read_exact(fp, 4, "i32"))[0]


def _read_u64(fp: BinaryIO) -> int:
    return struct.unpack(">Q", _read_exact(fp, 8, "u64"))[0]


def _decode_packbits(data: bytes, expected_len: int) -> bytes:
    """Macintosh PackBits (RLE) 圧縮列を展開する。"""
    out = bytearray()
    idx = 0
    total = len(data)
    while idx < total and len(out) < expected_len:
        n = struct.unpack("b", data[idx : idx + 1])[0]
        idx += 1
        if 0 <= n <= 127:
            count = n + 1
            out.extend(data[idx : idx + count])
            idx += count
        elif -127 <= n <= -1:
            if idx >= total:
                break
            count = 1 - n
            out.extend(data[idx : idx + 1] * count)
            idx += 1
    if len(out) < expected_len:
        out.extend(b"\x00" * (expected_len - len(out)))
    return bytes(out[:expected_len])


def _decode_channel_bytes(raw_chunk: bytes, width: int, height: int, is_psb: bool) -> np.ndarray:
    """PSD チャネルデータ（compression 0=Raw, 1=RLE, 2=ZIP raw, 3=ZIP prediction）を (height, width) uint8 へ復元する。"""
    if width <= 0 or height <= 0:
        return np.zeros((max(0, height), max(0, width)), dtype=np.uint8)
    if len(raw_chunk) < 2:
        return np.zeros((height, width), dtype=np.uint8)

    compression = struct.unpack(">H", raw_chunk[:2])[0]
    payload = raw_chunk[2:]

    if compression == 0:
        expected = width * height
        buf = payload[:expected]
        if len(buf) < expected:
            buf = buf + b"\x00" * (expected - len(buf))
        return np.frombuffer(buf, dtype=np.uint8).reshape((height, width))

    if compression == 1:
        count_fmt = ">I" if is_psb else ">H"
        count_size = 4 if is_psb else 2
        table_bytes = height * count_size
        if len(payload) < table_bytes:
            raise InvalidInputError("PSD RLE 行サイズテーブルが破損しています。")
        row_counts = [
            struct.unpack(count_fmt, payload[i * count_size : (i + 1) * count_size])[0]
            for i in range(height)
        ]
        pos = table_bytes
        plane = np.zeros((height, width), dtype=np.uint8)
        for row_idx, rlen in enumerate(row_counts):
            row_comp = payload[pos : pos + rlen]
            pos += rlen
            row_dec = _decode_packbits(row_comp, width)
            plane[row_idx, :] = np.frombuffer(row_dec, dtype=np.uint8)
        return plane

    if compression in (2, 3):
        decompressed = zlib.decompress(payload)
        expected = width * height
        if len(decompressed) < expected:
            decompressed = decompressed + b"\x00" * (expected - len(decompressed))
        plane = np.frombuffer(decompressed[:expected], dtype=np.uint8).reshape((height, width)).copy()
        if compression == 3:
            # 水平差分予測の復元（8-bit 累積和）
            plane = np.cumsum(plane, axis=1, dtype=np.uint16).astype(np.uint8)
        return plane

    raise InvalidInputError(f"未対応の PSD チャネル圧縮形式です: compression={compression}")


def _parse_additional_layer_info_name(extra_bytes: bytes, is_psb: bool) -> str | None:
    """Additional Layer Information から Unicode レイヤー名 ('luni') を抽出する。"""
    fp = BytesIO(extra_bytes)
    total = len(extra_bytes)
    long_keys = {"LMsk", "Lr16", "Lr32", "Layr", "Mt16", "Mt32", "Mtrn", "Alph", "FMsk", "lnk2", "FEid", "FXid", "PxSD"}
    while fp.tell() + 12 <= total:
        sig = fp.read(4)
        if sig not in (b"8BIM", b"8B64"):
            break
        key_bytes = fp.read(4)
        if len(key_bytes) < 4:
            break
        key = key_bytes.decode("latin-1", errors="replace")
        if is_psb and key in long_keys:
            if fp.tell() + 8 > total:
                break
            data_len = _read_u64(fp)
        else:
            if fp.tell() + 4 > total:
                break
            data_len = _read_u32(fp)
        padded_len = (data_len + 3) & ~3
        block_data = fp.read(data_len)
        if padded_len > data_len:
            fp.read(padded_len - data_len)

        if key == "luni" and len(block_data) >= 4:
            char_count = struct.unpack(">I", block_data[:4])[0]
            raw_utf16 = block_data[4 : 4 + char_count * 2]
            return raw_utf16.decode("utf-16-be", errors="replace").rstrip("\x00")
    return None


def read_psd_layers(psd_bytes: bytes) -> tuple[int, int, list[PsdLayer]]:
    """PSD / PSB バイナリを解析し、(canvas_w, canvas_h, layers) を返す。"""
    fp = BytesIO(psd_bytes)
    sig = _read_exact(fp, 4, "signature")
    if sig != b"8BPS":
        raise InvalidInputError("有効な PSD ファイルではありません（8BPS シグネチャ不一致）。")

    version = _read_u16(fp)
    if version not in (1, 2):
        raise InvalidInputError(f"未対応の PSD バージョンです: {version}")
    is_psb = version == 2

    _read_exact(fp, 6, "reserved")
    _channels = _read_u16(fp)
    canvas_h = _read_u32(fp)
    canvas_w = _read_u32(fp)
    depth = _read_u16(fp)
    color_mode = _read_u16(fp)

    if depth != 8:
        raise InvalidInputError(f"8bit/ch 以外の PSD は未対応です: depth={depth}")
    if color_mode != 3:
        raise InvalidInputError(f"RGB カラー以外の PSD は未対応です: color_mode={color_mode}")

    # Color Mode Data / Image Resources セクションを読み飛ばす
    color_data_len = _read_u32(fp)
    fp.seek(color_data_len, 1)
    resources_len = _read_u32(fp)
    fp.seek(resources_len, 1)

    # Layer and Mask Information Section
    layer_mask_len = _read_u64(fp) if is_psb else _read_u32(fp)
    if layer_mask_len == 0:
        return canvas_w, canvas_h, []

    layer_info_len = _read_u64(fp) if is_psb else _read_u32(fp)
    if layer_info_len == 0:
        return canvas_w, canvas_h, []

    raw_layer_count = _read_i16(fp)
    layer_count = abs(raw_layer_count)

    records: list[dict[str, object]] = []
    for idx in range(layer_count):
        top = _read_i32(fp)
        left = _read_i32(fp)
        bottom = _read_i32(fp)
        right = _read_i32(fp)
        num_channels = _read_u16(fp)

        channel_metas: list[tuple[int, int]] = []
        for _ in range(num_channels):
            ch_id = _read_i16(fp)
            ch_len = _read_u64(fp) if is_psb else _read_u32(fp)
            channel_metas.append((ch_id, ch_len))

        blend_sig = _read_exact(fp, 4, "blend_sig")
        if blend_sig != b"8BIM":
            raise InvalidInputError(f"レイヤーレコード {idx} の blend シグネチャが不正です。")
        _blend_key = _read_exact(fp, 4, "blend_key")
        opacity = _read_u8(fp)
        _clipping = _read_u8(fp)
        flags = _read_u8(fp)
        _filler = _read_u8(fp)

        extra_len = _read_u32(fp)
        extra_start = fp.tell()

        # Layer mask / adjustment layer data
        mask_data_len = _read_u32(fp)
        fp.seek(mask_data_len, 1)
        # Blending ranges data
        blend_ranges_len = _read_u32(fp)
        fp.seek(blend_ranges_len, 1)

        # Layer name (Pascal string, padded to multiple of 4 bytes)
        name_len = _read_u8(fp)
        name_bytes = _read_exact(fp, name_len, "layer_name")
        pascal_total = 1 + name_len
        pad = (4 - (pascal_total % 4)) % 4
        if pad:
            fp.seek(pad, 1)

        consumed = fp.tell() - extra_start
        remaining_extra = max(0, extra_len - consumed)
        extra_tail = fp.read(remaining_extra) if remaining_extra > 0 else b""

        unicode_name = _parse_additional_layer_info_name(extra_tail, is_psb)
        layer_name = unicode_name or name_bytes.decode("utf-8", errors="replace") or f"layer_{idx}"

        visible = (flags & 0x02) == 0
        records.append(
            {
                "name": layer_name,
                "left": left,
                "top": top,
                "right": right,
                "bottom": bottom,
                "opacity": opacity,
                "visible": visible,
                "channels": channel_metas,
            }
        )

    # Channel image data（records と同順で各チャネル分のチャンクが並んでいる）
    layers: list[PsdLayer] = []
    for rec in records:
        left = int(rec["left"])
        top = int(rec["top"])
        right = int(rec["right"])
        bottom = int(rec["bottom"])
        w = max(0, right - left)
        h = max(0, bottom - top)

        decoded_planes: dict[int, np.ndarray] = {}
        for ch_id, ch_len in rec["channels"]:  # type: ignore[attr-defined]
            chunk = _read_exact(fp, ch_len, f"channel_{ch_id}")
            if ch_id in (-1, 0, 1, 2):
                decoded_planes[ch_id] = _decode_channel_bytes(chunk, w, h, is_psb)

        if w > 0 and h > 0:
            r_ch = decoded_planes.get(0, np.zeros((h, w), dtype=np.uint8))
            g_ch = decoded_planes.get(1, np.zeros((h, w), dtype=np.uint8))
            b_ch = decoded_planes.get(2, np.zeros((h, w), dtype=np.uint8))
            a_ch = decoded_planes.get(-1, np.full((h, w), 255, dtype=np.uint8))
            bgra = np.stack([b_ch, g_ch, r_ch, a_ch], axis=-1).astype(np.uint8)
        else:
            bgra = np.zeros((0, 0, 4), dtype=np.uint8)

        layers.append(
            PsdLayer(
                name=str(rec["name"]),
                left=left,
                top=top,
                right=right,
                bottom=bottom,
                opacity=int(rec["opacity"]),
                visible=bool(rec["visible"]),
                bgra=bgra,
            )
        )

    return canvas_w, canvas_h, layers


def load_psd_layers(psd_path: str | Path) -> tuple[int, int, list[PsdLayer]]:
    """ファイルパスから PSD を読み込み (canvas_w, canvas_h, layers) を返す。"""
    path = Path(psd_path)
    if not path.is_file():
        raise InvalidInputError(f"PSD ファイルが見つかりません: {path}")
    return read_psd_layers(path.read_bytes())
