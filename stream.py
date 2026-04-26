#!/usr/bin/env python3
"""
mda_vga mini-OS — navigable launcher for Clock, Text Editor, and Video Player.

Usage:
    python stream.py <port>

    port    serial port, e.g. /dev/ttyACM0 or COM3

Controls:
    Arrow keys   Navigate menu tiles
    Enter        Select / launch
    Ctrl+Tab     Go back to previous menu (Tab also works)

Dependencies:
    pip install pyserial pillow numpy
    pip install opencv-python   # only for webcam mode
"""

import sys, os, time, math, tty, termios, select, signal, subprocess, shutil, datetime, struct

try:
    import serial
except ImportError:
    sys.exit("Missing: pip install pyserial")

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    sys.exit("Missing: pip install pillow")

import numpy as np

# ── Display constants ─────────────────────────────────────────────────────────
SCREEN_W      = 320
SCREEN_H      = 175
BYTES_PER_ROW = SCREEN_W // 8
FRAME_BYTES   = BYTES_PER_ROW * SCREEN_H   # 7000
SYNC          = bytes([0xAB, 0xCD, 0xEF, 0x01])
BAUD          = 921600

# ── Microcontroller command protocol ─────────────────────────────────────────
# PC→MCU packet:  [0xAB 0xCD 0xEF 0x02] + cmd(1) + arg_len(2 BE) + arg_bytes
# MCU→PC packet:  [0xAB 0xCD 0xEF 0x03] + status(1) + data_len(2 BE) + data
MC_SYNC_CMD  = bytes([0xAB, 0xCD, 0xEF, 0x02])
MC_SYNC_RSP  = bytes([0xAB, 0xCD, 0xEF, 0x03])
MC_CMD_LIST  = 0x01   # arg=path → entries
MC_CMD_READ  = 0x02   # arg=path → file bytes
MC_CMD_WRITE = 0x03   # arg=path_len(2)+path+data → status only
MC_CMD_DEL   = 0x04   # arg=path → status only

# ── Bayer 8×8 ordered dither ──────────────────────────────────────────────────
_BAYER = np.array([
    [ 0, 32,  8, 40,  2, 34, 10, 42],
    [48, 16, 56, 24, 50, 18, 58, 26],
    [12, 44,  4, 36, 14, 46,  6, 38],
    [60, 28, 52, 20, 62, 30, 54, 22],
    [ 3, 35, 11, 43,  1, 33,  9, 41],
    [51, 19, 59, 27, 49, 17, 57, 25],
    [15, 47,  7, 39, 13, 45,  5, 37],
    [63, 31, 55, 23, 61, 29, 53, 21],
], dtype=np.float32) / 64.0
_BAYER_TILED = np.tile(_BAYER, (SCREEN_H // 8 + 1, SCREEN_W // 8 + 1))[:SCREEN_H, :SCREEN_W]


def dither_gray(gray_np: np.ndarray) -> bytes:
    binary = ((gray_np / 255.0) > _BAYER_TILED).astype(np.uint8) * 255
    img = Image.fromarray(binary).convert("1", dither=Image.Dither.NONE)
    data = img.tobytes()
    assert len(data) == FRAME_BYTES
    return data


def send_frame(ser, img: Image.Image):
    gray = np.array(img.convert('L'), dtype=np.uint8)
    ser.write(SYNC + dither_gray(gray))
    ser.flush()


def send_frame_1bit(ser, img: Image.Image):
    """Send a pure 1-bit image with no dithering — crisp text, no dot noise."""
    if img.mode != '1':
        img = img.convert('1')
    data = img.tobytes()
    assert len(data) == FRAME_BYTES
    ser.write(SYNC + data)
    ser.flush()


def threshold_gray(gray_np: np.ndarray) -> bytes:
    """Hard threshold grayscale → 1-bit with no dithering (128 cutoff)."""
    binary = (gray_np >= 128).astype(np.uint8) * 255
    img = Image.fromarray(binary).convert('1', dither=Image.Dither.NONE)
    data = img.tobytes()
    assert len(data) == FRAME_BYTES
    return data


# ── MC protocol helpers ───────────────────────────────────────────────────────

def _mc_send(ser, cmd: int, arg: bytes):
    ser.flush()                  # ensure any preceding frame is fully queued
    ser.reset_input_buffer()     # discard stale/partial responses
    hdr = MC_SYNC_CMD + bytes([cmd]) + struct.pack('>H', len(arg))
    ser.write(hdr + arg)
    ser.flush()


def _mc_recv(ser, timeout: float = 5.0) -> tuple:
    """Wait for MC response. Returns (status, data) or (None, b'') on timeout."""
    deadline = time.monotonic() + timeout
    buf = bytearray()
    while time.monotonic() < deadline:
        chunk = ser.read(max(1, ser.in_waiting))
        if chunk:
            buf.extend(chunk)
        idx = buf.find(MC_SYNC_RSP)
        if idx < 0:
            # Keep the last 3 bytes in case the sync straddles two reads
            if len(buf) > 3:
                buf = buf[-3:]
            continue
        # Found sync — read header: status(1) + data_len(2)
        hdr = bytearray(buf[idx + 4:])
        while len(hdr) < 3 and time.monotonic() < deadline:
            b = ser.read(3 - len(hdr))
            if b:
                hdr.extend(b)
        if len(hdr) < 3:
            return None, b''
        status   = hdr[0]
        data_len = struct.unpack('>H', hdr[1:3])[0]
        # Read payload
        data = bytearray(hdr[3:])
        while len(data) < data_len and time.monotonic() < deadline:
            b = ser.read(data_len - len(data))
            if b:
                data.extend(b)
        return status, bytes(data[:data_len])
    return None, b''


def _mc_list_dir(ser, path: str = '/'):
    """List ESP32 FS. Returns list of (name, 'file'|'dir', size) or None on timeout."""
    _mc_send(ser, MC_CMD_LIST, path.encode())
    status, data = _mc_recv(ser, timeout=4.0)
    if status is None:
        return None
    if status != 0:
        return []
    entries = []
    i = 0
    while i < len(data):
        if i + 2 > len(data):
            break
        kind = data[i];  i += 1
        nlen = data[i];  i += 1
        if i + nlen + 4 > len(data):
            break
        name = data[i:i + nlen].decode('utf-8', errors='replace')
        i   += nlen
        size = struct.unpack('>I', data[i:i + 4])[0]
        i   += 4
        entries.append((name, 'dir' if kind == 1 else 'file', size))
    return entries


def _mc_read_file(ser, path: str):
    """Read file from ESP32. Returns bytes or None on error."""
    _mc_send(ser, MC_CMD_READ, path.encode())
    status, data = _mc_recv(ser, timeout=5.0)
    return data if (status == 0) else None


def _mc_write_file(ser, path: str, data: bytes) -> bool:
    path_b = path.encode()
    arg    = struct.pack('>H', len(path_b)) + path_b + data
    _mc_send(ser, MC_CMD_WRITE, arg)
    status, _ = _mc_recv(ser, timeout=5.0)
    return status == 0


def _mc_delete(ser, path: str) -> bool:
    _mc_send(ser, MC_CMD_DEL, path.encode())
    status, _ = _mc_recv(ser, timeout=3.0)
    return status == 0


def _vga_toast(ser, lines: list, title: str = ''):
    """Show a centered message on VGA (no key wait)."""
    img  = Image.new('1', (SCREEN_W, SCREEN_H), 0)
    draw = ImageDraw.Draw(img)
    if title:
        draw.rectangle([0, 0, SCREEN_W - 1, 13], fill=1)
        draw.text((4, 1), title, fill=0, font=_font(11))
    total_h = len(lines) * 18
    y = (SCREEN_H - total_h) // 2
    for line in lines:
        font = _font(13)
        try:
            bb = draw.textbbox((0, 0), line, font=font)
            x  = (SCREEN_W - (bb[2] - bb[0])) // 2
        except AttributeError:
            x = 4
        draw.text((x, y), line, fill=1, font=font)
        y += 18
    send_frame_1bit(ser, img)


# ── Font cache ────────────────────────────────────────────────────────────────
_FONT_CACHE: dict = {}

def _font(size: int):
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    candidates = [
        "/usr/share/fonts/TTF/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/noto/NotoSansMono-Bold.ttf",
        "/usr/share/fonts/liberation/LiberationMono-Bold.ttf",
        "/usr/share/fonts/Adwaita/AdwaitaMono-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
        "/usr/share/fonts/liberation/LiberationMono-Regular.ttf",
    ]
    for p in candidates:
        try:
            f = ImageFont.truetype(p, size)
            _FONT_CACHE[size] = f
            return f
        except (IOError, OSError):
            pass
    try:
        f = ImageFont.load_default(size=size)
    except TypeError:
        f = ImageFont.load_default()
    _FONT_CACHE[size] = f
    return f


# ── Navigation signal ─────────────────────────────────────────────────────────
class BackSignal(Exception):
    """Raised when the user presses Ctrl+Tab / Tab to go back."""
    pass


# ── Raw terminal input helpers ────────────────────────────────────────────────
def _rd(fd):
    return os.read(fd, 1).decode('latin-1')


def _peek(fd, timeout=0.05):
    r, _, _ = select.select([fd], [], [], timeout)
    return bool(r)


def _read_csi(fd):
    seq = ''
    for _ in range(16):
        if not _peek(fd, 0.03):
            break
        b = _rd(fd)
        seq += b
        if b.isalpha() or b == '~':
            break
    return seq


def _read_key(fd):
    """Read one logical key from a raw-mode fd. Returns a string key name."""
    ch = _rd(fd)
    if ch == '\x1b':
        if _peek(fd, 0.03):
            ch2 = _rd(fd)
            if ch2 == '[':
                seq = _read_csi(fd)
                if seq == 'A': return 'UP'
                if seq == 'B': return 'DOWN'
                if seq == 'C': return 'RIGHT'
                if seq == 'D': return 'LEFT'
                if seq == 'Z': return 'BACK'   # Ctrl+Tab / Shift+Tab
                return f'ESC[{seq}'
            if ch2 == 'O':
                if _peek(fd, 0.03):
                    ch3 = _rd(fd)
                    if ch3 == 'A': return 'UP'
                    if ch3 == 'B': return 'DOWN'
                    if ch3 == 'C': return 'RIGHT'
                    if ch3 == 'D': return 'LEFT'
            return f'ESC{ch2}'
        return 'BACK'   # bare Escape goes back
    if ch in ('\r', '\n'): return 'ENTER'
    if ch == '\x04': return 'QUIT'
    return ch


# ── Menu tile layout ──────────────────────────────────────────────────────────
TILE_W   = 72
TILE_H   = 66
TILE_GAP = 8
HEADER_H = 14
ICON_W   = 40
ICON_H   = 40


# ── Icon drawing functions ────────────────────────────────────────────────────
# Each draws a 40×40 icon at pixel (ix, iy) using the given foreground color.

def _draw_icon_clock(draw, ix, iy, fg):
    cx, cy, R = ix + 20, iy + 20, 16
    draw.ellipse([cx - R, cy - R, cx + R, cy + R], outline=fg, width=2)
    for ang in [0, 90, 180, 270]:
        rad = math.radians(ang)
        draw.line([cx + int((R - 5) * math.sin(rad)), cy - int((R - 5) * math.cos(rad)),
                   cx + int(R * math.sin(rad)),       cy - int(R * math.cos(rad))],
                  fill=fg, width=2)
    ha = math.radians(-60)
    draw.line([cx, cy, cx + int(9 * math.sin(ha)), cy - int(9 * math.cos(ha))],  fill=fg, width=2)
    ma = math.radians(60)
    draw.line([cx, cy, cx + int(13 * math.sin(ma)), cy - int(13 * math.cos(ma))], fill=fg, width=1)
    draw.ellipse([cx - 2, cy - 2, cx + 2, cy + 2], fill=fg)


def _draw_icon_text(draw, ix, iy, fg):
    draw.rectangle([ix + 6, iy + 2, ix + 31, iy + 37], outline=fg, width=1)
    draw.line([ix + 25, iy + 2, ix + 31, iy + 8], fill=fg, width=1)
    for i, w in enumerate([15, 13, 15, 10]):
        draw.line([ix + 10, iy + 12 + i * 6, ix + 10 + w, iy + 12 + i * 6], fill=fg, width=1)


def _draw_icon_video(draw, ix, iy, fg):
    draw.rectangle([ix + 3, iy + 8, ix + 37, iy + 32], outline=fg, width=2)
    draw.polygon([(ix + 14, iy + 14), (ix + 14, iy + 26), (ix + 28, iy + 20)], fill=fg)


def _draw_icon_digital(draw, ix, iy, fg):
    sw, sh, t = 9, 16, 2
    for px in [ix + 2, ix + 13, ix + 26, ix + 37]:
        py = iy + 12
        draw.rectangle([px + t,      py,                px + sw - t, py + t              ], fill=fg)
        draw.rectangle([px + sw - t, py + t,            px + sw,     py + sh // 2 - 1    ], fill=fg)
        draw.rectangle([px + sw - t, py + sh // 2 + 1,  px + sw,     py + sh - t         ], fill=fg)
        draw.rectangle([px + t,      py + sh - t,       px + sw - t, py + sh             ], fill=fg)
        draw.rectangle([px,          py + sh // 2 + 1,  px + t,      py + sh - t         ], fill=fg)
        draw.rectangle([px,          py + t,            px + t,      py + sh // 2 - 1    ], fill=fg)
        draw.rectangle([px + t,      py + sh // 2 - 1,  px + sw - t, py + sh // 2 + 1   ], fill=fg)
    cx2 = ix + 23
    draw.ellipse([cx2, iy + 17, cx2 + 2, iy + 19], fill=fg)
    draw.ellipse([cx2, iy + 23, cx2 + 2, iy + 25], fill=fg)


def _draw_icon_flip(draw, ix, iy, fg):
    cw, ch = 17, 26
    for bx in [ix + 3, ix + 22]:
        by = iy + 7
        draw.rectangle([bx, by, bx + cw, by + ch], outline=fg, width=1)
        mid = by + ch // 2
        draw.line([bx, mid, bx + cw, mid], fill=fg, width=1)
        draw.line([bx + 3, by + 5, bx + cw - 3, by + 5], fill=fg, width=1)


def _draw_icon_analog(draw, ix, iy, fg):
    cx, cy, R = ix + 20, iy + 20, 15
    draw.ellipse([cx - R, cy - R, cx + R, cy + R], outline=fg, width=1)
    for i in range(12):
        a  = math.radians(i * 30)
        r1 = R - 4 if i % 3 == 0 else R - 2
        draw.line([cx + int(r1 * math.sin(a)), cy - int(r1 * math.cos(a)),
                   cx + int(R  * math.sin(a)), cy - int(R  * math.cos(a))], fill=fg, width=1)
    ha = math.radians(-60)
    draw.line([cx, cy, cx + int(7  * math.sin(ha)), cy - int(7  * math.cos(ha))], fill=fg, width=2)
    ma = math.radians(60)
    draw.line([cx, cy, cx + int(11 * math.sin(ma)), cy - int(11 * math.cos(ma))], fill=fg, width=1)
    draw.ellipse([cx - 2, cy - 2, cx + 2, cy + 2], fill=fg)


def _draw_icon_file(draw, ix, iy, fg):
    draw.rectangle([ix + 8, iy + 5, ix + 32, iy + 37], outline=fg, width=1)
    draw.line([ix + 24, iy + 5, ix + 32, iy + 13], fill=fg, width=1)
    for i in range(3):
        draw.line([ix + 12, iy + 18 + i * 6, ix + 28, iy + 18 + i * 6], fill=fg, width=1)


def _draw_icon_folder(draw, ix, iy, fg):
    """Folder icon with tab at top-left."""
    # Tab at top-left
    draw.polygon([(ix + 4, iy + 14), (ix + 4, iy + 8),
                  (ix + 17, iy + 8), (ix + 21, iy + 14)], outline=fg)
    # Folder body
    draw.rectangle([ix + 4, iy + 14, ix + 36, iy + 34], outline=fg, width=2)
    # Horizontal lines inside (files)
    for i in range(2):
        draw.line([ix + 10, iy + 20 + i * 7, ix + 30, iy + 20 + i * 7], fill=fg, width=1)


def _draw_icon_webcam(draw, ix, iy, fg):
    draw.rectangle([ix + 4, iy + 11, ix + 36, iy + 33], outline=fg, width=2)
    draw.polygon([(ix + 12, iy + 11), (ix + 16, iy + 6),
                  (ix + 24, iy + 6),  (ix + 28, iy + 11)], fill=fg)
    cx2, cy2 = ix + 20, iy + 22
    draw.ellipse([cx2 - 7, cy2 - 7, cx2 + 7, cy2 + 7], outline=fg, width=2)
    draw.ellipse([cx2 - 3, cy2 - 3, cx2 + 3, cy2 + 3], fill=fg)


def _draw_icon_pc(draw, ix, iy, fg):
    draw.rectangle([ix + 3, iy + 3, ix + 37, iy + 27], outline=fg, width=2)
    draw.rectangle([ix + 17, iy + 28, ix + 23, iy + 33], fill=fg)
    draw.line([ix + 11, iy + 33, ix + 29, iy + 33], fill=fg, width=2)
    draw.line([ix + 9,  iy + 13, ix + 20, iy + 13], fill=fg, width=1)
    draw.line([ix + 9,  iy + 18, ix + 16, iy + 18], fill=fg, width=1)


def _draw_icon_esp32(draw, ix, iy, fg):
    draw.rectangle([ix + 10, iy + 7, ix + 30, iy + 33], outline=fg, width=2)
    for i in range(3):
        y = iy + 12 + i * 6
        draw.line([ix + 4, y, ix + 10, y], fill=fg, width=2)
        draw.line([ix + 30, y, ix + 36, y], fill=fg, width=2)
    draw.ellipse([ix + 13, iy + 10, ix + 16, iy + 13], fill=fg)
    draw.text((ix + 11, iy + 16), '32', fill=fg, font=_font(9))


# ── Menu rendering ────────────────────────────────────────────────────────────

def _draw_tile(draw, tx, ty, item: dict, selected: bool):
    fg = 0 if selected else 255
    bg = 255 if selected else 0
    draw.rectangle([tx, ty, tx + TILE_W - 1, ty + TILE_H - 1], fill=bg, outline=fg)
    ix = tx + (TILE_W - ICON_W) // 2
    iy = ty + 4
    item['icon_fn'](draw, ix, iy, fg)
    label = item['label']
    font  = _font(12)
    try:
        bb = draw.textbbox((0, 0), label, font=font)
        tw = bb[2] - bb[0]
    except AttributeError:
        tw = len(label) * 7
    draw.text((tx + (TILE_W - tw) // 2, ty + TILE_H - 14), label, fill=fg, font=font)


def render_menu(items: list, sel_idx: int, title: str) -> Image.Image:
    img  = Image.new('1', (SCREEN_W, SCREEN_H), 0)
    draw = ImageDraw.Draw(img)

    draw.rectangle([0, 0, SCREEN_W - 1, HEADER_H - 1], fill=255)
    hfont = _font(12)
    try:
        bb  = draw.textbbox((0, 0), title, font=hfont)
        htw = bb[2] - bb[0]
    except AttributeError:
        htw = len(title) * 7
    draw.text(((SCREEN_W - htw) // 2, 1), title, fill=0, font=hfont)

    n       = len(items)
    cols    = min(n, 4)
    rows    = math.ceil(n / cols)
    total_w = cols * TILE_W + (cols - 1) * TILE_GAP
    total_h = rows * TILE_H + (rows - 1) * TILE_GAP
    x0      = (SCREEN_W - total_w) // 2
    y0      = HEADER_H + ((SCREEN_H - HEADER_H) - total_h) // 2

    for i, item in enumerate(items):
        row, col = divmod(i, cols)
        tx = x0 + col * (TILE_W + TILE_GAP)
        ty = y0 + row * (TILE_H + TILE_GAP)
        _draw_tile(draw, tx, ty, item, i == sel_idx)

    return img


def menu_loop(ser, items: list, title: str, fd: int) -> dict:
    """Render and navigate a tile menu. Returns selected item or raises BackSignal."""
    state = [0]   # state[0] = sel index (mutable so the closure can read updates)
    cols  = min(len(items), 4)

    def redraw():
        send_frame_1bit(ser, render_menu(items, state[0], title))

    redraw()

    while True:
        if not _peek(fd, 0.2):
            continue
        key = _read_key(fd)
        if key == 'BACK':
            raise BackSignal()
        if key == 'QUIT':
            raise SystemExit(0)
        elif key == 'RIGHT':
            state[0] = (state[0] + 1) % len(items)
        elif key == 'LEFT':
            state[0] = (state[0] - 1) % len(items)
        elif key == 'DOWN':
            nxt = state[0] + cols
            if nxt < len(items):
                state[0] = nxt
        elif key == 'UP':
            nxt = state[0] - cols
            if nxt >= 0:
                state[0] = nxt
        elif key == 'ENTER':
            return items[state[0]]
        redraw()


# ── On-screen text input dialog ──────────────────────────────────────────────

def _vga_input(ser, fd: int, prompt: str) -> str | None:
    """Render a crisp 1-bit dialog box and collect a line of text. Returns None on cancel."""
    text = ['']

    def render():
        img  = Image.new('1', (SCREEN_W, SCREEN_H), 0)
        draw = ImageDraw.Draw(img)
        dw, dh = 270, 72
        dx = (SCREEN_W - dw) // 2
        dy = (SCREEN_H - dh) // 2
        # Dialog border (double-line feel)
        draw.rectangle([dx, dy, dx + dw, dy + dh], fill=0, outline=1)
        draw.rectangle([dx + 2, dy + 2, dx + dw - 2, dy + dh - 2], outline=1)
        draw.text((dx + 8, dy + 7), prompt, fill=1, font=_font(14))
        # Input field
        fx1, fy1 = dx + 8, dy + 30
        fx2, fy2 = dx + dw - 8, dy + 50
        draw.rectangle([fx1, fy1, fx2, fy2], fill=0, outline=1)
        draw.text((fx1 + 4, fy1 + 3), text[0] + '|', fill=1, font=_font(14))
        draw.text((dx + 8, dy + dh - 13), 'Enter: OK       Esc: cancel', fill=1, font=_font(10))
        send_frame_1bit(ser, img)

    render()
    while True:
        if not _peek(fd, 0.4):
            render()
            continue
        key = _read_key(fd)
        if key in ('BACK', 'QUIT'):
            return None
        if key == 'ENTER':
            return text[0].strip() or None
        if key in ('\x7f', '\x08'):
            text[0] = text[0][:-1]
        elif len(key) == 1 and ord(key[0]) >= 32:
            text[0] += key
        render()


# ── File browser ──────────────────────────────────────────────────────────────

_BROWSER_CWD = [os.path.expanduser('~')]

_FB_HDR_H    = 16
_FB_ITEM_H   = 19
_FB_FOOTER_H = 14


def _render_file_browser(cwd: str, entries: list, sel: int, scroll: int,
                          footer: str = 'Enter:open   N:new   Esc:back') -> Image.Image:
    content_h = SCREEN_H - _FB_HDR_H - _FB_FOOTER_H
    vis_rows  = content_h // _FB_ITEM_H

    # Pure 1-bit image — no Bayer dither, crisp pixels
    img  = Image.new('1', (SCREEN_W, SCREEN_H), 0)
    draw = ImageDraw.Draw(img)

    # Header bar: white background, black path text
    draw.rectangle([0, 0, SCREEN_W - 1, _FB_HDR_H - 1], fill=1)
    path_str = cwd
    font_hdr = _font(11)
    try:
        bb = draw.textbbox((0, 0), path_str, font=font_hdr)
        if bb[2] - bb[0] > SCREEN_W - 8:
            path_str = '...' + cwd[-(SCREEN_W // 9):]
    except AttributeError:
        path_str = cwd[-36:]
    draw.text((4, 2), path_str, fill=0, font=font_hdr)

    font_list = _font(14)
    for i in range(vis_rows):
        idx = scroll + i
        if idx >= len(entries):
            break
        name, kind = entries[idx]
        prefix  = '/  ' if kind == 'dir' else '   '
        display = prefix + name
        iy = _FB_HDR_H + i * _FB_ITEM_H
        if idx == sel:
            draw.rectangle([0, iy, SCREEN_W - 1, iy + _FB_ITEM_H - 2], fill=1)
            draw.text((4, iy + 2), display, fill=0, font=font_list)
        else:
            draw.text((4, iy + 2), display, fill=1, font=font_list)

    # Footer bar: white background, black hint text
    fy = SCREEN_H - _FB_FOOTER_H
    draw.rectangle([0, fy, SCREEN_W - 1, SCREEN_H - 1], fill=1)
    draw.text((4, fy + 1), footer, fill=0, font=_font(10))

    return img


def run_file_browser(ser, fd: int) -> str | None:
    """Navigate the filesystem on VGA. Returns chosen file path or None if cancelled."""
    cwd    = _BROWSER_CWD[0]
    sel    = [0]
    scroll = [0]
    content_h = SCREEN_H - _FB_HDR_H - _FB_FOOTER_H
    vis_rows  = content_h // _FB_ITEM_H

    def get_entries():
        entries = [('..', 'dir')]
        try:
            names = sorted(
                os.listdir(cwd),
                key=lambda n: (not os.path.isdir(os.path.join(cwd, n)), n.lower()),
            )
            for name in names:
                if not name.startswith('.'):
                    kind = 'dir' if os.path.isdir(os.path.join(cwd, name)) else 'file'
                    entries.append((name, kind))
        except PermissionError:
            pass
        return entries

    entries = get_entries()

    def redraw():
        send_frame_1bit(ser, _render_file_browser(cwd, entries, sel[0], scroll[0]))

    redraw()

    while True:
        if not _peek(fd, 0.2):
            continue
        key = _read_key(fd)
        if key == 'BACK':
            return None
        if key == 'QUIT':
            raise SystemExit(0)
        elif key == 'UP':
            if sel[0] > 0:
                sel[0] -= 1
                if sel[0] < scroll[0]:
                    scroll[0] = sel[0]
                redraw()
        elif key == 'DOWN':
            if sel[0] < len(entries) - 1:
                sel[0] += 1
                if sel[0] >= scroll[0] + vis_rows:
                    scroll[0] = sel[0] - vis_rows + 1
                redraw()
        elif key == 'ENTER':
            name, kind = entries[sel[0]]
            if kind == 'dir':
                target = os.path.dirname(cwd) if name == '..' else os.path.join(cwd, name)
                if os.path.isdir(target):
                    cwd = target
                    _BROWSER_CWD[0] = cwd
                    entries = get_entries()
                    sel[0] = 0
                    scroll[0] = 0
                    redraw()
            else:
                _BROWSER_CWD[0] = cwd
                return os.path.join(cwd, name)
        elif key in ('n', 'N'):
            name = _vga_input(ser, fd, 'New file name:')
            if name:
                _BROWSER_CWD[0] = cwd
                return os.path.join(cwd, name)
            redraw()


# ── ESP32 file browser ────────────────────────────────────────────────────────

_MC_BROWSER_PATH = ['/']
_MC_FB_FOOTER    = 'Enter:open   N:new   D:del   Esc:back'


def run_mc_file_browser(ser, fd: int):
    """Browse ESP32 SPIFFS filesystem. Returns chosen '/path' or None if cancelled."""
    _vga_toast(ser, ['Connecting to ESP32...'], 'ESP32 Files')

    entries_raw = _mc_list_dir(ser, '/')
    if entries_raw is None:
        _vga_toast(ser, ['ESP32 not responding.', '', 'Flash updated firmware?'], 'Error')
        while not _peek(fd, 0.2):
            time.sleep(0.1)
        _read_key(fd)
        return None

    sel    = [0]
    scroll = [0]
    content_h = SCREEN_H - _FB_HDR_H - _FB_FOOTER_H
    vis_rows  = content_h // _FB_ITEM_H

    def to_display(raw):
        # raw: list of (name, kind, size) — show name + kind only
        return [(n, k) for n, k, _ in sorted(raw, key=lambda e: (e[1] == 'file', e[0].lower()))]

    display = to_display(entries_raw)

    def refresh():
        nonlocal entries_raw, display
        raw = _mc_list_dir(ser, '/')
        if raw is not None:
            entries_raw = raw
            display     = to_display(entries_raw)

    def redraw():
        send_frame_1bit(ser, _render_file_browser(
            'ESP32:/', display, sel[0], scroll[0], footer=_MC_FB_FOOTER))

    redraw()

    while True:
        if not _peek(fd, 0.2):
            continue
        key = _read_key(fd)
        if key == 'BACK':
            return None
        if key == 'QUIT':
            raise SystemExit(0)
        elif key == 'UP':
            if sel[0] > 0:
                sel[0] -= 1
                if sel[0] < scroll[0]:
                    scroll[0] = sel[0]
                redraw()
        elif key == 'DOWN':
            if sel[0] < len(display) - 1:
                sel[0] += 1
                if sel[0] >= scroll[0] + vis_rows:
                    scroll[0] = sel[0] - vis_rows + 1
                redraw()
        elif key == 'ENTER':
            if not display:
                continue
            name, kind = display[sel[0]]
            if kind == 'file':
                return '/' + name.lstrip('/')
        elif key in ('n', 'N'):
            name = _vga_input(ser, fd, 'New file on ESP32:')
            if name:
                return '/' + name.lstrip('/')
            redraw()
        elif key in ('d', 'D'):
            if display and display[sel[0]][1] == 'file':
                name, _ = display[sel[0]]
                _vga_toast(ser, [f'Deleting {name}...'])
                _mc_delete(ser, '/' + name.lstrip('/'))
                refresh()
                if sel[0] >= len(display):
                    sel[0] = max(0, len(display) - 1)
                scroll[0] = max(0, min(scroll[0], max(0, len(display) - vis_rows)))
                redraw()


# ── Clock rendering ───────────────────────────────────────────────────────────

_SEG_MAP = {
    '0': 'abcdef', '1': 'bc',     '2': 'abdeg',
    '3': 'abcdg',  '4': 'bcfg',   '5': 'acdfg',
    '6': 'acdefg', '7': 'abc',    '8': 'abcdefg',
    '9': 'abcdfg',
}


def _draw_7seg(draw, x, y, w, h, ch, t=4, color=255):
    segs = _SEG_MAP.get(ch, '')
    m    = y + h // 2
    if 'a' in segs: draw.rectangle([x + t,     y,         x + w - t, y + t    ], fill=color)
    if 'b' in segs: draw.rectangle([x + w - t, y + t,     x + w,     m - 1    ], fill=color)
    if 'c' in segs: draw.rectangle([x + w - t, m + 1,     x + w,     y + h - t], fill=color)
    if 'd' in segs: draw.rectangle([x + t,     y + h - t, x + w - t, y + h    ], fill=color)
    if 'e' in segs: draw.rectangle([x,         m + 1,     x + t,     y + h - t], fill=color)
    if 'f' in segs: draw.rectangle([x,         y + t,     x + t,     m - 1    ], fill=color)
    if 'g' in segs: draw.rectangle([x + t,     m - t//2,  x + w - t, m + t//2 ], fill=color)


def render_digital_clock(now: datetime.datetime) -> np.ndarray:
    img  = Image.new('L', (SCREEN_W, SCREEN_H), 0)
    draw = ImageDraw.Draw(img)

    dw, dh  = 34, 60
    dgap    = 5
    cw, gap = 16, 16
    t       = 4

    total_w = 6 * dw + 3 * dgap + 2 * (cw + gap)
    x       = (SCREEN_W - total_w) // 2 - 3
    y       = (SCREEN_H - dh) // 2 - 10

    ts       = now.strftime('%H%M%S')
    blink_on = now.microsecond < 500_000

    for gi, pair in enumerate((ts[0:2], ts[2:4], ts[4:6])):
        for di, ch in enumerate(pair):
            _draw_7seg(draw, x, y, dw, dh, ch, t)
            x += dw
            if di == 0:
                x += dgap
        if gi < 2:
            if blink_on:
                cx  = x + cw // 2
                r   = 4
                cy1 = y + dh // 3
                cy2 = y + 2 * dh // 3
                draw.ellipse([cx - r, cy1 - r, cx + r, cy1 + r], fill=255)
                draw.ellipse([cx - r, cy2 - r, cx + r, cy2 + r], fill=255)
            x += cw + gap

    font = _font(16)
    ds   = now.strftime('%A, %B %d %Y')
    try:
        bb = draw.textbbox((0, 0), ds, font=font)
        tw = bb[2] - bb[0]
    except AttributeError:
        tw = len(ds) * 7
    draw.text(((SCREEN_W - tw) // 2, y + dh + 10), ds, fill=180, font=font)

    return np.array(img, dtype=np.uint8)


class _FlipState:
    ANIM_DUR = 0.4

    def __init__(self):
        self.digits = [''] * 6
        self.anims: dict = {}

    def tick(self, new_digits):
        t = time.perf_counter()
        for i, (old, new) in enumerate(zip(self.digits, new_digits)):
            if old != new and old:
                self.anims[i] = (t, old)
        self.digits = list(new_digits)

    def state_for(self, i):
        new_ch = self.digits[i]
        if i not in self.anims:
            return new_ch, None, 1.0
        start_t, old_ch = self.anims[i]
        progress = (time.perf_counter() - start_t) / self.ANIM_DUR
        if progress >= 1.0:
            del self.anims[i]
            return new_ch, None, 1.0
        return new_ch, old_ch, progress


def _draw_flip_card(base_img, x, y, w, h, font, new_ch, old_ch, progress):
    mid    = y + h // 2
    half_h = h // 2
    bg, fg = 35, 230

    try:
        nearest = Image.Resampling.NEAREST
    except AttributeError:
        nearest = Image.NEAREST

    def make_card(ch):
        tmp = Image.new('L', (w, h), bg)
        td  = ImageDraw.Draw(tmp)
        try:
            bb = td.textbbox((0, 0), ch, font=font)
            tx = (w - (bb[2] - bb[0])) // 2 - bb[0]
            ty = (h - (bb[3] - bb[1])) // 2 - bb[1]
        except AttributeError:
            tx, ty = w // 4, h // 4
        td.text((tx, ty), ch, fill=fg, font=font)
        return tmp

    if old_ch is None or progress >= 1.0:
        base_img.paste(make_card(new_ch), (x, y))
    else:
        new_card = make_card(new_ch)
        old_card = make_card(old_ch)
        blank    = Image.new('L', (w, half_h), bg)

        if progress < 0.5:
            fold_h  = max(1, int(half_h * (1.0 - 2.0 * progress)))
            old_top = old_card.crop((0, 0, w, half_h)).resize((w, fold_h), nearest)
            base_img.paste(blank, (x, y))
            base_img.paste(old_top, (x, mid - fold_h))
            base_img.paste(old_card.crop((0, half_h, w, h)), (x, mid))
        else:
            grow_h  = max(1, int(half_h * (2.0 * progress - 1.0)))
            new_top = new_card.crop((0, 0, w, half_h)).resize((w, grow_h), nearest)
            base_img.paste(blank, (x, y))
            base_img.paste(new_top, (x, mid - grow_h))
            base_img.paste(new_card.crop((0, half_h, w, h)), (x, mid))

    draw = ImageDraw.Draw(base_img)
    draw.rectangle([x,     mid - 1, x + w - 1, mid - 1], fill=0)
    draw.rectangle([x,     mid,     x + w - 1, mid    ], fill=60)
    draw.rectangle([x, y, x + w - 1, y + h - 1], outline=70)


def render_flip_clock(now: datetime.datetime, state: _FlipState) -> np.ndarray:
    img  = Image.new('L', (SCREEN_W, SCREEN_H), 0)
    font = _font(52)
    cw, ch = 42, 74
    gap     = 3
    sep     = 14

    total_w = 3 * (2 * cw + gap) + 2 * sep
    x0  = (SCREEN_W - total_w) // 2
    y0  = (SCREEN_H - ch) // 2

    ts = now.strftime('%H%M%S')
    state.tick(list(ts))

    x = x0
    for gi in range(3):
        for di in range(2):
            idx        = gi * 2 + di
            n, o, prog = state.state_for(idx)
            _draw_flip_card(img, x, y0, cw, ch, font, n, o, prog)
            x += cw
            if di == 0:
                x += gap
        if gi < 2:
            draw = ImageDraw.Draw(img)
            dx   = x + sep // 2
            r    = 3
            cy1  = y0 + ch // 3
            cy2  = y0 + 2 * ch // 3
            draw.ellipse([dx - r, cy1 - r, dx + r, cy1 + r], fill=200)
            draw.ellipse([dx - r, cy2 - r, dx + r, cy2 + r], fill=200)
            x += sep

    return np.array(img, dtype=np.uint8)


def render_analog_clock(now: datetime.datetime) -> np.ndarray:
    img  = Image.new('L', (SCREEN_W, SCREEN_H), 0)
    draw = ImageDraw.Draw(img)

    cx, cy = SCREEN_W // 2, SCREEN_H // 2
    Ry = cy - 4
    Rx = int(Ry * SCREEN_W * 3 // (SCREEN_H * 4))

    draw.ellipse([cx - Rx, cy - Ry, cx + Rx, cy + Ry], outline=200)

    for i in range(60):
        angle  = 2 * math.pi * i / 60
        sa, ca = math.sin(angle), math.cos(angle)
        f_in   = (Ry - 14) / Ry if i % 5 == 0 else (Ry - 6) / Ry
        lw     = 3 if i % 5 == 0 else 1
        draw.line([cx + f_in * Rx * sa, cy - f_in * Ry * ca,
                   cx + Rx * sa,        cy - Ry * ca],
                  fill=200, width=lw)

    h_ang = 2 * math.pi * (now.hour % 12 + now.minute / 60 + now.second / 3600) / 12
    m_ang = 2 * math.pi * (now.minute + now.second / 60) / 60
    s_ang = 2 * math.pi * (now.second + now.microsecond / 1_000_000) / 60

    for angle, frac, lw in [(h_ang, 0.45, 5), (m_ang, 0.65, 3), (s_ang, 0.78, 2)]:
        sa, ca = math.sin(angle), math.cos(angle)
        draw.line([cx, cy, cx + frac * Rx * sa, cy - frac * Ry * ca], fill=255, width=lw)

    draw.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=255)
    return np.array(img, dtype=np.uint8)


# ── Clock app ─────────────────────────────────────────────────────────────────

def run_clock(ser, style: str, fd: int):
    flip_st   = _FlipState()
    frame_dur = 1.0 / 15.0
    while True:
        if _peek(fd, 0):
            key = _read_key(fd)
            if key == 'BACK': raise BackSignal()
            if key == 'QUIT': raise SystemExit(0)
        t0  = time.perf_counter()
        now = datetime.datetime.now()
        if style == 'digital':
            gray = render_digital_clock(now)
        elif style == 'flip':
            gray = render_flip_clock(now, flip_st)
        else:
            gray = render_analog_clock(now)
        ser.write(SYNC + threshold_gray(gray))
        ser.flush()
        wait = frame_dur - (time.perf_counter() - t0)
        if wait > 0:
            time.sleep(wait)


# ── Text editor app ───────────────────────────────────────────────────────────

_TEXT_STATUS_H = 13   # pixels reserved at the bottom for the status bar

def run_text(ser, fd: int, filepath: str | None = None, mc_filepath: str | None = None):
    """Interactive text editor. filepath=local PC path, mc_filepath=ESP32 path ('' = new)."""
    _use_mc = (mc_filepath is not None)
    _fp     = [filepath]
    _mc_fp  = [mc_filepath]   # '' means unnamed new ESP32 file
    _dirty  = [False]

    font = _font(14)
    try:
        bbox = font.getbbox("M")
        cw   = bbox[2] - bbox[0]
        lh   = bbox[3] - bbox[1] + 2
    except AttributeError:
        cw, lh = 6, 13

    text_h = SCREEN_H - _TEXT_STATUS_H
    cols   = max(1, SCREEN_W // cw)
    rows   = max(1, text_h // lh)

    buf      = [[' '] * cols for _ in range(rows)]
    view_top = 0
    cr, cc   = 0, 0
    sel      = None

    def _load_lines(text: str):
        nonlocal buf
        buf = []
        for line_str in text.splitlines():
            row_buf = [' '] * cols
            for j, ch in enumerate(line_str[:cols]):
                row_buf[j] = ch
            buf.append(row_buf)
        if not buf:
            buf.append([' '] * cols)

    # Load existing file content if provided
    if _use_mc and _mc_fp[0]:
        raw = _mc_read_file(ser, _mc_fp[0])
        if raw is not None:
            _load_lines(raw.decode('utf-8', errors='replace'))
    elif not _use_mc and _fp[0] and os.path.exists(_fp[0]):
        try:
            with open(_fp[0], 'r', encoding='utf-8', errors='replace') as f:
                _load_lines(f.read())
        except OSError:
            pass

    def ar():
        return view_top + cr

    def ensure(r):
        while r >= len(buf):
            buf.append([' '] * cols)

    def set_cur(new_ar, new_cc):
        nonlocal cr, cc, view_top
        new_ar = max(0, min(len(buf) - 1, new_ar))
        new_cc = max(0, min(cols - 1, new_cc))
        if new_ar < view_top:
            view_top = new_ar
        elif new_ar >= view_top + rows:
            view_top = new_ar - rows + 1
        cr = new_ar - view_top
        cc = new_cc

    def pos_le(p1, p2):
        return p1[0] < p2[0] or (p1[0] == p2[0] and p1[1] <= p2[1])

    def sel_bounds():
        if sel is None:
            return None
        a, b = sel, (ar(), cc)
        return (a, b) if pos_le(a, b) else (b, a)

    def in_sel(abs_r, c):
        b = sel_bounds()
        if not b:
            return False
        (r0, c0), (r1, c1) = b
        if abs_r < r0 or abs_r > r1: return False
        if abs_r == r0 and c < c0:   return False
        if abs_r == r1 and c > c1:   return False
        return True

    def sel_text():
        b = sel_bounds()
        if not b:
            return ''
        (r0, c0), (r1, c1) = b
        lines = []
        for r in range(r0, min(r1 + 1, len(buf))):
            lo = c0 if r == r0 else 0
            hi = c1 if r == r1 else cols - 1
            lines.append(''.join(buf[r][lo:hi + 1]))
        return '\n'.join(ln.rstrip() for ln in lines)

    def delete_sel():
        nonlocal sel
        b = sel_bounds()
        if not b:
            return
        (r0, c0), (r1, c1) = b
        for r in range(r0, min(r1 + 1, len(buf))):
            lo = c0 if r == r0 else 0
            hi = c1 if r == r1 else cols - 1
            for c in range(lo, hi + 1):
                buf[r][c] = ' '
        sel = None
        set_cur(r0, c0)

    def render(cursor_on):
        img  = Image.new('1', (SCREEN_W, SCREEN_H), 0)
        draw = ImageDraw.Draw(img)
        for r in range(rows):
            abs_r = view_top + r
            if abs_r >= len(buf):
                break
            for c in range(cols):
                glyph = buf[abs_r][c]
                x, y  = c * cw, r * lh
                if in_sel(abs_r, c):
                    draw.rectangle([x, y, x + cw - 1, y + lh - 1], fill=1)
                    draw.text((x, y), glyph, fill=0, font=font)
                elif glyph != ' ':
                    draw.text((x, y), glyph, fill=1, font=font)
        if cursor_on:
            x, y = cc * cw, cr * lh
            draw.rectangle([x, y, x + cw - 1, y + lh - 1], fill=1)
        # Status bar
        sy = SCREEN_H - _TEXT_STATUS_H
        draw.rectangle([0, sy, SCREEN_W - 1, SCREEN_H - 1], fill=1)
        if _use_mc:
            fname = ('ESP32:' + _mc_fp[0]) if _mc_fp[0] else '[ESP32 new  ^S to save]'
        else:
            fname = _fp[0] if _fp[0] else '[untitled  saves to ~/]'
        mark   = '*' if _dirty[0] else ' '
        hint   = '  ^S  Esc'
        font9  = _font(9)
        label  = mark + fname + hint
        try:
            bb = draw.textbbox((0, 0), label, font=font9)
            while bb[2] - bb[0] > SCREEN_W - 4 and len(fname) > 6:
                fname = '...' + fname[4:]
                label = mark + fname + hint
                bb    = draw.textbbox((0, 0), label, font=font9)
        except AttributeError:
            pass
        status = label
        draw.text((2, sy + 1), status, fill=0, font=_font(9))
        return img.tobytes()

    def send(cursor_on):
        ser.write(SYNC + render(cursor_on))
        ser.flush()

    _save_dir = os.path.dirname(_fp[0]) if _fp[0] else os.path.expanduser('~')

    def save_file():
        content = '\n'.join(''.join(row).rstrip() for row in buf)
        if _use_mc:
            if not _mc_fp[0]:
                name = _vga_input(ser, fd, 'Save to ESP32:')
                if not name:
                    return
                _mc_fp[0] = '/' + name.lstrip('/')
            ok = _mc_write_file(ser, _mc_fp[0], content.encode('utf-8'))
            if ok:
                _dirty[0] = False
        else:
            if not _fp[0]:
                name = _vga_input(ser, fd, f'Save to  {_save_dir}/')
                if not name:
                    return
                _fp[0] = os.path.join(_save_dir, name) if os.sep not in name else name
            with open(_fp[0], 'w', encoding='utf-8') as f:
                f.write(content)
            _dirty[0] = False

    def put(glyph):
        ensure(ar())
        buf[ar()][cc] = glyph
        _dirty[0] = True
        new_cc = cc + 1
        new_ar = ar()
        if new_cc >= cols:
            new_cc = 0
            new_ar += 1
            ensure(new_ar)
        set_cur(new_ar, new_cc)

    def newline():
        new_ar = ar() + 1
        ensure(new_ar)
        _dirty[0] = True
        set_cur(new_ar, 0)

    def backspace():
        _dirty[0] = True
        if cc > 0:
            buf[ar()][cc - 1] = ' '
            set_cur(ar(), cc - 1)
        elif ar() > 0:
            buf[ar() - 1][cols - 1] = ' '
            set_cur(ar() - 1, cols - 1)

    def fwd_delete():
        if ar() < len(buf):
            _dirty[0] = True
            row = buf[ar()]
            del row[cc]
            row.append(' ')

    def move(dr, dc, shift):
        nonlocal sel
        if shift:
            if sel is None:
                sel = (ar(), cc)
        else:
            sel = None
        set_cur(ar() + dr, cc + dc)

    def clip_copy():
        text = sel_text() if sel else '\n'.join(''.join(row).rstrip() for row in buf)
        for cmd, args in [(['wl-copy'], []),
                          (['xclip'], ['-selection', 'clipboard']),
                          (['xsel'], ['--clipboard', '--input'])]:
            if shutil.which(cmd[0]):
                proc = subprocess.Popen(cmd + args, stdin=subprocess.PIPE,
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                proc.stdin.write(text.encode())
                proc.stdin.close()
                return

    def clip_paste():
        for cmd in [['wl-paste', '--no-newline'],
                    ['xclip', '-selection', 'clipboard', '-o'],
                    ['xsel', '--clipboard', '--output']]:
            if shutil.which(cmd[0]):
                res = subprocess.run(cmd, capture_output=True)
                if res.returncode == 0:
                    return res.stdout.decode('utf-8', errors='replace')
        return ''

    def rd():
        return os.read(fd, 1).decode('latin-1')

    def peek(timeout=0.05):
        got, _, _ = select.select([fd], [], [], timeout)
        return bool(got)

    def read_csi():
        seq = ''
        for _ in range(16):
            if not peek():
                break
            b = rd()
            seq += b
            if b.isalpha() or b == '~':
                break
        return seq

    old_sigint = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        send(True)
        last_blink = time.perf_counter()
        blink      = True
        while True:
            wait = 0.5 - (time.perf_counter() - last_blink)
            if not peek(max(0.0, wait)):
                blink = not blink
                send(blink)
                last_blink = time.perf_counter()
                continue

            ch_in = rd()
            if ch_in == '\x04':             # Ctrl+D: back to menu
                raise BackSignal()
            elif ch_in == '\x09':           # Tab: insert 4 spaces
                for _ in range(4): put(' ')
            elif ch_in == '\x13':           # Ctrl+S: save
                save_file()
            elif ch_in == '\x01':           # Ctrl+A: select all
                sel = (0, 0)
                set_cur(len(buf) - 1, cols - 1)
            elif ch_in == '\x03':           # Ctrl+C: copy
                clip_copy()
            elif ch_in == '\x16':           # Ctrl+V: paste
                sel = None
                for glyph in clip_paste():
                    if glyph == '\n':       newline()
                    elif ord(glyph) >= 32:  put(glyph)
            elif ch_in == '\x1b':
                if peek():
                    ch2 = rd()
                    if ch2 == '[':
                        seq = read_csi()
                        if   seq == 'Z':                    raise BackSignal()
                        elif seq == 'A':                    move(-1,  0, False)
                        elif seq == 'B':                    move( 1,  0, False)
                        elif seq == 'C':                    move( 0,  1, False)
                        elif seq == 'D':                    move( 0, -1, False)
                        elif seq in ('1;5A', '1;2A', 'a'): move(-1,  0, True)
                        elif seq in ('1;5B', '1;2B', 'b'): move( 1,  0, True)
                        elif seq in ('1;5C', '1;2C', 'c'): move( 0,  1, True)
                        elif seq in ('1;5D', '1;2D', 'd'): move( 0, -1, True)
                        elif seq == '3~':
                            if sel is not None: delete_sel()
                            else:               fwd_delete()
                    elif ch2 == 'O':
                        if peek():
                            ch3 = rd()
                            if   ch3 == 'A': move(-1,  0, False)
                            elif ch3 == 'B': move( 1,  0, False)
                            elif ch3 == 'C': move( 0,  1, False)
                            elif ch3 == 'D': move( 0, -1, False)
                else:
                    raise BackSignal()      # bare Escape = back
            elif ch_in in ('\r', '\n'):
                sel = None
                newline()
            elif ch_in in ('\x7f', '\x08'):
                if sel is not None: delete_sel()
                else:               backspace()
            elif ord(ch_in) >= 32:
                delete_sel()
                put(ch_in)

            blink = True
            send(True)
            last_blink = time.perf_counter()
    finally:
        signal.signal(signal.SIGINT, old_sigint)


# ── Video helpers ─────────────────────────────────────────────────────────────

def get_source_fps(path: str) -> float:
    if not shutil.which("ffprobe"):
        return 30.0
    try:
        out = subprocess.check_output([
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=r_frame_rate",
            "-of", "default=noprint_wrappers=1:nokey=1",
            path,
        ], stderr=subprocess.DEVNULL, text=True).strip()
        num, den = out.split("/")
        return float(num) / float(den)
    except Exception:
        return 30.0


def ffmpeg_frame_iter(path: str, source_fps: float):
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found — install it to use video playback.")
    cmd = [
        "ffmpeg", "-hide_banner",
        "-i", path,
        "-vf", f"scale={SCREEN_W}:{SCREEN_H}",
        "-pix_fmt", "gray",
        "-r", f"{source_fps:.3f}",
        "-f", "rawvideo", "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    raw_bytes      = SCREEN_W * SCREEN_H
    achievable_fps = BAUD / 10 / (FRAME_BYTES + len(SYNC))
    step           = max(1, round(source_fps / achievable_fps))
    t_start        = None
    source_idx     = 0
    next_yield_idx = 0
    try:
        while True:
            chunk = proc.stdout.read(raw_bytes)
            if len(chunk) < raw_bytes:
                break
            if source_idx >= next_yield_idx:
                frame = np.frombuffer(chunk, dtype=np.uint8).reshape(SCREEN_H, SCREEN_W)
                if t_start is None:
                    t_start = time.perf_counter()
                yield frame
                elapsed        = time.perf_counter() - t_start
                next_yield_idx = max(source_idx + step, int(elapsed * source_fps))
            source_idx += 1
    finally:
        proc.stdout.close()
        proc.wait()


def webcam_frame_iter(index: int):
    try:
        import cv2
    except ImportError:
        sys.exit("Webcam mode needs opencv-python: pip install opencv-python")
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        sys.exit(f"Cannot open webcam {index}")
    try:
        while True:
            ret, bgr = cap.read()
            if not ret:
                break
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (SCREEN_W, SCREEN_H))
            yield gray
    finally:
        cap.release()


def start_audio(path: str):
    if not shutil.which("ffplay"):
        return None
    return subprocess.Popen(
        ["ffplay", "-nodisp", "-loop", "0", path],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


# ── Video apps ────────────────────────────────────────────────────────────────

def run_video_file(ser, path: str, fd: int):
    source_fps = get_source_fps(path)
    audio_proc = start_audio(path)
    ema = None
    try:
        for gray in ffmpeg_frame_iter(path, source_fps):
            if _peek(fd, 0):
                key = _read_key(fd)
                if key == 'BACK': raise BackSignal()
                if key == 'QUIT': raise SystemExit(0)
            gf  = gray.astype(np.float32)
            ema = gf if ema is None else 0.75 * gf + 0.25 * ema
            ser.write(SYNC + dither_gray(ema.astype(np.uint8)))
            ser.flush()
    finally:
        if audio_proc and audio_proc.poll() is None:
            audio_proc.kill()
            audio_proc.wait()


def run_webcam(ser, index: int, fd: int):
    ema = None
    for gray in webcam_frame_iter(index):
        if _peek(fd, 0):
            key = _read_key(fd)
            if key == 'BACK': raise BackSignal()
            if key == 'QUIT': raise SystemExit(0)
        gf  = gray.astype(np.float32)
        ema = gf if ema is None else 0.75 * gf + 0.25 * ema
        ser.write(SYNC + dither_gray(ema.astype(np.uint8)))
        ser.flush()


# ── Path prompt ───────────────────────────────────────────────────────────────

def _prompt_path(ser, fd: int, old_tty, prompt: str) -> str:
    """Show a prompt on VGA, drop to cooked terminal mode, read a line, go raw again."""
    img  = Image.new('L', (SCREEN_W, SCREEN_H), 0)
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, SCREEN_W - 1, HEADER_H - 1], fill=255)
    draw.text((4, 2), 'Enter Path', fill=0, font=_font(10))
    draw.text((10, 30), prompt, fill=255, font=_font(11))
    draw.text((10, 55), 'Type in terminal, then press Enter', fill=160, font=_font(9))
    send_frame(ser, img)
    termios.tcsetattr(fd, termios.TCSADRAIN, old_tty)
    print(f'\n{prompt}', end='', flush=True)
    result = sys.stdin.readline().strip()
    tty.setraw(fd)
    return result


# ── Mini OS shell ─────────────────────────────────────────────────────────────

def shell(ser):
    fd      = sys.stdin.fileno()
    old_tty = termios.tcgetattr(fd)
    tty.setraw(fd)
    try:
        _run_os(ser, fd, old_tty)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_tty)
        print()


def _run_os(ser, fd: int, old_tty):
    main_items = [
        {'label': 'Clock', 'icon_fn': _draw_icon_clock,  'action': 'clock'},
        {'label': 'Text',  'icon_fn': _draw_icon_text,   'action': 'text'},
        {'label': 'Files', 'icon_fn': _draw_icon_folder, 'action': 'files'},
        {'label': 'Video', 'icon_fn': _draw_icon_video,  'action': 'video'},
    ]
    clock_items = [
        {'label': 'Digital', 'icon_fn': _draw_icon_digital, 'action': 'digital'},
        {'label': 'Flip',    'icon_fn': _draw_icon_flip,    'action': 'flip'},
        {'label': 'Analog',  'icon_fn': _draw_icon_analog,  'action': 'analog'},
    ]
    video_items = [
        {'label': 'File',   'icon_fn': _draw_icon_file,   'action': 'file'},
        {'label': 'Webcam', 'icon_fn': _draw_icon_webcam, 'action': 'webcam'},
    ]
    source_items = [
        {'label': 'PC',    'icon_fn': _draw_icon_pc,    'action': 'pc'},
        {'label': 'ESP32', 'icon_fn': _draw_icon_esp32, 'action': 'esp32'},
    ]

    while True:
        try:
            top = menu_loop(ser, main_items, 'mda OS', fd)
        except BackSignal:
            continue   # already at top level, nowhere to go back

        action = top['action']

        if action == 'text':
            while True:
                try:
                    src = menu_loop(ser, source_items, 'Text', fd)
                except BackSignal:
                    break
                try:
                    if src['action'] == 'pc':
                        run_text(ser, fd, filepath=None)
                    else:
                        run_text(ser, fd, mc_filepath='')
                except BackSignal:
                    pass

        elif action == 'files':
            while True:
                try:
                    src = menu_loop(ser, source_items, 'Files', fd)
                except BackSignal:
                    break
                try:
                    if src['action'] == 'pc':
                        fpath = run_file_browser(ser, fd)
                        if fpath is not None:
                            run_text(ser, fd, filepath=fpath)
                    else:
                        mc_path = run_mc_file_browser(ser, fd)
                        if mc_path is not None:
                            run_text(ser, fd, mc_filepath=mc_path)
                except BackSignal:
                    pass

        elif action == 'clock':
            while True:
                try:
                    sub = menu_loop(ser, clock_items, 'Clock', fd)
                except BackSignal:
                    break
                try:
                    run_clock(ser, sub['action'], fd)
                except BackSignal:
                    pass   # back to clock sub-menu

        elif action == 'video':
            while True:
                try:
                    sub = menu_loop(ser, video_items, 'Video', fd)
                except BackSignal:
                    break
                try:
                    if sub['action'] == 'file':
                        path = _prompt_path(ser, fd, old_tty, 'Video file path: ')
                        if path:
                            run_video_file(ser, path, fd)
                    else:
                        idx_s = _prompt_path(ser, fd, old_tty, 'Webcam index (default 0): ')
                        run_webcam(ser, int(idx_s) if idx_s.isdigit() else 0, fd)
                except BackSignal:
                    pass   # back to video sub-menu


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)

    port = sys.argv[1]
    ser  = serial.Serial()
    ser.port     = port
    ser.baudrate = BAUD
    ser.timeout  = 2
    ser.dtr      = False
    ser.rts      = False
    ser.open()
    time.sleep(0.5)
    ser.reset_input_buffer()

    print(f"mda OS  {SCREEN_W}x{SCREEN_H}  port={port}  baud={BAUD}")
    print("Arrow keys: navigate  |  Enter: select  |  Ctrl+Tab / Tab: back\n")

    try:
        shell(ser)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        ser.close()


if __name__ == '__main__':
    main()
