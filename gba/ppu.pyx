# cython: boundscheck=False, wraparound=False, cdivision=True
"""GBA PPU (Pixel Processing Unit) — scanline-based graphics renderer.

Renders 240x160 visible pixels at ~60 fps. Supports tile modes (0-2),
bitmap modes (3-5), sprites, and priority compositing.

Scanline timing (see GBATEK "LCD I/O Display Control"):
  - Each scanline = 1232 cycles (SCANLINE_CYCLES)
    - H-draw (visible): 960 cycles (H_DRAW_CYCLES) — pixels rendered here
    - H-blank: 272 cycles — HBlank IRQ + DMA fires here
  - Total lines per frame: 228
    - Lines 0-159: visible (V-draw)
    - Lines 160-227: V-blank (VBlank IRQ + DMA fires at line 160)
  - Full frame = 228 × 1232 = 280,896 cycles ≈ 59.73 Hz

Compositing pipeline (per scanline):
  1. Render each enabled BG layer (lowest priority first → highest overwrites)
  2. Render sprites (OBJ) on top, respecting per-sprite priority
  3. Apply windowing (WIN0/WIN1/OBJ window) to mask layers per-pixel
  4. Apply color effects (alpha blend / brighten / darken) using BLDCNT/BLDALPHA
  5. Write final RGB to framebuffer

Layer tracking for blending:
  Each pixel tracks both the "top" layer (what's visible) and the "second"
  layer (what's behind it).  Alpha blending requires both layers — BLDCNT
  specifies which layers are blend sources/targets.  The _sl_layer and
  _sl2_layer arrays track layer IDs (0-3 = BG0-3, 4 = OBJ, 5 = backdrop).
"""

cimport cython
from libc.stdint cimport uint8_t

from gba.core_wrapper cimport CMemory

from gba.constants import (
    DMA_TRIGGER_HBLANK,
    DMA_TRIGGER_VBLANK,
    DISPSTAT_HBLANK_FLAG,
    DISPSTAT_HBLANK_IRQ,
    DISPSTAT_VBLANK_FLAG,
    DISPSTAT_VBLANK_IRQ,
    DISPSTAT_VCOUNTER_FLAG,
    DISPSTAT_VCOUNTER_IRQ,
    H_DRAW_CYCLES,
    IRQ_HBLANK,
    IRQ_VBLANK,
    IRQ_VCOUNT,
    SCANLINE_CYCLES,
    SCREEN_HEIGHT,
    SCREEN_WIDTH,
    TOTAL_LINES,
    VRAM_SIZE as _VRAM_SIZE,
)

cdef unsigned int VRAM_SIZE = _VRAM_SIZE

# ---------------------------------------------------------------------------
# Sprite size lookup: (shape, size) -> (width, height)
# OAM attr0 bits 14-15 = shape, attr1 bits 14-15 = size
# See GBATEK "OBJ Attributes" for the full matrix.
# ---------------------------------------------------------------------------
_SPRITE_SIZES = {
    # shape 0 — square
    (0, 0): (8, 8),
    (0, 1): (16, 16),
    (0, 2): (32, 32),
    (0, 3): (64, 64),
    # shape 1 — wide
    (1, 0): (16, 8),
    (1, 1): (32, 8),
    (1, 2): (32, 16),
    (1, 3): (64, 32),
    # shape 2 — tall
    (2, 0): (8, 16),
    (2, 1): (8, 32),
    (2, 2): (16, 32),
    (2, 3): (32, 64),
}

# BG screen sizes for regular (non-affine) backgrounds
# BGCNT bits 14-15 select the screen size.
# Larger sizes use multiple 32×32-tile screen blocks (SBBs) tiled together.
_REG_BG_SIZES = [
    (256, 256),   # 0: 1 SBB (32×32 tiles)
    (512, 256),   # 1: 2 SBBs horizontal
    (256, 512),   # 2: 2 SBBs vertical
    (512, 512),   # 3: 4 SBBs (2×2 grid)
]

# Affine BG screen sizes (in pixels) — always square, one SBB
_AFF_BG_SIZES = [128, 256, 512, 1024]

# Pre-computed 5-bit → 8-bit color LUT (GBA uses 15-bit BGR555 color)
_5TO8 = [(c << 3) | (c >> 2) for c in range(32)]


# ------------------------------------------------------------------
# Module-level cdef helper functions
# ------------------------------------------------------------------

cdef inline int _to_signed16(int v):
    return v - 0x10000 if v >= 0x8000 else v

cdef inline int _to_signed28(int v):
    """GBA affine reference points are 28-bit signed (27.8 fixed)."""
    if v & 0x08000000:
        return v - 0x10000000
    return v & 0x0FFFFFFF

cdef int _read_tile_pixel_c(
    uint8_t* vram_ptr,
    unsigned int vram_size,
    unsigned int tile_base,
    unsigned int tile_num,
    unsigned int x,
    unsigned int y,
    unsigned int palette_mode,
    unsigned int palette_num,
):
    """Read a single pixel's palette index from tile data in VRAM.

    Tile data can be 4bpp (16 colors, 32 bytes/tile) or 8bpp (256 colors,
    64 bytes/tile).  In 4bpp mode, each byte stores two pixels (low nibble
    first).  The palette_num selects which of the 16 sub-palettes to use.
    Returns the raw palette index (0 = transparent).
    """
    cdef unsigned int addr, byte_val
    if palette_mode == 0:
        # 4bpp: 32 bytes per tile
        addr = tile_base + tile_num * 32 + y * 4 + x // 2
        if addr >= vram_size:
            return 0
        byte_val = vram_ptr[addr]
        return (byte_val >> 4) & 0x0F if (x & 1) else byte_val & 0x0F
    else:
        # 8bpp: 64 bytes per tile
        addr = tile_base + tile_num * 64 + y * 8 + x
        if addr >= vram_size:
            return 0
        return vram_ptr[addr]

cdef int _oam_affine_param_c(uint8_t* oam_ptr, unsigned int group, unsigned int index):
    """Read a 16-bit signed affine parameter from OAM rotation data."""
    cdef unsigned int addr, val
    addr = group * 32 + 6 + index * 8
    val = oam_ptr[addr] | (oam_ptr[addr + 1] << 8)
    return val - 0x10000 if val >= 0x8000 else val


cdef class PPU:
    """Scanline-based Pixel Processing Unit for the GBA."""

    cdef public CMemory cmem
    cdef public bytearray framebuffer
    cdef public int cycle_counter
    cdef public bint _in_hblank
    cdef public object dma
    cdef public list _sprite_buffer
    cdef public list _sprite_priority
    # Per-scanline compositing state for windowing & blending
    cdef list _sl_layer
    cdef list _sl2_r, _sl2_g, _sl2_b, _sl2_layer
    cdef object _win_flags

    def __init__(self, CMemory cmem):
        self.cmem = cmem

        # 240*160 pixels, 3 bytes each (R, G, B)
        self.framebuffer = bytearray(SCREEN_WIDTH * SCREEN_HEIGHT * 3)

        self.cycle_counter = 0
        self._in_hblank = False

        # DMA controller reference (set by Emulator after construction)
        self.dma = None

        # Per-scanline working buffers — reused every line to avoid allocation.
        self._sprite_buffer = [0] * SCREEN_WIDTH
        self._sprite_priority = [4] * SCREEN_WIDTH
        self._sl_layer = [5] * SCREEN_WIDTH
        self._sl2_r = [0] * SCREEN_WIDTH
        self._sl2_g = [0] * SCREEN_WIDTH
        self._sl2_b = [0] * SCREEN_WIDTH
        self._sl2_layer = [5] * SCREEN_WIDTH
        self._win_flags = None

        # Initialize VCOUNT to TOTAL_LINES-1 so the first tick wraps to 0
        # and renders line 0 correctly.
        self._write_io16(0x06, TOTAL_LINES - 1)

    # ------------------------------------------------------------------
    # Color helpers
    # ------------------------------------------------------------------

    @staticmethod
    def gba_to_rgb(color_16bit):
        """Convert a 15-bit GBA color (xBBBBBGGGGGRRRRR) to (R8, G8, B8)."""
        r = _5TO8[color_16bit & 0x1F]
        g = _5TO8[(color_16bit >> 5) & 0x1F]
        b = _5TO8[(color_16bit >> 10) & 0x1F]
        return (r, g, b)

    # ------------------------------------------------------------------
    # I/O register helpers
    # ------------------------------------------------------------------

    cdef unsigned int _read_io16(self, unsigned int offset):
        """Read a 16-bit I/O register. *offset* is relative to 0x0400_0000."""
        cdef uint8_t* regs = self.cmem.get_io()
        return regs[offset] | (regs[offset + 1] << 8)

    cdef void _write_io16(self, unsigned int offset, unsigned int value):
        cdef uint8_t* regs = self.cmem.get_io()
        regs[offset] = value & 0xFF
        regs[offset + 1] = (value >> 8) & 0xFF

    cdef unsigned int _read_io32(self, unsigned int offset):
        cdef uint8_t* regs = self.cmem.get_io()
        return (
            regs[offset]
            | (regs[offset + 1] << 8)
            | (regs[offset + 2] << 16)
            | (regs[offset + 3] << 24)
        )

    # ------------------------------------------------------------------
    # Tick — main entry point called by the emulator loop
    # ------------------------------------------------------------------

    cpdef bint tick(self, int cycles):
        """Advance the PPU by *cycles* CPU cycles.

        Returns ``True`` when a full frame has been completed (VBLANK start),
        signalling the emulator to push the framebuffer to the display.

        State machine:
          1. Accumulate cycles until H_DRAW_CYCLES (960) → enter H-blank
             - Set DISPSTAT H-blank flag, fire H-blank IRQ/DMA if enabled
          2. At SCANLINE_CYCLES (1232) → advance to next line
             - Clear H-blank flag, increment VCOUNT
             - If line < 160: render scanline (V-draw)
             - If line == 160: enter V-blank, fire VBlank IRQ/DMA, return True
             - If line > 160: remain in V-blank until line wraps at 228
        """
        cdef unsigned int dispstat, vcount, lyc
        self.cycle_counter += cycles

        # --- H-blank transition ----------------------------------------
        if not self._in_hblank and self.cycle_counter >= H_DRAW_CYCLES:
            self._in_hblank = True
            dispstat = self._read_io16(0x04)
            dispstat |= DISPSTAT_HBLANK_FLAG
            self._write_io16(0x04, dispstat)

            if dispstat & DISPSTAT_HBLANK_IRQ:
                self._request_irq(IRQ_HBLANK)

            # Only trigger H-blank DMA during visible scanlines (0-159)
            vcount = self._read_io16(0x06)
            if vcount < SCREEN_HEIGHT:
                self._trigger_dma(DMA_TRIGGER_HBLANK)

        # --- End-of-scanline transition --------------------------------
        if self.cycle_counter >= SCANLINE_CYCLES:
            self.cycle_counter -= SCANLINE_CYCLES
            self._in_hblank = False

            # Clear h-blank flag
            dispstat = self._read_io16(0x04)
            dispstat &= ~DISPSTAT_HBLANK_FLAG
            self._write_io16(0x04, dispstat)

            # Advance VCOUNT
            vcount = (self._read_io16(0x06) + 1) % TOTAL_LINES
            self._write_io16(0x06, vcount)

            # V-counter match check (LYC is bits 8-15 of DISPSTAT)
            dispstat = self._read_io16(0x04)
            lyc = (dispstat >> 8) & 0xFF
            if vcount == lyc:
                dispstat |= DISPSTAT_VCOUNTER_FLAG
                if dispstat & DISPSTAT_VCOUNTER_IRQ:
                    self._request_irq(IRQ_VCOUNT)
            else:
                dispstat &= ~DISPSTAT_VCOUNTER_FLAG

            if vcount < SCREEN_HEIGHT:
                # Visible line — clear vblank flag and render
                dispstat &= ~DISPSTAT_VBLANK_FLAG
                self._write_io16(0x04, dispstat)
                self.render_scanline(vcount)
            elif vcount == SCREEN_HEIGHT:
                # Entering V-blank
                dispstat |= DISPSTAT_VBLANK_FLAG
                self._write_io16(0x04, dispstat)
                if dispstat & DISPSTAT_VBLANK_IRQ:
                    self._request_irq(IRQ_VBLANK)
                self._trigger_dma(DMA_TRIGGER_VBLANK)
                return True  # frame complete
            else:
                # Inside V-blank — keep flag set
                if vcount >= TOTAL_LINES:
                    dispstat &= ~DISPSTAT_VBLANK_FLAG
                self._write_io16(0x04, dispstat)

        return False

    # ------------------------------------------------------------------
    # IRQ / DMA helpers
    # ------------------------------------------------------------------

    cdef void _request_irq(self, unsigned int irq_bit):
        """Set the corresponding bit in IF (0x04000202)."""
        self.cmem.c_request_interrupt(irq_bit)

    cdef void _trigger_dma(self, unsigned int timing):
        """Notify DMA controller of a timing event (hblank / vblank)."""
        if self.dma is not None and hasattr(self.dma, "check_and_run"):
            trigger_map = {1: "vblank", 2: "hblank"}
            trigger_str = trigger_map.get(timing)
            if trigger_str:
                self.dma.check_and_run(trigger_str)

    # ------------------------------------------------------------------
    # Windowing
    # ------------------------------------------------------------------

    cdef list _compute_window_flags(self, int line, unsigned int dispcnt):
        """Compute per-pixel window enable flags for the scanline.

        Returns None if no windowing is active (all layers visible everywhere).
        When active, returns a list[240] where each element is a 6-bit mask:
          Bit 0: BG0 visible   Bit 3: BG3 visible
          Bit 1: BG1 visible   Bit 4: OBJ visible
          Bit 2: BG2 visible   Bit 5: Color effects enabled

        Window priority (highest to lowest): WIN0 > WIN1 > OBJ_WIN > Outside.
        Each window region has its own enable mask (set via WININ/WINOUT regs).
        A pixel's flags are determined by the highest-priority window it falls in.

        Window coordinates can wrap: if X1 > X2, the window covers [X1,240) ∪ [0,X2).
        Same for vertical Y1 > Y2 wrapping.
        """
        cdef unsigned int win0_en = (dispcnt >> 13) & 1
        cdef unsigned int win1_en = (dispcnt >> 14) & 1
        cdef unsigned int obj_win_en = (dispcnt >> 15) & 1

        if not (win0_en or win1_en or obj_win_en):
            return None

        cdef unsigned int winin = self._read_io16(0x48)
        cdef unsigned int winout = self._read_io16(0x4A)
        cdef unsigned int win0_flags = winin & 0x3F
        cdef unsigned int win1_flags = (winin >> 8) & 0x3F
        cdef unsigned int outside_flags = winout & 0x3F

        cdef unsigned int win0h, win0v, win1h, win1v
        cdef unsigned int win0_x1, win0_x2, win0_y1, win0_y2
        cdef unsigned int win1_x1, win1_x2, win1_y1, win1_y2
        cdef bint in_win0_v = False, in_win1_v = False

        win0_x1 = 0
        win0_x2 = 0
        win1_x1 = 0
        win1_x2 = 0

        if win0_en:
            win0h = self._read_io16(0x40)
            win0v = self._read_io16(0x44)
            win0_x1 = (win0h >> 8) & 0xFF
            win0_x2 = win0h & 0xFF
            win0_y1 = (win0v >> 8) & 0xFF
            win0_y2 = win0v & 0xFF
            if win0_y1 <= win0_y2:
                in_win0_v = (line >= <int>win0_y1 and line < <int>win0_y2)
            else:
                in_win0_v = (line >= <int>win0_y1 or line < <int>win0_y2)

        if win1_en:
            win1h = self._read_io16(0x42)
            win1v = self._read_io16(0x46)
            win1_x1 = (win1h >> 8) & 0xFF
            win1_x2 = win1h & 0xFF
            win1_y1 = (win1v >> 8) & 0xFF
            win1_y2 = win1v & 0xFF
            if win1_y1 <= win1_y2:
                in_win1_v = (line >= <int>win1_y1 and line < <int>win1_y2)
            else:
                in_win1_v = (line >= <int>win1_y1 or line < <int>win1_y2)

        cdef list mask = []
        cdef unsigned int x, flags
        cdef bint in_h

        for x in range(SCREEN_WIDTH):
            flags = outside_flags

            if win1_en and in_win1_v:
                if win1_x1 <= win1_x2:
                    in_h = (x >= win1_x1 and x < win1_x2)
                else:
                    in_h = (x >= win1_x1 or x < win1_x2)
                if in_h:
                    flags = win1_flags

            if win0_en and in_win0_v:
                if win0_x1 <= win0_x2:
                    in_h = (x >= win0_x1 and x < win0_x2)
                else:
                    in_h = (x >= win0_x1 or x < win0_x2)
                if in_h:
                    flags = win0_flags

            mask.append(flags)

        return mask

    # ------------------------------------------------------------------
    # Rendering entry
    # ------------------------------------------------------------------

    cpdef void render_scanline(self, int line):
        """Render a single visible scanline into the framebuffer."""
        cdef unsigned int dispcnt, mode, forced_blank
        cdef int row_offset, i
        cdef bytearray fb
        cdef unsigned char* fb_ptr0

        dispcnt = self._read_io16(0x00)
        mode = dispcnt & 0x07
        forced_blank = (dispcnt >> 7) & 1

        fb = self.framebuffer
        row_offset = line * SCREEN_WIDTH * 3

        if forced_blank:
            # Forced blank — white scanline
            fb_ptr0 = <unsigned char*>fb
            for i in range(SCREEN_WIDTH * 3):
                fb_ptr0[row_offset + i] = 0xFF
            return

        if mode == 3:
            self._render_mode3(line, fb, row_offset)
        elif mode == 4:
            self._render_mode4(line, fb, row_offset, dispcnt)
        elif mode == 5:
            self._render_mode5(line, fb, row_offset, dispcnt)
        elif mode <= 2:
            self._render_tile_mode(line, fb, row_offset, dispcnt, mode)
        else:
            # Invalid mode — black
            fb[row_offset: row_offset + SCREEN_WIDTH * 3] = b"\x00" * (SCREEN_WIDTH * 3)

    # ------------------------------------------------------------------
    # Bitmap mode renderers
    # ------------------------------------------------------------------

    cdef void _render_mode3(self, int line, bytearray fb, int row_off):
        """Mode 3 — 240x160, 15-bit direct color."""
        cdef uint8_t* vram_ptr = self.cmem.get_vram()
        cdef unsigned char* fb_ptr = <unsigned char*>fb
        cdef unsigned int vram_row = line * SCREEN_WIDTH * 2
        cdef list lut = _5TO8
        cdef int idx = row_off
        cdef unsigned int x, addr, color
        for x in range(SCREEN_WIDTH):
            addr = vram_row + x * 2
            color = vram_ptr[addr] | (vram_ptr[addr + 1] << 8)
            fb_ptr[idx] = lut[color & 0x1F]
            fb_ptr[idx + 1] = lut[(color >> 5) & 0x1F]
            fb_ptr[idx + 2] = lut[(color >> 10) & 0x1F]
            idx += 3

    cdef void _render_mode4(self, int line, bytearray fb, int row_off, unsigned int dispcnt):
        """Mode 4 — 240x160, 8-bit indexed, double-buffered."""
        cdef uint8_t* vram_ptr = self.cmem.get_vram()
        cdef uint8_t* pal_ptr = self.cmem.get_palette()
        cdef unsigned char* fb_ptr = <unsigned char*>fb
        cdef unsigned int frame_base = 0xA000 if (dispcnt & 0x10) else 0
        cdef unsigned int vram_row = frame_base + line * 240
        cdef list lut = _5TO8
        cdef int idx = row_off
        cdef unsigned int x, pal_idx, pal_addr, color
        for x in range(240):
            pal_idx = vram_ptr[vram_row + x]
            pal_addr = pal_idx * 2
            color = pal_ptr[pal_addr] | (pal_ptr[pal_addr + 1] << 8)
            fb_ptr[idx] = lut[color & 0x1F]
            fb_ptr[idx + 1] = lut[(color >> 5) & 0x1F]
            fb_ptr[idx + 2] = lut[(color >> 10) & 0x1F]
            idx += 3

    cdef void _render_mode5(self, int line, bytearray fb, int row_off, unsigned int dispcnt):
        """Mode 5 — 160x128, 15-bit direct color, double-buffered."""
        cdef uint8_t* vram_ptr = self.cmem.get_vram()
        cdef unsigned char* fb_ptr = <unsigned char*>fb
        cdef unsigned int frame_base = 0xA000 if (dispcnt & 0x10) else 0
        cdef list lut = _5TO8
        cdef int idx = row_off
        cdef unsigned int x, addr, color, bg_color, r, g, b, vram_row
        cdef uint8_t* pal_ptr5
        if line >= 128:
            # Outside mode-5 area — backdrop
            pal_ptr5 = self.cmem.get_palette()
            bg_color = pal_ptr5[0] | (pal_ptr5[1] << 8)
            r = lut[bg_color & 0x1F]
            g = lut[(bg_color >> 5) & 0x1F]
            b = lut[(bg_color >> 10) & 0x1F]
            for x in range(SCREEN_WIDTH):
                fb_ptr[idx] = r
                fb_ptr[idx + 1] = g
                fb_ptr[idx + 2] = b
                idx += 3
            return

        vram_row = frame_base + line * 160 * 2
        for x in range(SCREEN_WIDTH):
            if x < 160:
                addr = vram_row + x * 2
                color = vram_ptr[addr] | (vram_ptr[addr + 1] << 8)
                fb_ptr[idx] = lut[color & 0x1F]
                fb_ptr[idx + 1] = lut[(color >> 5) & 0x1F]
                fb_ptr[idx + 2] = lut[(color >> 10) & 0x1F]
            else:
                fb_ptr[idx] = 0
                fb_ptr[idx + 1] = 0
                fb_ptr[idx + 2] = 0
            idx += 3

    # ------------------------------------------------------------------
    # Tile mode renderer (modes 0, 1, 2)
    # ------------------------------------------------------------------

    cdef void _render_tile_mode(
        self,
        int line,
        bytearray fb,
        int row_off,
        unsigned int dispcnt,
        unsigned int mode,
    ):
        """Render a tile-mode scanline with priority compositing."""
        cdef uint8_t* pal_ptr = self.cmem.get_palette()
        cdef list lut = _5TO8
        cdef unsigned int bd, bd_r, bd_g, bd_b
        cdef unsigned int bg, cnt, prio_val
        cdef int idx
        cdef unsigned int x

        # Backdrop color (BG palette entry 0)
        bd = pal_ptr[0] | (pal_ptr[1] << 8)
        bd_r = lut[bd & 0x1F]
        bd_g = lut[(bd >> 5) & 0x1F]
        bd_b = lut[(bd >> 10) & 0x1F]

        # Determine which BGs are enabled and their types
        bg_enabled = []
        for bg in range(4):
            if dispcnt & (1 << (8 + bg)):
                bg_enabled.append(bg)

        # Collect (priority, bg_num) and sort descending so that lower
        # priority number (= higher visual priority) paints last.
        bg_prio = []
        for bg in bg_enabled:
            cnt = self._read_io16(0x08 + bg * 2)
            prio_val = cnt & 0x03
            bg_prio.append((prio_val, bg))
        bg_prio.sort(key=lambda t: (t[0], t[1]), reverse=True)

        # Initialize scanline with backdrop
        cdef list scanline_r = [bd_r] * SCREEN_WIDTH
        cdef list scanline_g = [bd_g] * SCREEN_WIDTH
        cdef list scanline_b = [bd_b] * SCREEN_WIDTH
        cdef list scanline_prio = [4] * SCREEN_WIDTH

        # Initialize layer tracking for blending
        cdef list sl_layer = self._sl_layer
        cdef list sl2_r = self._sl2_r
        cdef list sl2_g = self._sl2_g
        cdef list sl2_b = self._sl2_b
        cdef list sl2_layer = self._sl2_layer
        for x in range(SCREEN_WIDTH):
            sl_layer[x] = 5  # backdrop
            sl2_r[x] = bd_r
            sl2_g[x] = bd_g
            sl2_b[x] = bd_b
            sl2_layer[x] = 5

        # Compute window flags
        cdef list win_flags = self._compute_window_flags(line, dispcnt)
        self._win_flags = win_flags

        # Render each BG (lowest priority first so higher priority overwrites)
        is_affine = {2: False, 3: False}
        if mode == 1:
            is_affine = {2: True}
        elif mode == 2:
            is_affine = {2: True, 3: True}

        for prio_val, bg in bg_prio:
            if bg in is_affine and is_affine.get(bg, False):
                self._render_affine_bg_line(
                    bg, line, prio_val, lut, scanline_r, scanline_g, scanline_b, scanline_prio
                )
            else:
                if mode == 2 and bg < 2:
                    continue
                self._render_regular_bg_line(
                    bg, line, prio_val, lut, scanline_r, scanline_g, scanline_b, scanline_prio
                )

        # Sprites
        if dispcnt & (1 << 12):
            self._render_sprites_line(line, lut, scanline_r, scanline_g, scanline_b, scanline_prio)

        # Apply color effects (blending / brightness)
        self._apply_color_effects(scanline_r, scanline_g, scanline_b)

        # Write composited scanline to framebuffer
        cdef unsigned char* fb_ptr = <unsigned char*>fb
        idx = row_off
        for x in range(SCREEN_WIDTH):
            fb_ptr[idx] = scanline_r[x]
            fb_ptr[idx + 1] = scanline_g[x]
            fb_ptr[idx + 2] = scanline_b[x]
            idx += 3

    # ------------------------------------------------------------------
    # Regular (non-affine) background line
    # ------------------------------------------------------------------

    cdef void _render_regular_bg_line(
        self,
        unsigned int bg,
        int line,
        unsigned int prio,
        list lut,
        list sr,
        list sg,
        list sb,
        list sp,
    ):
        cdef uint8_t* vram_ptr = self.cmem.get_vram()
        cdef uint8_t* pal_ptr = self.cmem.get_palette()
        cdef unsigned int cnt, tile_base, map_base, palette_mode, screen_size
        cdef unsigned int scr_w, scr_h, hofs, vofs
        cdef unsigned int y, sbb_y, tile_row, fine_y
        cdef unsigned int x, sx, sbb_x, tile_col, fine_x, sbb
        cdef unsigned int map_addr, entry, tile_num, h_flip, v_flip, pal_num
        cdef unsigned int px, py, color_idx, pal_addr, c

        cnt = self._read_io16(0x08 + bg * 2)

        tile_base = ((cnt >> 2) & 0x03) * 0x4000
        map_base = ((cnt >> 8) & 0x1F) * 0x800
        palette_mode = (cnt >> 7) & 1
        screen_size = (cnt >> 14) & 0x03
        scr_w = _REG_BG_SIZES[screen_size][0]
        scr_h = _REG_BG_SIZES[screen_size][1]

        hofs = self._read_io16(0x10 + bg * 4) & 0x1FF
        vofs = self._read_io16(0x12 + bg * 4) & 0x1FF

        y = (line + vofs) % scr_h

        sbb_y = y // 256
        tile_row = (y % 256) // 8
        fine_y = y & 7

        for x in range(SCREEN_WIDTH):
            sx = (x + hofs) % scr_w
            sbb_x = sx // 256
            tile_col = (sx % 256) // 8
            fine_x = sx & 7

            # Compute screen block index
            if screen_size == 0:
                sbb = 0
            elif screen_size == 1:
                sbb = sbb_x
            elif screen_size == 2:
                sbb = sbb_y
            else:
                sbb = sbb_x + sbb_y * 2

            map_addr = map_base + sbb * 0x800 + tile_row * 64 + tile_col * 2
            entry = vram_ptr[map_addr] | (vram_ptr[map_addr + 1] << 8)

            tile_num = entry & 0x3FF
            h_flip = (entry >> 10) & 1
            v_flip = (entry >> 11) & 1
            pal_num = (entry >> 12) & 0x0F

            px = (7 - fine_x) if h_flip else fine_x
            py = (7 - fine_y) if v_flip else fine_y

            color_idx = _read_tile_pixel_c(
                vram_ptr, VRAM_SIZE, tile_base, tile_num, px, py, palette_mode, pal_num
            )

            if color_idx == 0:
                continue  # transparent

            # Window check: skip pixel if BG not visible in this window region
            wf = self._win_flags
            if wf is not None and not ((<unsigned int>wf[x] >> bg) & 1):
                continue

            pal_addr = color_idx * 2
            if palette_mode == 0:
                pal_addr = (pal_num * 16 + color_idx) * 2

            c = pal_ptr[pal_addr] | (pal_ptr[pal_addr + 1] << 8)

            # Push current top to second layer for blending
            self._sl2_r[x] = sr[x]
            self._sl2_g[x] = sg[x]
            self._sl2_b[x] = sb[x]
            self._sl2_layer[x] = self._sl_layer[x]

            sr[x] = lut[c & 0x1F]
            sg[x] = lut[(c >> 5) & 0x1F]
            sb[x] = lut[(c >> 10) & 0x1F]
            sp[x] = prio
            self._sl_layer[x] = bg

    # ------------------------------------------------------------------
    # Affine background line (simplified — scrolling only, no rotation)
    # ------------------------------------------------------------------

    cdef void _render_affine_bg_line(
        self,
        unsigned int bg,
        int line,
        unsigned int prio,
        list lut,
        list sr,
        list sg,
        list sb,
        list sp,
    ):
        cdef uint8_t* vram_ptr = self.cmem.get_vram()
        cdef uint8_t* pal_ptr = self.cmem.get_palette()
        cdef unsigned int cnt, tile_base, map_base, screen_size, scr_px
        cdef unsigned int tiles_per_row, overflow_wrap, aff_offset
        cdef int pa, pb, pc, pd, ref_x, ref_y, start_x, start_y
        cdef int tex_x, tex_y
        cdef unsigned int x, tile_col, tile_row, fine_x, fine_y
        cdef unsigned int map_addr, tile_num, pixel_addr, color_idx
        cdef unsigned int pal_addr, c
        cdef unsigned int vram_len = VRAM_SIZE

        cnt = self._read_io16(0x08 + bg * 2)

        tile_base = ((cnt >> 2) & 0x03) * 0x4000
        map_base = ((cnt >> 8) & 0x1F) * 0x800
        screen_size = (cnt >> 14) & 0x03
        scr_px = _AFF_BG_SIZES[screen_size]
        tiles_per_row = scr_px // 8
        overflow_wrap = (cnt >> 13) & 1

        # Affine parameters
        aff_offset = 0x20 if bg == 2 else 0x30
        pa = _to_signed16(self._read_io16(aff_offset))
        pb = _to_signed16(self._read_io16(aff_offset + 0x02))
        pc = _to_signed16(self._read_io16(aff_offset + 0x04))
        pd = _to_signed16(self._read_io16(aff_offset + 0x06))
        ref_x = _to_signed28(self._read_io32(aff_offset + 0x08))
        ref_y = _to_signed28(self._read_io32(aff_offset + 0x0C))

        start_x = ref_x + pb * line
        start_y = ref_y + pd * line

        for x in range(SCREEN_WIDTH):
            tex_x = (start_x + pa * x) >> 8
            tex_y = (start_y + pc * x) >> 8

            if overflow_wrap:
                tex_x = tex_x % <int>scr_px
                tex_y = tex_y % <int>scr_px
            else:
                if tex_x < 0 or tex_x >= <int>scr_px or tex_y < 0 or tex_y >= <int>scr_px:
                    continue

            tile_col = <unsigned int>tex_x // 8
            tile_row = <unsigned int>tex_y // 8
            fine_x = <unsigned int>tex_x & 7
            fine_y = <unsigned int>tex_y & 7

            # Affine maps are 8-bit entries (tile number only)
            map_addr = map_base + tile_row * tiles_per_row + tile_col
            if map_addr >= vram_len:
                continue
            tile_num = vram_ptr[map_addr]

            # Affine BGs are always 8bpp
            pixel_addr = tile_base + tile_num * 64 + fine_y * 8 + fine_x
            if pixel_addr >= vram_len:
                continue
            color_idx = vram_ptr[pixel_addr]

            if color_idx == 0:
                continue

            # Window check
            wf = self._win_flags
            if wf is not None and not ((<unsigned int>wf[x] >> bg) & 1):
                continue

            pal_addr = color_idx * 2
            c = pal_ptr[pal_addr] | (pal_ptr[pal_addr + 1] << 8)

            # Push current top to second layer for blending
            self._sl2_r[x] = sr[x]
            self._sl2_g[x] = sg[x]
            self._sl2_b[x] = sb[x]
            self._sl2_layer[x] = self._sl_layer[x]

            sr[x] = lut[c & 0x1F]
            sg[x] = lut[(c >> 5) & 0x1F]
            sb[x] = lut[(c >> 10) & 0x1F]
            sp[x] = prio
            self._sl_layer[x] = bg

    # ------------------------------------------------------------------
    # Sprite rendering
    # ------------------------------------------------------------------

    cdef void _render_sprites_line(
        self,
        int line,
        list lut,
        list sr,
        list sg,
        list sb,
        list sp,
    ):
        """Render all visible sprites for the given scanline."""
        cdef uint8_t* oam_ptr = self.cmem.get_oam()
        cdef uint8_t* vram_ptr = self.cmem.get_vram()
        cdef unsigned int dispcnt = self._read_io16(0x00)
        cdef unsigned int obj_mapping_1d = (dispcnt >> 6) & 1

        cdef int obj
        cdef unsigned int base, attr0, attr1, attr2
        cdef unsigned int obj_mode, shape, size_bits, obj_w, obj_h
        cdef unsigned int bound_w, bound_h
        cdef int obj_x, obj_y, local_y
        cdef unsigned int sprite_prio, palette_mode, pal_num, tile_num
        cdef unsigned int h_flip, v_flip, is_affine_flag, double_size
        cdef unsigned int rot_param
        cdef int pa, pb, pc_val, pd
        cdef int half_w, half_h, iy, ix
        cdef int screen_x, px
        cdef int tex_x, tex_y, sprite_x, sprite_y
        cdef int cidx

        for obj in range(127, -1, -1):
            base = <unsigned int>obj * 8
            attr0 = oam_ptr[base] | (oam_ptr[base + 1] << 8)
            attr1 = oam_ptr[base + 2] | (oam_ptr[base + 3] << 8)
            attr2 = oam_ptr[base + 4] | (oam_ptr[base + 5] << 8)

            obj_mode = (attr0 >> 10) & 0x03
            if obj_mode == 2:
                continue

            is_affine_flag = (attr0 >> 8) & 1
            double_size = ((attr0 >> 9) & 1) if is_affine_flag else 0

            shape = (attr0 >> 14) & 0x03
            size_bits = (attr1 >> 14) & 0x03
            dims = _SPRITE_SIZES.get((shape, size_bits))
            if dims is None:
                continue
            obj_w = dims[0]
            obj_h = dims[1]

            bound_w = obj_w * 2 if double_size else obj_w
            bound_h = obj_h * 2 if double_size else obj_h

            obj_y = attr0 & 0xFF
            if obj_y >= 160 and obj_y + <int>bound_h > 256:
                obj_y -= 256

            if line < obj_y or line >= obj_y + <int>bound_h:
                continue

            obj_x = attr1 & 0x1FF
            if obj_x >= 240 and obj_x + <int>bound_w > 512:
                obj_x -= 512

            sprite_prio = (attr2 >> 10) & 0x03
            palette_mode = (attr0 >> 13) & 1
            pal_num = (attr2 >> 12) & 0x0F
            tile_num = attr2 & 0x3FF

            h_flip = 0
            v_flip = 0
            if not is_affine_flag:
                h_flip = (attr1 >> 12) & 1
                v_flip = (attr1 >> 13) & 1

            local_y = line - obj_y

            if is_affine_flag:
                rot_param = (attr1 >> 9) & 0x1F
                pa = _oam_affine_param_c(oam_ptr, rot_param, 0)
                pb = _oam_affine_param_c(oam_ptr, rot_param, 1)
                pc_val = _oam_affine_param_c(oam_ptr, rot_param, 2)
                pd = _oam_affine_param_c(oam_ptr, rot_param, 3)

                half_w = <int>bound_w // 2
                half_h = <int>bound_h // 2
                iy = local_y - half_h

                for screen_x in range(<int>bound_w):
                    px = obj_x + screen_x
                    if px < 0 or px >= <int>SCREEN_WIDTH:
                        continue

                    ix = screen_x - half_w
                    tex_x = ((pa * ix + pb * iy) >> 8) + (<int>obj_w // 2)
                    tex_y = ((pc_val * ix + pd * iy) >> 8) + (<int>obj_h // 2)

                    if tex_x < 0 or tex_x >= <int>obj_w or tex_y < 0 or tex_y >= <int>obj_h:
                        continue

                    cidx = self._sprite_tile_pixel(
                        vram_ptr, tile_num, tex_x, tex_y, obj_w, palette_mode, obj_mapping_1d
                    )
                    if cidx == 0:
                        continue

                    self._write_sprite_pixel(
                        px, sprite_prio, cidx, palette_mode, pal_num,
                        lut, sr, sg, sb, sp,
                    )
            else:
                sprite_y = local_y
                if v_flip:
                    sprite_y = <int>obj_h - 1 - sprite_y

                for screen_x in range(<int>obj_w):
                    px = obj_x + screen_x
                    if px < 0 or px >= <int>SCREEN_WIDTH:
                        continue

                    sprite_x = screen_x
                    if h_flip:
                        sprite_x = <int>obj_w - 1 - sprite_x

                    cidx = self._sprite_tile_pixel(
                        vram_ptr, tile_num, sprite_x, sprite_y, obj_w, palette_mode, obj_mapping_1d
                    )
                    if cidx == 0:
                        continue

                    self._write_sprite_pixel(
                        px, sprite_prio, cidx, palette_mode, pal_num,
                        lut, sr, sg, sb, sp,
                    )

    cdef void _write_sprite_pixel(
        self,
        int x,
        unsigned int prio,
        unsigned int cidx,
        unsigned int palette_mode,
        unsigned int pal_num,
        list lut,
        list sr,
        list sg,
        list sb,
        list sp,
    ):
        """Composite a sprite pixel if it has higher (lower-numbered) priority."""
        cdef unsigned int pal_addr, c
        cdef uint8_t* pal_ptr = self.cmem.get_palette()
        if prio > <unsigned int>sp[x]:
            return

        # Window check for OBJ (bit 4)
        wf = self._win_flags
        if wf is not None and not ((<unsigned int>wf[x] >> 4) & 1):
            return

        if palette_mode == 0:
            pal_addr = 0x200 + (pal_num * 16 + cidx) * 2
        else:
            pal_addr = 0x200 + cidx * 2

        c = pal_ptr[pal_addr] | (pal_ptr[pal_addr + 1] << 8)

        # Push current top to second layer for blending
        self._sl2_r[x] = sr[x]
        self._sl2_g[x] = sg[x]
        self._sl2_b[x] = sb[x]
        self._sl2_layer[x] = self._sl_layer[x]

        sr[x] = lut[c & 0x1F]
        sg[x] = lut[(c >> 5) & 0x1F]
        sb[x] = lut[(c >> 10) & 0x1F]
        sp[x] = prio
        self._sl_layer[x] = 4  # OBJ

    cdef int _sprite_tile_pixel(
        self,
        uint8_t* vram_ptr,
        unsigned int base_tile,
        int sprite_x,
        int sprite_y,
        unsigned int sprite_w,
        unsigned int palette_mode,
        unsigned int mapping_1d,
    ):
        """Return palette index for a pixel within a sprite.

        OBJ tile data lives at VRAM 0x10000-0x17FFF.  The tile layout depends
        on the mapping mode (DISPCNT bit 6):
          - 1D mapping: tiles are sequential in memory (tile_num advances by
            sprite_width/8 per row for 4bpp, or *2 for 8bpp)
          - 2D mapping: tiles are laid out in a 32-wide grid (like a charblock)
        """
        cdef unsigned int tile_col, tile_row, fine_x, fine_y
        cdef unsigned int tile_num, tile_addr, byte_addr, byte_val
        cdef unsigned int vram_len = VRAM_SIZE

        tile_col = <unsigned int>sprite_x // 8
        tile_row = <unsigned int>sprite_y // 8
        fine_x = <unsigned int>sprite_x & 7
        fine_y = <unsigned int>sprite_y & 7

        if palette_mode == 0:  # 4bpp
            if mapping_1d:
                tile_num = base_tile + tile_row * (sprite_w // 8) + tile_col
            else:
                tile_num = base_tile + tile_row * 32 + tile_col

            tile_addr = 0x10000 + tile_num * 32
            byte_addr = tile_addr + fine_y * 4 + fine_x // 2
            if byte_addr >= vram_len:
                return 0
            byte_val = vram_ptr[byte_addr]
            return (byte_val >> 4) & 0x0F if (fine_x & 1) else byte_val & 0x0F
        else:  # 8bpp
            if mapping_1d:
                tile_num = base_tile + tile_row * (sprite_w // 8) * 2 + tile_col * 2
            else:
                tile_num = base_tile + tile_row * 32 + tile_col * 2

            tile_addr = 0x10000 + tile_num * 32
            byte_addr = tile_addr + fine_y * 8 + fine_x
            if byte_addr >= vram_len:
                return 0
            return vram_ptr[byte_addr]

    # ------------------------------------------------------------------
    # Color effects (blending / brightness)
    # ------------------------------------------------------------------

    cdef void _apply_color_effects(self, list sr, list sg, list sb):
        """Apply color effects (alpha blend, brighten, darken) to the scanline.

        BLDCNT (0x050) controls which effect is active and which layers participate:
          - Effect 0: None
          - Effect 1: Alpha blend — mix top (1st target) and bottom (2nd target)
            using EVA/EVB coefficients from BLDALPHA (0x052).  Formula:
            result = min(255, top*EVA/16 + bottom*EVB/16)
          - Effect 2: Brightness increase — blend toward white using EVY from
            BLDY (0x054).  Formula: result = color + (255 - color) * EVY/16
          - Effect 3: Brightness decrease — blend toward black.
            Formula: result = color - color * EVY/16

        Windowing interaction: color effects are only applied where the window
        flags allow it (bit 5 of the per-pixel window mask must be set).
        """
        cdef unsigned int bldcnt = self._read_io16(0x50)
        cdef unsigned int effect = (bldcnt >> 6) & 3
        if effect == 0:
            return

        cdef unsigned int first_targets = bldcnt & 0x3F
        cdef unsigned int second_targets = (bldcnt >> 8) & 0x3F
        cdef unsigned int bldalpha, evy_raw
        cdef int eva, evb, evy
        cdef unsigned int x, top_layer, bot_layer
        cdef int r, g, b
        cdef list sl_layer = self._sl_layer
        cdef list sl2_r = self._sl2_r
        cdef list sl2_g = self._sl2_g
        cdef list sl2_b = self._sl2_b
        cdef list sl2_layer = self._sl2_layer
        cdef object wf = self._win_flags

        if effect == 1:
            # Alpha blend between first and second target layers
            bldalpha = self._read_io16(0x52)
            eva = bldalpha & 0x1F
            if eva > 16:
                eva = 16
            evb = (bldalpha >> 8) & 0x1F
            if evb > 16:
                evb = 16
            for x in range(SCREEN_WIDTH):
                if wf is not None and not ((<unsigned int>wf[x] >> 5) & 1):
                    continue
                top_layer = <unsigned int>sl_layer[x]
                if not ((first_targets >> top_layer) & 1):
                    continue
                bot_layer = <unsigned int>sl2_layer[x]
                if not ((second_targets >> bot_layer) & 1):
                    continue
                r = (<int>sr[x] * eva + <int>sl2_r[x] * evb) >> 4
                g = (<int>sg[x] * eva + <int>sl2_g[x] * evb) >> 4
                b = (<int>sb[x] * eva + <int>sl2_b[x] * evb) >> 4
                sr[x] = r if r < 256 else 255
                sg[x] = g if g < 256 else 255
                sb[x] = b if b < 256 else 255

        elif effect == 2:
            # Brighten (increase toward white)
            evy_raw = self._read_io16(0x54) & 0x1F
            evy = <int>evy_raw if evy_raw <= 16 else 16
            for x in range(SCREEN_WIDTH):
                if wf is not None and not ((<unsigned int>wf[x] >> 5) & 1):
                    continue
                top_layer = <unsigned int>sl_layer[x]
                if not ((first_targets >> top_layer) & 1):
                    continue
                r = <int>sr[x]
                g = <int>sg[x]
                b = <int>sb[x]
                sr[x] = r + ((255 - r) * evy >> 4)
                sg[x] = g + ((255 - g) * evy >> 4)
                sb[x] = b + ((255 - b) * evy >> 4)

        elif effect == 3:
            # Darken (decrease toward black)
            evy_raw = self._read_io16(0x54) & 0x1F
            evy = <int>evy_raw if evy_raw <= 16 else 16
            for x in range(SCREEN_WIDTH):
                if wf is not None and not ((<unsigned int>wf[x] >> 5) & 1):
                    continue
                top_layer = <unsigned int>sl_layer[x]
                if not ((first_targets >> top_layer) & 1):
                    continue
                r = <int>sr[x]
                g = <int>sg[x]
                b = <int>sb[x]
                sr[x] = r - (r * evy >> 4)
                sg[x] = g - (g * evy >> 4)
                sb[x] = b - (b * evy >> 4)

    # ------------------------------------------------------------------
    # Tile data reading helpers (public API)
    # ------------------------------------------------------------------

    def read_tile_pixel(
        self, int tile_base, int tile_num, int x, int y,
        int palette_mode, int palette_num,
    ):
        """Public API — read a tile pixel through the memory bus."""
        return _read_tile_pixel_c(
            self.cmem.get_vram(), VRAM_SIZE, tile_base, tile_num, x, y, palette_mode, palette_num
        )

    def get_bg_pixel(self, int bg_num, int screen_x, int screen_y):
        """Return the palette colour index for a BG at the given screen coords.

        Returns ``None`` if the pixel is transparent (index 0).
        """
        cdef uint8_t* vram_ptr = self.cmem.get_vram()
        cdef unsigned int cnt, tile_base, map_base, palette_mode, screen_size
        cdef unsigned int scr_w, scr_h, hofs, vofs
        cdef unsigned int sx, sy, sbb_x, sbb_y, tile_col, tile_row
        cdef unsigned int fine_x, fine_y, sbb, map_addr, entry
        cdef unsigned int tile_num, h_flip, v_flip, pal_num, px, py, idx

        cnt = self._read_io16(0x08 + bg_num * 2)
        tile_base = ((cnt >> 2) & 0x03) * 0x4000
        map_base = ((cnt >> 8) & 0x1F) * 0x800
        palette_mode = (cnt >> 7) & 1
        screen_size = (cnt >> 14) & 0x03
        scr_w = _REG_BG_SIZES[screen_size][0]
        scr_h = _REG_BG_SIZES[screen_size][1]

        hofs = self._read_io16(0x10 + bg_num * 4) & 0x1FF
        vofs = self._read_io16(0x12 + bg_num * 4) & 0x1FF

        sx = (screen_x + hofs) % scr_w
        sy = (screen_y + vofs) % scr_h

        sbb_x = sx // 256
        sbb_y = sy // 256
        tile_col = (sx % 256) // 8
        tile_row = (sy % 256) // 8
        fine_x = sx & 7
        fine_y = sy & 7

        if screen_size == 0:
            sbb = 0
        elif screen_size == 1:
            sbb = sbb_x
        elif screen_size == 2:
            sbb = sbb_y
        else:
            sbb = sbb_x + sbb_y * 2

        map_addr = map_base + sbb * 0x800 + tile_row * 64 + tile_col * 2
        entry = vram_ptr[map_addr] | (vram_ptr[map_addr + 1] << 8)

        tile_num = entry & 0x3FF
        h_flip = (entry >> 10) & 1
        v_flip = (entry >> 11) & 1
        pal_num = (entry >> 12) & 0x0F

        px = (7 - fine_x) if h_flip else fine_x
        py = (7 - fine_y) if v_flip else fine_y

        idx = _read_tile_pixel_c(vram_ptr, VRAM_SIZE, tile_base, tile_num, px, py, palette_mode, pal_num)
        return None if idx == 0 else idx
