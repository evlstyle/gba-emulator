"""GBA PPU (Pixel Processing Unit) — scanline-based graphics renderer.

Renders 240x160 visible pixels at ~60 fps. Supports tile modes (0-2),
bitmap modes (3-5), sprites, and priority compositing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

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
)

if TYPE_CHECKING:
    pass

# ---------------------------------------------------------------------------
# Sprite size lookup: (shape, size) -> (width, height)
# ---------------------------------------------------------------------------
_SPRITE_SIZES: dict[tuple[int, int], tuple[int, int]] = {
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
_REG_BG_SIZES: list[tuple[int, int]] = [
    (256, 256),
    (512, 256),
    (256, 512),
    (512, 512),
]

# Affine BG screen sizes (in pixels)
_AFF_BG_SIZES: list[int] = [128, 256, 512, 1024]

# Pre-computed 5-bit → 8-bit LUT
_5TO8: list[int] = [(c << 3) | (c >> 2) for c in range(32)]


class PPU:
    """Scanline-based Pixel Processing Unit for the GBA."""

    __slots__ = (
        "framebuffer",
        "cycle_counter",
        "memory",
        "io",
        "dma",
        "_in_hblank",
        "_line_buffers",
        "_sprite_buffer",
        "_sprite_priority",
    )

    def __init__(self, memory: object, io: object) -> None:
        self.memory = memory
        self.io = io

        # 240*160 pixels, 3 bytes each (R, G, B)
        self.framebuffer: bytearray = bytearray(SCREEN_WIDTH * SCREEN_HEIGHT * 3)

        self.cycle_counter: int = 0
        self._in_hblank: bool = False

        # DMA controller reference (set by Emulator after construction)
        self.dma: object = None

        # Per-scanline working buffers — reused every line to avoid allocation.
        # _line_buffers[bg] stores (color_index, priority) or None per pixel.
        # We use simple lists for speed.
        self._sprite_buffer: list[int] = [0] * SCREEN_WIDTH
        self._sprite_priority: list[int] = [4] * SCREEN_WIDTH

        # Initialize VCOUNT to TOTAL_LINES-1 so the first tick wraps to 0
        # and renders line 0 correctly.
        self._write_io16(0x06, TOTAL_LINES - 1)

    # ------------------------------------------------------------------
    # Color helpers
    # ------------------------------------------------------------------

    @staticmethod
    def gba_to_rgb(color_16bit: int) -> tuple[int, int, int]:
        """Convert a 15-bit GBA color (xBBBBBGGGGGRRRRR) to (R8, G8, B8)."""
        r = _5TO8[color_16bit & 0x1F]
        g = _5TO8[(color_16bit >> 5) & 0x1F]
        b = _5TO8[(color_16bit >> 10) & 0x1F]
        return (r, g, b)

    # ------------------------------------------------------------------
    # I/O register helpers (thin wrappers to stay readable)
    # ------------------------------------------------------------------

    def _read_io16(self, offset: int) -> int:
        """Read a 16-bit I/O register. *offset* is relative to 0x0400_0000."""
        regs: bytearray = self.io.data  # type: ignore[attr-defined]
        return regs[offset] | (regs[offset + 1] << 8)

    def _write_io16(self, offset: int, value: int) -> None:
        regs: bytearray = self.io.data  # type: ignore[attr-defined]
        regs[offset] = value & 0xFF
        regs[offset + 1] = (value >> 8) & 0xFF

    def _read_io32(self, offset: int) -> int:
        regs: bytearray = self.io.data  # type: ignore[attr-defined]
        return (
            regs[offset]
            | (regs[offset + 1] << 8)
            | (regs[offset + 2] << 16)
            | (regs[offset + 3] << 24)
        )

    # ------------------------------------------------------------------
    # Tick — main entry point called by the emulator loop
    # ------------------------------------------------------------------

    def tick(self, cycles: int) -> bool:
        """Advance the PPU by *cycles* CPU cycles.

        Returns ``True`` when a full frame has been completed (VBLANK start),
        signalling the emulator to push the framebuffer to the display.
        """
        self.cycle_counter += cycles

        # --- H-blank transition ----------------------------------------
        if not self._in_hblank and self.cycle_counter >= H_DRAW_CYCLES:
            self._in_hblank = True
            dispstat = self._read_io16(0x04)
            dispstat |= DISPSTAT_HBLANK_FLAG
            self._write_io16(0x04, dispstat)

            if dispstat & DISPSTAT_HBLANK_IRQ:
                self._request_irq(IRQ_HBLANK)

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

    def _request_irq(self, irq_bit: int) -> None:
        """Set the corresponding bit in IF (0x04000202)."""
        offset = 0x202  # IF offset relative to IO base
        current = self._read_io16(offset)
        self._write_io16(offset, current | irq_bit)

    def _trigger_dma(self, timing: int) -> None:
        """Notify DMA controller of a timing event (hblank / vblank)."""
        if self.dma is not None and hasattr(self.dma, "check_and_run"):
            trigger_map = {1: "vblank", 2: "hblank"}
            trigger_str = trigger_map.get(timing)
            if trigger_str:
                self.dma.check_and_run(trigger_str)

    # ------------------------------------------------------------------
    # Rendering entry
    # ------------------------------------------------------------------

    def render_scanline(self, line: int) -> None:
        """Render a single visible scanline into the framebuffer."""
        dispcnt = self._read_io16(0x00)
        mode = dispcnt & 0x07
        forced_blank = (dispcnt >> 7) & 1

        fb = self.framebuffer
        row_offset = line * SCREEN_WIDTH * 3

        if forced_blank:
            # Forced blank — white scanline
            for i in range(SCREEN_WIDTH * 3):
                fb[row_offset + i] = 0xFF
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

    def _render_mode3(self, line: int, fb: bytearray, row_off: int) -> None:
        """Mode 3 — 240x160, 15-bit direct color."""
        vram: bytearray = self.memory.vram  # type: ignore[attr-defined]
        vram_row = line * SCREEN_WIDTH * 2
        lut = _5TO8
        idx = row_off
        for x in range(SCREEN_WIDTH):
            addr = vram_row + x * 2
            color = vram[addr] | (vram[addr + 1] << 8)
            fb[idx] = lut[color & 0x1F]
            fb[idx + 1] = lut[(color >> 5) & 0x1F]
            fb[idx + 2] = lut[(color >> 10) & 0x1F]
            idx += 3

    def _render_mode4(
        self, line: int, fb: bytearray, row_off: int, dispcnt: int
    ) -> None:
        """Mode 4 — 240x160, 8-bit indexed, double-buffered."""
        vram: bytearray = self.memory.vram  # type: ignore[attr-defined]
        palette: bytearray = self.memory.palette  # type: ignore[attr-defined]
        frame_base = 0xA000 if (dispcnt & 0x10) else 0
        vram_row = frame_base + line * SCREEN_WIDTH
        lut = _5TO8
        idx = row_off
        for x in range(SCREEN_WIDTH):
            pal_idx = vram[vram_row + x]
            pal_addr = pal_idx * 2
            color = palette[pal_addr] | (palette[pal_addr + 1] << 8)
            fb[idx] = lut[color & 0x1F]
            fb[idx + 1] = lut[(color >> 5) & 0x1F]
            fb[idx + 2] = lut[(color >> 10) & 0x1F]
            idx += 3

    def _render_mode5(
        self, line: int, fb: bytearray, row_off: int, dispcnt: int
    ) -> None:
        """Mode 5 — 160x128, 15-bit direct color, double-buffered."""
        vram: bytearray = self.memory.vram  # type: ignore[attr-defined]
        frame_base = 0xA000 if (dispcnt & 0x10) else 0
        lut = _5TO8
        idx = row_off
        if line >= 128:
            # Outside mode-5 area — backdrop
            palette: bytearray = self.memory.palette  # type: ignore[attr-defined]
            bg_color = palette[0] | (palette[1] << 8)
            r, g, b = lut[bg_color & 0x1F], lut[(bg_color >> 5) & 0x1F], lut[(bg_color >> 10) & 0x1F]
            for x in range(SCREEN_WIDTH):
                fb[idx] = r
                fb[idx + 1] = g
                fb[idx + 2] = b
                idx += 3
            return

        vram_row = frame_base + line * 160 * 2
        for x in range(SCREEN_WIDTH):
            if x < 160:
                addr = vram_row + x * 2
                color = vram[addr] | (vram[addr + 1] << 8)
                fb[idx] = lut[color & 0x1F]
                fb[idx + 1] = lut[(color >> 5) & 0x1F]
                fb[idx + 2] = lut[(color >> 10) & 0x1F]
            else:
                fb[idx] = 0
                fb[idx + 1] = 0
                fb[idx + 2] = 0
            idx += 3

    # ------------------------------------------------------------------
    # Tile mode renderer (modes 0, 1, 2)
    # ------------------------------------------------------------------

    def _render_tile_mode(
        self,
        line: int,
        fb: bytearray,
        row_off: int,
        dispcnt: int,
        mode: int,
    ) -> None:
        """Render a tile-mode scanline with priority compositing."""
        palette: bytearray = self.memory.palette  # type: ignore[attr-defined]
        lut = _5TO8

        # Backdrop color (BG palette entry 0)
        bd = palette[0] | (palette[1] << 8)
        bd_r, bd_g, bd_b = lut[bd & 0x1F], lut[(bd >> 5) & 0x1F], lut[(bd >> 10) & 0x1F]

        # Composite buffer: each pixel stores (rgb_tuple, priority).
        # We render highest-priority last (lowest number = highest priority)
        # so we iterate from lowest priority to highest, overwriting.

        # Determine which BGs are enabled and their types
        # mode 0: BG0-3 regular
        # mode 1: BG0-1 regular, BG2 affine
        # mode 2: BG2-3 affine
        bg_enabled: list[int] = []
        for bg in range(4):
            if dispcnt & (1 << (8 + bg)):
                bg_enabled.append(bg)

        # Collect (priority, bg_num) and sort descending so that lower
        # priority number (= higher visual priority) paints last.
        bg_prio: list[tuple[int, int]] = []
        for bg in bg_enabled:
            cnt = self._read_io16(0x08 + bg * 2)
            prio = cnt & 0x03
            bg_prio.append((prio, bg))
        # Sort descending by priority, then descending by bg number (higher bg paints first)
        bg_prio.sort(key=lambda t: (t[0], t[1]), reverse=True)

        # Initialize scanline with backdrop
        scanline_r = [bd_r] * SCREEN_WIDTH
        scanline_g = [bd_g] * SCREEN_WIDTH
        scanline_b = [bd_b] * SCREEN_WIDTH
        scanline_prio = [4] * SCREEN_WIDTH  # 4 = backdrop (lowest)

        # Render each BG (lowest priority first so higher priority overwrites)
        is_affine = {2: False, 3: False}
        if mode == 1:
            is_affine = {2: True}
        elif mode == 2:
            is_affine = {2: True, 3: True}

        for prio, bg in bg_prio:
            if bg in is_affine and is_affine.get(bg, False):
                self._render_affine_bg_line(
                    bg, line, prio, palette, lut, scanline_r, scanline_g, scanline_b, scanline_prio
                )
            else:
                # Regular bg — modes 0,1 for BG0/1; mode 0 for BG2/3
                if mode == 2 and bg < 2:
                    continue  # mode 2 has no regular BGs 0/1
                self._render_regular_bg_line(
                    bg, line, prio, palette, lut, scanline_r, scanline_g, scanline_b, scanline_prio
                )

        # Sprites
        if dispcnt & (1 << 12):
            self._render_sprites_line(line, palette, lut, scanline_r, scanline_g, scanline_b, scanline_prio)

        # Write composited scanline to framebuffer
        idx = row_off
        for x in range(SCREEN_WIDTH):
            fb[idx] = scanline_r[x]
            fb[idx + 1] = scanline_g[x]
            fb[idx + 2] = scanline_b[x]
            idx += 3

    # ------------------------------------------------------------------
    # Regular (non-affine) background line
    # ------------------------------------------------------------------

    def _render_regular_bg_line(
        self,
        bg: int,
        line: int,
        prio: int,
        palette: bytearray,
        lut: list[int],
        sr: list[int],
        sg: list[int],
        sb: list[int],
        sp: list[int],
    ) -> None:
        vram: bytearray = self.memory.vram  # type: ignore[attr-defined]
        cnt = self._read_io16(0x08 + bg * 2)

        tile_base = ((cnt >> 2) & 0x03) * 0x4000
        map_base = ((cnt >> 8) & 0x1F) * 0x800
        palette_mode = (cnt >> 7) & 1  # 0 = 4bpp, 1 = 8bpp
        screen_size = (cnt >> 14) & 0x03
        scr_w, scr_h = _REG_BG_SIZES[screen_size]

        hofs = self._read_io16(0x10 + bg * 4) & 0x1FF
        vofs = self._read_io16(0x12 + bg * 4) & 0x1FF

        y = (line + vofs) % scr_h

        # Which 256-pixel-wide screen block row?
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
            else:  # 3
                sbb = sbb_x + sbb_y * 2

            map_addr = map_base + sbb * 0x800 + tile_row * 64 + tile_col * 2
            entry = vram[map_addr] | (vram[map_addr + 1] << 8)

            tile_num = entry & 0x3FF
            h_flip = (entry >> 10) & 1
            v_flip = (entry >> 11) & 1
            pal_num = (entry >> 12) & 0x0F

            px = (7 - fine_x) if h_flip else fine_x
            py = (7 - fine_y) if v_flip else fine_y

            color_idx = self._read_tile_pixel(
                vram, tile_base, tile_num, px, py, palette_mode, pal_num
            )

            if color_idx == 0:
                continue  # transparent

            pal_addr = color_idx * 2
            if palette_mode == 0:
                pal_addr = (pal_num * 16 + color_idx) * 2

            c = palette[pal_addr] | (palette[pal_addr + 1] << 8)
            sr[x] = lut[c & 0x1F]
            sg[x] = lut[(c >> 5) & 0x1F]
            sb[x] = lut[(c >> 10) & 0x1F]
            sp[x] = prio

    # ------------------------------------------------------------------
    # Affine background line (simplified — scrolling only, no rotation)
    # ------------------------------------------------------------------

    def _render_affine_bg_line(
        self,
        bg: int,
        line: int,
        prio: int,
        palette: bytearray,
        lut: list[int],
        sr: list[int],
        sg: list[int],
        sb: list[int],
        sp: list[int],
    ) -> None:
        vram: bytearray = self.memory.vram  # type: ignore[attr-defined]
        cnt = self._read_io16(0x08 + bg * 2)

        tile_base = ((cnt >> 2) & 0x03) * 0x4000
        map_base = ((cnt >> 8) & 0x1F) * 0x800
        screen_size = (cnt >> 14) & 0x03
        scr_px = _AFF_BG_SIZES[screen_size]
        tiles_per_row = scr_px // 8
        overflow_wrap = (cnt >> 13) & 1  # wrapping flag

        # Affine parameters (fixed-point 8.8 for PA-PD, 19.8 for X/Y)
        aff_offset = 0x20 if bg == 2 else 0x30
        pa = self._to_signed16(self._read_io16(aff_offset))
        pb = self._to_signed16(self._read_io16(aff_offset + 0x02))
        pc = self._to_signed16(self._read_io16(aff_offset + 0x04))
        pd = self._to_signed16(self._read_io16(aff_offset + 0x06))
        ref_x = self._to_signed28(self._read_io32(aff_offset + 0x08))
        ref_y = self._to_signed28(self._read_io32(aff_offset + 0x0C))

        # The reference point advances each line:
        # texture_x = ref_x + pa * screen_x + pb * line  (in 8.8 fixed point)
        # texture_y = ref_y + pc * screen_x + pd * line
        # But the GBA actually uses internal latched values. For a basic impl
        # we compute the starting point for this line:
        start_x = ref_x + pb * line
        start_y = ref_y + pd * line

        for x in range(SCREEN_WIDTH):
            tex_x = (start_x + pa * x) >> 8
            tex_y = (start_y + pc * x) >> 8

            if overflow_wrap:
                tex_x %= scr_px
                tex_y %= scr_px
            else:
                if tex_x < 0 or tex_x >= scr_px or tex_y < 0 or tex_y >= scr_px:
                    continue  # out of bounds, transparent

            tile_col = tex_x // 8
            tile_row = tex_y // 8
            fine_x = tex_x & 7
            fine_y = tex_y & 7

            # Affine maps are 8-bit entries (tile number only)
            map_addr = map_base + tile_row * tiles_per_row + tile_col
            if map_addr >= len(vram):
                continue
            tile_num = vram[map_addr]

            # Affine BGs are always 8bpp
            pixel_addr = tile_base + tile_num * 64 + fine_y * 8 + fine_x
            if pixel_addr >= len(vram):
                continue
            color_idx = vram[pixel_addr]

            if color_idx == 0:
                continue

            pal_addr = color_idx * 2
            c = palette[pal_addr] | (palette[pal_addr + 1] << 8)
            sr[x] = lut[c & 0x1F]
            sg[x] = lut[(c >> 5) & 0x1F]
            sb[x] = lut[(c >> 10) & 0x1F]
            sp[x] = prio

    # ------------------------------------------------------------------
    # Sprite rendering
    # ------------------------------------------------------------------

    def _render_sprites_line(
        self,
        line: int,
        palette: bytearray,
        lut: list[int],
        sr: list[int],
        sg: list[int],
        sb: list[int],
        sp: list[int],
    ) -> None:
        """Render all visible sprites for the given scanline.

        Sprites with lower OAM index have higher priority when two sprites
        overlap at the same priority level.  We iterate sprites in reverse
        OAM order so that lower-index sprites overwrite higher-index ones.
        """
        oam: bytearray = self.memory.oam  # type: ignore[attr-defined]
        vram: bytearray = self.memory.vram  # type: ignore[attr-defined]
        dispcnt = self._read_io16(0x00)
        obj_mapping_1d = (dispcnt >> 6) & 1

        for obj in range(127, -1, -1):
            base = obj * 8
            attr0 = oam[base] | (oam[base + 1] << 8)
            attr1 = oam[base + 2] | (oam[base + 3] << 8)
            attr2 = oam[base + 4] | (oam[base + 5] << 8)

            # Check for disabled sprite (obj_mode == 2 means disabled)
            obj_mode = (attr0 >> 10) & 0x03
            if obj_mode == 2:
                continue

            is_affine = (attr0 >> 8) & 1
            double_size = (attr0 >> 9) & 1 if is_affine else 0

            shape = (attr0 >> 14) & 0x03
            size = (attr1 >> 14) & 0x03
            dims = _SPRITE_SIZES.get((shape, size))
            if dims is None:
                continue
            obj_w, obj_h = dims

            # Bounding box (double-size doubles the rendered area)
            bound_w = obj_w * 2 if double_size else obj_w
            bound_h = obj_h * 2 if double_size else obj_h

            # Y coordinate (wraps at 256)
            obj_y = attr0 & 0xFF
            if obj_y >= 160 and obj_y + bound_h > 256:
                obj_y -= 256  # wrap around

            # Check if this sprite intersects the current line
            if line < obj_y or line >= obj_y + bound_h:
                continue

            obj_x = attr1 & 0x1FF
            if obj_x >= 240 and obj_x + bound_w > 512:
                obj_x -= 512

            sprite_prio = (attr2 >> 10) & 0x03
            palette_mode = (attr0 >> 13) & 1  # 0 = 4bpp, 1 = 8bpp
            pal_num = (attr2 >> 12) & 0x0F
            tile_num = attr2 & 0x3FF

            h_flip = 0
            v_flip = 0
            if not is_affine:
                h_flip = (attr1 >> 12) & 1
                v_flip = (attr1 >> 13) & 1

            local_y = line - obj_y

            if is_affine:
                # Affine sprite — read rotation parameters
                rot_param = (attr1 >> 9) & 0x1F
                pa = self._oam_affine_param(oam, rot_param, 0)
                pb = self._oam_affine_param(oam, rot_param, 1)
                pc = self._oam_affine_param(oam, rot_param, 2)
                pd = self._oam_affine_param(oam, rot_param, 3)

                half_w = bound_w // 2
                half_h = bound_h // 2
                iy = local_y - half_h

                for screen_x in range(bound_w):
                    px = obj_x + screen_x
                    if px < 0 or px >= SCREEN_WIDTH:
                        continue

                    ix = screen_x - half_w
                    tex_x = ((pa * ix + pb * iy) >> 8) + (obj_w // 2)
                    tex_y = ((pc * ix + pd * iy) >> 8) + (obj_h // 2)

                    if tex_x < 0 or tex_x >= obj_w or tex_y < 0 or tex_y >= obj_h:
                        continue

                    cidx = self._sprite_tile_pixel(
                        vram, tile_num, tex_x, tex_y, obj_w, palette_mode, obj_mapping_1d
                    )
                    if cidx == 0:
                        continue

                    self._write_sprite_pixel(
                        px, sprite_prio, cidx, palette_mode, pal_num,
                        palette, lut, sr, sg, sb, sp,
                    )
            else:
                # Non-affine sprite
                sprite_y = local_y
                if v_flip:
                    sprite_y = obj_h - 1 - sprite_y

                for screen_x in range(obj_w):
                    px = obj_x + screen_x
                    if px < 0 or px >= SCREEN_WIDTH:
                        continue

                    sprite_x = screen_x
                    if h_flip:
                        sprite_x = obj_w - 1 - sprite_x

                    cidx = self._sprite_tile_pixel(
                        vram, tile_num, sprite_x, sprite_y, obj_w, palette_mode, obj_mapping_1d
                    )
                    if cidx == 0:
                        continue

                    self._write_sprite_pixel(
                        px, sprite_prio, cidx, palette_mode, pal_num,
                        palette, lut, sr, sg, sb, sp,
                    )

    def _write_sprite_pixel(
        self,
        x: int,
        prio: int,
        cidx: int,
        palette_mode: int,
        pal_num: int,
        palette: bytearray,
        lut: list[int],
        sr: list[int],
        sg: list[int],
        sb: list[int],
        sp: list[int],
    ) -> None:
        """Composite a sprite pixel if it has higher (lower-numbered) priority."""
        if prio > sp[x]:
            return  # BG has higher priority

        if palette_mode == 0:
            pal_addr = 0x200 + (pal_num * 16 + cidx) * 2
        else:
            pal_addr = 0x200 + cidx * 2

        c = palette[pal_addr] | (palette[pal_addr + 1] << 8)
        sr[x] = lut[c & 0x1F]
        sg[x] = lut[(c >> 5) & 0x1F]
        sb[x] = lut[(c >> 10) & 0x1F]
        sp[x] = prio

    def _sprite_tile_pixel(
        self,
        vram: bytearray,
        base_tile: int,
        sprite_x: int,
        sprite_y: int,
        sprite_w: int,
        palette_mode: int,
        mapping_1d: int,
    ) -> int:
        """Return palette index for a pixel within a sprite."""
        tile_col = sprite_x // 8
        tile_row = sprite_y // 8
        fine_x = sprite_x & 7
        fine_y = sprite_y & 7

        if palette_mode == 0:  # 4bpp
            if mapping_1d:
                tile_num = base_tile + tile_row * (sprite_w // 8) + tile_col
            else:
                tile_num = base_tile + tile_row * 32 + tile_col

            # Sprite tiles start at 0x10000 in VRAM for tile modes
            tile_addr = 0x10000 + tile_num * 32
            byte_addr = tile_addr + fine_y * 4 + fine_x // 2
            if byte_addr >= len(vram):
                return 0
            byte_val = vram[byte_addr]
            return (byte_val >> 4) & 0x0F if (fine_x & 1) else byte_val & 0x0F
        else:  # 8bpp
            if mapping_1d:
                tile_num = base_tile + tile_row * (sprite_w // 8) * 2 + tile_col * 2
            else:
                tile_num = base_tile + tile_row * 32 + tile_col * 2

            tile_addr = 0x10000 + tile_num * 32
            byte_addr = tile_addr + fine_y * 8 + fine_x
            if byte_addr >= len(vram):
                return 0
            return vram[byte_addr]

    @staticmethod
    def _oam_affine_param(oam: bytearray, group: int, index: int) -> int:
        """Read a 16-bit signed affine parameter from OAM rotation data."""
        # Affine params are at OAM offsets 0x06, 0x0E, 0x16, 0x1E within
        # each 32-byte group (4 OAM entries).
        addr = group * 32 + 6 + index * 8
        val = oam[addr] | (oam[addr + 1] << 8)
        return val - 0x10000 if val >= 0x8000 else val

    # ------------------------------------------------------------------
    # Tile data reading helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _read_tile_pixel(
        vram: bytearray,
        tile_base: int,
        tile_num: int,
        x: int,
        y: int,
        palette_mode: int,
        palette_num: int,
    ) -> int:
        """Read a single pixel's palette index from tile data in VRAM.

        Args:
            vram: direct reference to VRAM bytearray
            tile_base: character base address in VRAM
            tile_num: 10-bit tile number
            x: pixel X within the 8x8 tile (0-7)
            y: pixel Y within the 8x8 tile (0-7)
            palette_mode: 0 = 4bpp, 1 = 8bpp
            palette_num: 4-bit palette number (only used for 4bpp)

        Returns:
            Palette index (0 = transparent)
        """
        if palette_mode == 0:
            # 4bpp: 32 bytes per tile
            addr = tile_base + tile_num * 32 + y * 4 + x // 2
            if addr >= len(vram):
                return 0
            byte = vram[addr]
            return (byte >> 4) & 0x0F if (x & 1) else byte & 0x0F
        else:
            # 8bpp: 64 bytes per tile
            addr = tile_base + tile_num * 64 + y * 8 + x
            if addr >= len(vram):
                return 0
            return vram[addr]

    def read_tile_pixel(
        self, tile_base: int, tile_num: int, x: int, y: int,
        palette_mode: int, palette_num: int,
    ) -> int:
        """Public API — read a tile pixel through the memory bus."""
        return self._read_tile_pixel(
            self.memory.vram, tile_base, tile_num, x, y, palette_mode, palette_num  # type: ignore[attr-defined]
        )

    def get_bg_pixel(self, bg_num: int, screen_x: int, screen_y: int) -> int | None:
        """Return the palette colour index for a BG at the given screen coords.

        Returns ``None`` if the pixel is transparent (index 0).
        """
        vram: bytearray = self.memory.vram  # type: ignore[attr-defined]
        cnt = self._read_io16(0x08 + bg_num * 2)
        tile_base = ((cnt >> 2) & 0x03) * 0x4000
        map_base = ((cnt >> 8) & 0x1F) * 0x800
        palette_mode = (cnt >> 7) & 1
        screen_size = (cnt >> 14) & 0x03
        scr_w, scr_h = _REG_BG_SIZES[screen_size]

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
        entry = vram[map_addr] | (vram[map_addr + 1] << 8)

        tile_num = entry & 0x3FF
        h_flip = (entry >> 10) & 1
        v_flip = (entry >> 11) & 1
        pal_num = (entry >> 12) & 0x0F

        px = (7 - fine_x) if h_flip else fine_x
        py = (7 - fine_y) if v_flip else fine_y

        idx = self._read_tile_pixel(vram, tile_base, tile_num, px, py, palette_mode, pal_num)
        return None if idx == 0 else idx

    # ------------------------------------------------------------------
    # Signed integer helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _to_signed16(v: int) -> int:
        return v - 0x10000 if v >= 0x8000 else v

    @staticmethod
    def _to_signed28(v: int) -> int:
        """GBA affine reference points are 28-bit signed (27.8 fixed)."""
        if v & 0x08000000:
            return v - 0x10000000
        return v & 0x0FFFFFFF
