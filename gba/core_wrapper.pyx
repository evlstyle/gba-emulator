# cython: boundscheck=False, wraparound=False, cdivision=True
"""Cython wrapper around the C core (CPU + memory bus).

This module is the bridge between the high-performance C core (which handles
the CPU execution loop and memory bus routing) and the Cython subsystem objects
(DMA, Timers, APU).  The key mechanism is an IO-write callback: whenever the
C core writes to an IO register, it invokes _io_write_callback which dispatches
to the appropriate Cython subsystem.

Architecture:
    C core (gba_core.h)  ──io_write_cb──►  _io_write_callback (this module)
         │                                        │
         │                                        ├─► DMA.write_control()
         │                                        ├─► Timers.write_control/reload()
         │                                        ├─► APU.write_fifo_a/b()
         │                                        └─► APU.reset_fifo_a/b()
         ▼
    CMemory / CCPU  ◄──── used by emulator.py main loop
"""

from libc.stdint cimport uint8_t, uint16_t, uint32_t
from libc.string cimport memcpy

cdef extern from "c_core/gba_core.h":
    enum:
        BIOS_SIZE, EWRAM_SIZE, IWRAM_SIZE, IO_SIZE
        PALETTE_SIZE, VRAM_SIZE, OAM_SIZE, SRAM_SIZE
        DEFAULT_SP, ROM_START, MASK_32
        MODE_SYS, MODE_SVC, MODE_IRQ
        CPSR_I, CPSR_F, CPSR_T
        IO_IE, IO_IF, IO_IME

    ctypedef void (*io_write_cb_t)(uint32_t offset, uint32_t val, uint32_t old_val, int width, void *ctx)

    ctypedef struct GBACPU:
        uint32_t regs[16]
        uint32_t cpsr
        uint32_t spsr[6]
        uint32_t banked_sp[6]
        uint32_t banked_lr[6]
        uint32_t fiq_regs[5]
        uint32_t usr_regs[5]
        int halted
        int cycles
        GBAMemory *mem

    ctypedef struct GBAMemory:
        uint8_t bios[BIOS_SIZE]
        uint8_t ewram[EWRAM_SIZE]
        uint8_t iwram[IWRAM_SIZE]
        uint8_t io[IO_SIZE]
        uint8_t palette[PALETTE_SIZE]
        uint8_t vram[VRAM_SIZE]
        uint8_t oam[OAM_SIZE]
        uint8_t sram[SRAM_SIZE]
        uint8_t *rom
        uint32_t rom_size
        io_write_cb_t io_write_cb
        void *io_write_ctx
        GBACPU *cpu

    void gba_mem_init(GBAMemory *mem)
    void gba_mem_free(GBAMemory *mem)
    void gba_mem_load_rom(GBAMemory *mem, const uint8_t *data, uint32_t size)
    void gba_mem_load_bios(GBAMemory *mem, const uint8_t *data, uint32_t size)
    uint8_t gba_mem_read8(GBAMemory *mem, uint32_t addr)
    uint16_t gba_mem_read16(GBAMemory *mem, uint32_t addr)
    uint32_t gba_mem_read32(GBAMemory *mem, uint32_t addr)
    void gba_mem_write8(GBAMemory *mem, uint32_t addr, uint8_t val)
    void gba_mem_write16(GBAMemory *mem, uint32_t addr, uint16_t val)
    void gba_mem_write32(GBAMemory *mem, uint32_t addr, uint32_t val)

    void gba_cpu_init(GBACPU *cpu, GBAMemory *mem)
    void gba_install_bios_stubs(GBAMemory *mem)
    int gba_cpu_step(GBACPU *cpu)
    void gba_cpu_check_interrupts(GBACPU *cpu)
    void gba_cpu_switch_mode(GBACPU *cpu, uint32_t new_mode)
    void gba_cpu_raise_irq(GBACPU *cpu)
    int gba_cpu_run(GBACPU *cpu, int target_cycles)

    uint16_t io_read16(const GBAMemory *mem, uint32_t off)
    void io_write16_raw(GBAMemory *mem, uint32_t off, uint16_t val)


# ---------------------------------------------------------------------------
# IO write callback — bridges C → Python for DMA/Timer/FIFO side effects.
# The C core calls this whenever it writes to the IO register space (0x04000000).
# We acquire the GIL here because we dispatch to Python/Cython objects.
# ---------------------------------------------------------------------------
cdef void _io_write_callback(uint32_t offset, uint32_t val, uint32_t old_val,
                              int width, void *ctx) noexcept with gil:
    (<CMemory>ctx)._on_io_write(offset, val, old_val, width)


# ===================================================================
# CMemory — wraps GBAMemory
# ===================================================================
cdef class CMemory:
    """C-backed GBA memory bus.  Drop-in replacement for the Cython Memory class."""

    def __cinit__(self):
        gba_mem_init(&self._mem)
        # Install HLE stubs at BIOS exception vectors so the CPU can detect
        # whether a real BIOS is loaded (non-zero at vector = real BIOS).
        gba_install_bios_stubs(&self._mem)
        # Wire up the IO write callback — this is how the C core notifies
        # us of writes to DMA/Timer/Sound registers.
        self._mem.io_write_cb = _io_write_callback
        self._mem.io_write_ctx = <void*>self
        self.dma = None
        self.timers = None
        self.apu = None
        self._fifo_a_pending = 0
        self._fifo_b_pending = 0

    def __dealloc__(self):
        gba_mem_free(&self._mem)

    # ── ROM / BIOS ────────────────────────────────────────────────────
    cpdef load_rom(self, bytes data):
        gba_mem_load_rom(&self._mem, <const uint8_t*>data, <uint32_t>len(data))

    cpdef load_bios(self, bytes data):
        gba_mem_load_bios(&self._mem, <const uint8_t*>data, <uint32_t>len(data))

    # ── Memory bus read / write ───────────────────────────────────────
    cpdef unsigned int read8(self, unsigned int addr):
        return gba_mem_read8(&self._mem, addr)

    cpdef unsigned int read16(self, unsigned int addr):
        return gba_mem_read16(&self._mem, addr)

    cpdef unsigned int read32(self, unsigned int addr):
        return gba_mem_read32(&self._mem, addr)

    cpdef write8(self, unsigned int addr, unsigned int val):
        gba_mem_write8(&self._mem, addr, <uint8_t>val)

    cpdef write16(self, unsigned int addr, unsigned int val):
        gba_mem_write16(&self._mem, addr, <uint16_t>val)

    cpdef write32(self, unsigned int addr, unsigned int val):
        gba_mem_write32(&self._mem, addr, <uint32_t>val)

    # ── Compatibility aliases ─────────────────────────────────────────
    cpdef unsigned int read_byte(self, unsigned int addr):
        return gba_mem_read8(&self._mem, addr)

    cpdef unsigned int read_halfword(self, unsigned int addr):
        return gba_mem_read16(&self._mem, addr)

    cpdef unsigned int read_word(self, unsigned int addr):
        return gba_mem_read32(&self._mem, addr)

    cpdef write_byte(self, unsigned int addr, unsigned int val):
        gba_mem_write8(&self._mem, addr, <uint8_t>val)

    cpdef write_halfword(self, unsigned int addr, unsigned int val):
        gba_mem_write16(&self._mem, addr, <uint16_t>val)

    cpdef write_word(self, unsigned int addr, unsigned int val):
        gba_mem_write32(&self._mem, addr, <uint32_t>val)

    cpdef io_write_raw16(self, unsigned int offset, unsigned int val):
        """Write to IO register without triggering callbacks."""
        io_write16_raw(&self._mem, offset, <uint16_t>val)

    # ── Direct pointer access (for PPU C-speed reads) ─────────────────
    cdef uint8_t* get_vram(self):
        return self._mem.vram

    cdef uint8_t* get_palette(self):
        return self._mem.palette

    cdef uint8_t* get_oam(self):
        return self._mem.oam

    cdef uint8_t* get_io(self):
        return self._mem.io

    # ── Direct IO (bypasses write-to-clear / callback logic) ──────────
    cdef unsigned int c_io_read16(self, unsigned int offset):
        return io_read16(&self._mem, offset)

    cdef void c_io_write16(self, unsigned int offset, unsigned int val):
        io_write16_raw(&self._mem, offset, <uint16_t>val)

    cdef void c_request_interrupt(self, unsigned int flag):
        """Set an IRQ flag bit in IF (0x04000202) without triggering callbacks.

        Uses the raw write path so setting IF doesn't recursively invoke the
        IO write callback (which would try to dispatch DMA/Timer logic for
        an unrelated offset).
        """
        cdef uint16_t current = io_read16(&self._mem, IO_IF)
        io_write16_raw(&self._mem, IO_IF, current | flag)

    cpdef request_interrupt(self, unsigned int flag):
        self.c_request_interrupt(flag)

    # ── IO write callback (DMA / Timer / Sound FIFO dispatch) ────────────
    cdef void _on_io_write(self, uint32_t offset, uint32_t val,
                           uint32_t old_val, int width):
        """Route IO writes from the C core to the appropriate Cython subsystem.

        This is the hot path for hardware side-effects.  The C core handles the
        actual byte store into the io[] array; this callback handles the *logic*
        that certain register writes trigger:
          - DMA control (0x0B0-0x0DF): latch SAD/DAD/CNT on enable 0→1
          - Timer control (0x100-0x10F): reload counter on enable 0→1
          - Sound FIFO (0x0A0-0x0A7): accumulate 32-bit samples
          - SOUNDCNT_H (0x082): FIFO reset bits
        """
        cdef unsigned int channel_byte, channel, reg_offset
        cdef unsigned int diff, timer_id

        # DMA registers: 0x0B0 – 0x0DF (4 channels × 12 bytes each)
        # Layout per channel: SAD(4) + DAD(4) + CNT_L(2) + CNT_H(2) = 12 bytes
        # We only care about CNT_H (offset 10 within each channel block) since
        # that's where the enable bit lives (bit 15).
        if 0x0B0 <= offset < 0x0E0 and self.dma is not None:
            channel_byte = offset - 0x0B0
            channel = channel_byte // 12
            reg_offset = channel_byte % 12
            if reg_offset == 10 and width >= 16:
                self.dma.write_control(channel, val & 0xFFFF, old_val & 0xFFFF)
            return

        # Timer registers: 0x100 – 0x10F (4 timers × 4 bytes each)
        # Layout per timer: TMxCNT_L (reload, 2 bytes) + TMxCNT_H (control, 2 bytes)
        if 0x100 <= offset < 0x110 and self.timers is not None:
            diff = offset - 0x100
            if diff % 4 == 2:   # TMxCNT_H (control) — enable/prescaler/cascade
                timer_id = diff // 4
                self.timers.write_control(timer_id, val & 0xFFFF, old_val & 0xFFFF)
            elif diff % 4 == 0: # TMxCNT_L (reload value, not current counter)
                timer_id = diff // 4
                self.timers.write_reload(timer_id, val & 0xFFFF)
            return

        # Sound FIFO writes: 0x0A0-0x0A3 (FIFO_A) and 0x0A4-0x0A7 (FIFO_B)
        #
        # The game writes a 32-bit word to push 4 PCM samples into the FIFO.
        # However, the C core's write32 implementation splits this into two
        # 16-bit writes: first the low half (offset 0x0A0), then the high half
        # (offset 0x0A2).  We accumulate the low 16 bits in _fifo_X_pending,
        # then on the high-half write we combine them into a full 32-bit value
        # and push all 4 bytes to the APU's ring buffer.
        if offset == 0x0A0 and self.apu is not None and width >= 16:
            self._fifo_a_pending = val & 0xFFFF
            return
        if offset == 0x0A2 and self.apu is not None and width >= 16:
            self.apu.write_fifo_a(self._fifo_a_pending | ((val & 0xFFFF) << 16))
            return
        if offset == 0x0A4 and self.apu is not None and width >= 16:
            self._fifo_b_pending = val & 0xFFFF
            return
        if offset == 0x0A6 and self.apu is not None and width >= 16:
            self.apu.write_fifo_b(self._fifo_b_pending | ((val & 0xFFFF) << 16))
            return

        # SOUNDCNT_H (0x082): bits 11 and 15 are "FIFO reset" flags.
        # Writing 1 clears the respective FIFO (the bit is not stored; it's
        # a write-only strobe).
        if offset == 0x082 and self.apu is not None:
            if val & (1 << 11):
                self.apu.reset_fifo_a()
            if val & (1 << 15):
                self.apu.reset_fifo_b()


# ===================================================================
# CCPU — wraps GBACPU
# ===================================================================
cdef class CCPU:
    """C-backed GBA ARM7TDMI CPU."""

    def __cinit__(self, CMemory cmem):
        self._cmem = cmem
        gba_cpu_init(&self._cpu, &cmem._mem)
        # Cross-link: memory needs CPU pointer for interrupt raising
        cmem._mem.cpu = &self._cpu

    cpdef int step(self):
        return gba_cpu_step(&self._cpu)

    cpdef int run(self, int target_cycles):
        return gba_cpu_run(&self._cpu, target_cycles)

    cpdef void check_interrupts(self):
        gba_cpu_check_interrupts(&self._cpu)

    # ── Properties ────────────────────────────────────────────────────
    @property
    def halted(self):
        return self._cpu.halted != 0

    @halted.setter
    def halted(self, bint val):
        self._cpu.halted = 1 if val else 0

    @property
    def cpsr(self):
        return self._cpu.cpsr

    @cpsr.setter
    def cpsr(self, unsigned int val):
        self._cpu.cpsr = val

    @property
    def cycles(self):
        return self._cpu.cycles

    @property
    def pc(self):
        return self._cpu.regs[15]

    @pc.setter
    def pc(self, unsigned int val):
        self._cpu.regs[15] = val

    # Backwards-compatible register list (read-only snapshot)
    @property
    def registers(self):
        return [self._cpu.regs[i] for i in range(16)]

    def set_reg(self, int idx, unsigned int val):
        if 0 <= idx < 16:
            self._cpu.regs[idx] = val
