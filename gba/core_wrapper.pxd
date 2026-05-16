# Declaration file for core_wrapper — enables cimport from PPU and other modules.
#
# This .pxd exposes the C core's struct layouts and function prototypes so that
# other Cython modules (PPU, DMA, Timers) can cimport CMemory/CCPU and call
# their cdef methods at C speed without Python dispatch overhead.
#
# Architecture:
#   C core (c_core/gba_core.h) provides the hot-path CPU execution loop and
#   memory bus.  The Cython layer wraps it with an IO-write callback that
#   dispatches side-effects (DMA triggers, timer control writes, FIFO pushes)
#   back into Python/Cython subsystem objects.

from libc.stdint cimport uint8_t, uint16_t, uint32_t

cdef extern from "c_core/gba_core.h":
    # GBA memory region sizes (see GBATEK "GBA Memory Map")
    enum:
        BIOS_SIZE, EWRAM_SIZE, IWRAM_SIZE, IO_SIZE
        PALETTE_SIZE, VRAM_SIZE, OAM_SIZE, SRAM_SIZE

    # Callback signature for intercepting IO register writes from the C core.
    # Parameters: IO offset (relative to 0x04000000), new value, old value,
    # access width in bits (8/16/32), and opaque context pointer.
    ctypedef void (*io_write_cb_t)(uint32_t offset, uint32_t val, uint32_t old_val, int width, void *ctx)

    # ARM7TDMI CPU state — 16 general-purpose registers, status registers,
    # banked registers for each privilege mode (FIQ/IRQ/SVC/ABT/UND).
    ctypedef struct GBACPU:
        uint32_t regs[16]          # r0-r15 (r15 = PC)
        uint32_t cpsr              # Current Program Status Register
        uint32_t spsr[6]           # Saved PSR per exception mode
        uint32_t banked_sp[6]      # Banked r13 per mode
        uint32_t banked_lr[6]      # Banked r14 per mode
        uint32_t fiq_regs[5]       # FIQ-banked r8-r12
        uint32_t usr_regs[5]       # USR/SYS r8-r12 (saved when in FIQ)
        int halted                 # Non-zero when CPU is HALTed
        int cycles                 # Cumulative cycle counter
        GBAMemory *mem             # Back-pointer to memory bus

    # GBA memory bus — flat arrays for each address region.
    # The C core handles address decoding and mirroring internally.
    ctypedef struct GBAMemory:
        uint8_t bios[BIOS_SIZE]        # 0x00000000 — 16KB system ROM
        uint8_t ewram[EWRAM_SIZE]      # 0x02000000 — 256KB external WRAM
        uint8_t iwram[IWRAM_SIZE]      # 0x03000000 — 32KB internal WRAM
        uint8_t io[IO_SIZE]            # 0x04000000 — 1KB IO registers
        uint8_t palette[PALETTE_SIZE]  # 0x05000000 — 1KB palette RAM
        uint8_t vram[VRAM_SIZE]        # 0x06000000 — 96KB video RAM
        uint8_t oam[OAM_SIZE]          # 0x07000000 — 1KB OBJ attribute memory
        uint8_t sram[SRAM_SIZE]        # 0x0E000000 — 64KB cart backup RAM
        uint8_t *rom                   # 0x08000000 — Game Pak ROM (variable size)
        uint32_t rom_size
        io_write_cb_t io_write_cb      # Cython callback for IO write interception
        void *io_write_ctx             # Opaque pointer (cast to CMemory in callback)
        GBACPU *cpu                    # Back-pointer to CPU for interrupt raising

    # Memory bus lifecycle
    void gba_mem_init(GBAMemory *mem)
    void gba_mem_free(GBAMemory *mem)
    void gba_mem_load_rom(GBAMemory *mem, const uint8_t *data, uint32_t size)
    void gba_mem_load_bios(GBAMemory *mem, const uint8_t *data, uint32_t size)

    # Bus read/write — handles address decoding, alignment, and mirroring
    uint8_t gba_mem_read8(GBAMemory *mem, uint32_t addr)
    uint16_t gba_mem_read16(GBAMemory *mem, uint32_t addr)
    uint32_t gba_mem_read32(GBAMemory *mem, uint32_t addr)
    void gba_mem_write8(GBAMemory *mem, uint32_t addr, uint8_t val)
    void gba_mem_write16(GBAMemory *mem, uint32_t addr, uint16_t val)
    void gba_mem_write32(GBAMemory *mem, uint32_t addr, uint32_t val)

    # CPU operations
    void gba_cpu_init(GBACPU *cpu, GBAMemory *mem)
    void gba_install_bios_stubs(GBAMemory *mem)  # Install HLE SWI stubs at vectors
    int gba_cpu_step(GBACPU *cpu)                # Execute one instruction, return cycles
    void gba_cpu_check_interrupts(GBACPU *cpu)
    void gba_cpu_switch_mode(GBACPU *cpu, uint32_t new_mode)
    void gba_cpu_raise_irq(GBACPU *cpu)
    int gba_cpu_run(GBACPU *cpu, int target_cycles)  # Run until target cycles consumed

    # Low-level IO helpers — bypass the write callback (used for PPU/Timer counters)
    uint16_t io_read16(const GBAMemory *mem, uint32_t off)
    void io_write16_raw(GBAMemory *mem, uint32_t off, uint16_t val)


cdef class CMemory:
    """Cython wrapper around the C GBAMemory struct.

    Owns the GBAMemory instance and wires up the IO write callback that
    dispatches DMA control writes, timer control writes, and sound FIFO
    pushes to their respective Cython subsystem objects.
    """
    cdef GBAMemory _mem
    cdef public object dma        # DMA controller (gba.dma.DMA)
    cdef public object timers     # Timer subsystem (gba.timers.Timers)
    cdef public object apu        # Audio subsystem (gba.apu.APU)
    # Accumulation registers for FIFO writes — the C core splits a 32-bit
    # write to FIFO_A/B (0x040000A0/A4) into two sequential 16-bit writes.
    # We accumulate the low half here, then push the full 32 bits on the
    # high-half write.  See _on_io_write() for details.
    cdef unsigned int _fifo_a_pending
    cdef unsigned int _fifo_b_pending

    cpdef load_rom(self, bytes data)
    cpdef load_bios(self, bytes data)
    cpdef unsigned int read8(self, unsigned int addr)
    cpdef unsigned int read16(self, unsigned int addr)
    cpdef unsigned int read32(self, unsigned int addr)
    cpdef write8(self, unsigned int addr, unsigned int val)
    cpdef write16(self, unsigned int addr, unsigned int val)
    cpdef write32(self, unsigned int addr, unsigned int val)
    # Compatibility aliases (match the pure-Cython Memory class API)
    cpdef unsigned int read_byte(self, unsigned int addr)
    cpdef unsigned int read_halfword(self, unsigned int addr)
    cpdef unsigned int read_word(self, unsigned int addr)
    cpdef write_byte(self, unsigned int addr, unsigned int val)
    cpdef write_halfword(self, unsigned int addr, unsigned int val)
    cpdef write_word(self, unsigned int addr, unsigned int val)
    cpdef io_write_raw16(self, unsigned int offset, unsigned int val)

    # Pointer access for PPU (C-speed, no Python overhead).
    # Returns raw uint8_t* into the GBAMemory arrays — the PPU uses these
    # to read VRAM/palette/OAM at native C speed during scanline rendering.
    cdef uint8_t* get_vram(self)
    cdef uint8_t* get_palette(self)
    cdef uint8_t* get_oam(self)
    cdef uint8_t* get_io(self)

    # Direct IO access — bypasses the normal memory bus routing and the
    # write-to-clear semantics of IF.  Used by PPU/Timers to update
    # counter registers without triggering recursive callbacks.
    cdef unsigned int c_io_read16(self, unsigned int offset)
    cdef void c_io_write16(self, unsigned int offset, unsigned int val)
    cdef void c_request_interrupt(self, unsigned int flag)
    cpdef request_interrupt(self, unsigned int flag)

    # IO write dispatch — called from the C core's io_write_cb function pointer.
    # Routes writes to DMA/Timer/APU subsystems based on IO offset ranges.
    cdef void _on_io_write(self, uint32_t offset, uint32_t val, uint32_t old_val, int width)


cdef class CCPU:
    """Cython wrapper around the C GBACPU struct.

    Provides the primary execution interface: step() for single-instruction
    execution and run() for batch execution up to a cycle target.
    """
    cdef GBACPU _cpu
    cdef CMemory _cmem

    cpdef int step(self)
    cpdef int run(self, int target_cycles)
    cpdef void check_interrupts(self)
