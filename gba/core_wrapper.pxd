# Declaration file for core_wrapper — enables cimport from PPU and other modules.

from libc.stdint cimport uint8_t, uint16_t, uint32_t

cdef extern from "c_core/gba_core.h":
    enum:
        BIOS_SIZE, EWRAM_SIZE, IWRAM_SIZE, IO_SIZE
        PALETTE_SIZE, VRAM_SIZE, OAM_SIZE, SRAM_SIZE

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


cdef class CMemory:
    cdef GBAMemory _mem
    cdef public object dma
    cdef public object timers
    cdef public object apu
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
    cpdef unsigned int read_byte(self, unsigned int addr)
    cpdef unsigned int read_halfword(self, unsigned int addr)
    cpdef unsigned int read_word(self, unsigned int addr)
    cpdef write_byte(self, unsigned int addr, unsigned int val)
    cpdef write_halfword(self, unsigned int addr, unsigned int val)
    cpdef write_word(self, unsigned int addr, unsigned int val)
    cpdef io_write_raw16(self, unsigned int offset, unsigned int val)

    # Pointer access for PPU (C-speed, no Python overhead)
    cdef uint8_t* get_vram(self)
    cdef uint8_t* get_palette(self)
    cdef uint8_t* get_oam(self)
    cdef uint8_t* get_io(self)

    # Direct IO access (bypasses memory bus routing / write-to-clear)
    cdef unsigned int c_io_read16(self, unsigned int offset)
    cdef void c_io_write16(self, unsigned int offset, unsigned int val)
    cdef void c_request_interrupt(self, unsigned int flag)
    cpdef request_interrupt(self, unsigned int flag)

    cdef void _on_io_write(self, uint32_t offset, uint32_t val, uint32_t old_val, int width)


cdef class CCPU:
    cdef GBACPU _cpu
    cdef CMemory _cmem

    cpdef int step(self)
    cpdef int run(self, int target_cycles)
    cpdef void check_interrupts(self)
