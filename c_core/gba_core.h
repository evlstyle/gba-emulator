/*
 * gba_core.h — GBA emulator C core header
 *
 * Defines structures and function declarations for the CPU, memory bus,
 * ARM/Thumb decoders, and HLE BIOS. Used by Cython wrapper.
 *
 * Architecture overview:
 *   - GBACPU: ARM7TDMI processor state (registers, flags, banked regs)
 *   - GBAMemory: Memory bus routing reads/writes to BIOS, RAM, VRAM, IO, ROM, SRAM
 *   - arm.c / thumb.c: Instruction decoders dispatched from the step loop
 *   - bios.c: High-level emulation of SWI calls (no real BIOS ROM required)
 *
 * The C core is compiled as a shared library and wrapped by Cython
 * (gba/ *.pyx) for the Python-facing API. All timing is in CPU cycles
 * (approximate — no waitstate or bus-width modeling).
 */
#ifndef GBA_CORE_H
#define GBA_CORE_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ====================================================================
 * Constants
 * ==================================================================== */

/*
 * ARM7TDMI CPU Modes — stored in CPSR bits [4:0].
 * Each privileged mode has its own banked SP and LR (and SPSR).
 * FIQ additionally banks r8-r12 for fast interrupt response.
 */
#define MODE_USR 0x10  /* User (unprivileged) */
#define MODE_FIQ 0x11  /* Fast Interrupt Request */
#define MODE_IRQ 0x12  /* Normal Interrupt Request */
#define MODE_SVC 0x13  /* Supervisor (entered via SWI) */
#define MODE_ABT 0x17  /* Abort (unused on GBA, no MMU) */
#define MODE_UND 0x1B  /* Undefined instruction trap */
#define MODE_SYS 0x1F  /* System (privileged, shares USR registers) */

/* Register indices (standard ARM naming) */
#define REG_SP 13   /* Stack Pointer */
#define REG_LR 14   /* Link Register (return address) */
#define REG_PC 15   /* Program Counter */

/*
 * CPSR (Current Program Status Register) flag masks.
 * Bits [31:28] = condition flags (N, Z, C, V)
 * Bits [7:5]   = control bits (I=IRQ disable, F=FIQ disable, T=Thumb state)
 * Bits [4:0]   = mode bits (see MODE_* above)
 */
#define CPSR_N (1u << 31)  /* Negative / less than */
#define CPSR_Z (1u << 30)  /* Zero */
#define CPSR_C (1u << 29)  /* Carry / borrow / extend */
#define CPSR_V (1u << 28)  /* Overflow */
#define CPSR_I (1u << 7)   /* IRQ disable (1=masked) */
#define CPSR_F (1u << 6)   /* FIQ disable (1=masked) */
#define CPSR_T (1u << 5)   /* Thumb state (0=ARM, 1=Thumb) */

/*
 * GBA memory map region sizes.
 * See GBATEK "GBA Memory Map" for the full address space layout.
 * Regions mirror within their bus-width boundaries when accessed
 * beyond their physical size.
 */
#define BIOS_SIZE    0x4000     /* 16 KB — System ROM at 0x00000000 */
#define EWRAM_SIZE   0x40000    /* 256 KB — External Work RAM at 0x02000000 (16-bit bus, 2 wait) */
#define IWRAM_SIZE   0x8000     /* 32 KB — Internal Work RAM at 0x03000000 (32-bit bus, fast) */
#define IO_SIZE      0x400      /* 1 KB — Hardware IO registers at 0x04000000 */
#define PALETTE_SIZE 0x400      /* 1 KB — BG/OBJ palette RAM at 0x05000000 (512 colors) */
#define VRAM_SIZE    0x18000    /* 96 KB — Video RAM at 0x06000000 */
#define OAM_SIZE     0x400      /* 1 KB — Object Attribute Memory at 0x07000000 (128 sprites) */
#define SRAM_SIZE    0x10000    /* 64 KB — Cart SRAM/Flash at 0x0E000000 (8-bit bus only) */

/* ARM7TDMI exception vector addresses (in BIOS region) */
#define VECTOR_RESET 0x00  /* Reset — CPU starts here on power-on */
#define VECTOR_UND   0x04  /* Undefined instruction trap */
#define VECTOR_SWI   0x08  /* Software interrupt (SWI/BIOS call) */
#define VECTOR_IRQ   0x18  /* Hardware interrupt (after checking IME/IE/IF) */

/*
 * IO register offsets (relative to 0x04000000).
 * See GBATEK "GBA I/O Map" for the full register list.
 */
#define IO_KEYINPUT 0x130  /* Key status (active-low: 0=pressed, 1=released) */
#define IO_IE       0x200  /* Interrupt Enable (bitmask of enabled IRQ sources) */
#define IO_IF       0x202  /* Interrupt Flags (write-1-to-clear pending IRQs) */
#define IO_IME      0x208  /* Interrupt Master Enable (bit 0: global IRQ gate) */
#define IO_HALTCNT  0x301  /* Power down / halt control (write halts CPU until IRQ) */

/* DMA register offsets — 4 channels × 12 bytes each (SAD, DAD, CNT_L, CNT_H) */
#define IO_DMA0SAD   0x0B0    /* DMA0 source address */
#define IO_DMA0CNT_H 0x0BA    /* DMA0 control (enable, timing, size, etc.) */
#define DMA_BLOCK_SIZE 12     /* Stride between DMA channel register blocks */

/* Timer register offsets — 4 timers × 4 bytes each (counter + control) */
#define IO_TM0CNT_L  0x100    /* Timer 0 counter/reload value */
#define IO_TM0CNT_H  0x102    /* Timer 0 control (prescaler, cascade, IRQ, enable) */

/* Defaults — values the real BIOS sets up before jumping to the ROM */
#define DEFAULT_SP   0x03007F00  /* Initial SP for USR/SYS mode (top of IWRAM user area) */
#define ROM_START    0x08000000  /* Entry point: start of Game Pak ROM */
#define MASK_32      0xFFFFFFFF  /* 32-bit truncation mask for portable arithmetic */

/* Number of banked mode slots:
 * 0=USR/SYS, 1=FIQ, 2=IRQ, 3=SVC, 4=ABT, 5=UND */
#define NUM_BANKS 6

/* ====================================================================
 * Callback type for IO writes that need side effects (DMA/timer).
 *
 * Invoked by the memory bus when writing to DMA control, timer control,
 * or sound FIFO registers. The Cython layer uses this to trigger DMA
 * transfers and manage timer state outside the C core.
 *
 * Parameters:
 *   offset  — IO register offset (relative to 0x04000000)
 *   val     — new value being written
 *   old_val — previous value at that register
 *   width   — access width in bits (8 or 16)
 *   ctx     — opaque context pointer (typically the Python GBA object)
 * ==================================================================== */
typedef void (*io_write_cb_t)(uint32_t offset, uint32_t val, uint32_t old_val, int width, void *ctx);

/* ====================================================================
 * Memory structure
 *
 * Represents the entire GBA address space. Each array corresponds to a
 * physical memory region. The resolve_region() function in memory.c maps
 * addresses (by top byte) to the correct array + masked offset.
 * ==================================================================== */
typedef struct GBAMemory {
    uint8_t bios[BIOS_SIZE];       /* 0x00000000 — System ROM (read-protected after boot) */
    uint8_t ewram[EWRAM_SIZE];     /* 0x02000000 — External Work RAM (slow, 16-bit bus) */
    uint8_t iwram[IWRAM_SIZE];     /* 0x03000000 — Internal Work RAM (fast, 32-bit bus) */
    uint8_t io[IO_SIZE];           /* 0x04000000 — Hardware IO registers */
    uint8_t palette[PALETTE_SIZE]; /* 0x05000000 — Palette RAM (BG: 256, OBJ: 256 colors) */
    uint8_t vram[VRAM_SIZE];       /* 0x06000000 — Video RAM (tiles + framebuffers) */
    uint8_t oam[OAM_SIZE];         /* 0x07000000 — Object Attribute Memory (sprite descriptors) */
    uint8_t sram[SRAM_SIZE];       /* 0x0E000000 — Cart backup (SRAM or Flash) */
    uint8_t *rom;                  /* 0x08000000 — Game Pak ROM (heap-allocated, variable size) */
    uint32_t rom_size;             /* Actual ROM size in bytes (for mirroring modulo) */

    /* Flash emulation state — implements the command protocol used by
     * common GBA flash chips (Sanyo, Macronix, etc.). Games detect flash
     * by writing a magic command sequence to 0x0E005555/0x0E002AAA. */
    int flash_mode;       /* 0=normal, 1=id_mode, 2=erase, 3=write_byte, 4=bank_switch */
    int flash_cmd_step;   /* command sequence step (0, 1, 2) — tracks AA/55/cmd progress */
    int flash_bank;       /* current 64KB bank (0 or 1 for 128KB flash chips) */
    uint8_t flash_mfr;    /* manufacturer ID returned in ID mode (e.g., 0x62=Sanyo) */
    uint8_t flash_dev;    /* device ID returned in ID mode (e.g., 0x13=64KB) */

    /* Callback for special IO writes (DMA control, timer control) */
    io_write_cb_t io_write_cb;
    void *io_write_ctx;

    /* Pointer back to CPU (for HALTCNT writes — sets cpu->halted) */
    struct GBACPU *cpu;
} GBAMemory;

/* ====================================================================
 * CPU structure
 *
 * Models the ARM7TDMI register file and execution state.
 * The ARM7TDMI has 37 registers total but only 16 are visible at a time.
 * Banking is handled by gba_cpu_switch_mode() which swaps SP/LR (and
 * r8-r12 for FIQ) between the current and banked arrays.
 * ==================================================================== */
typedef struct GBACPU {
    uint32_t regs[16];         /* r0-r15: currently visible register set */
    uint32_t cpsr;             /* Current Program Status Register */
    uint32_t spsr[NUM_BANKS];  /* Saved PSR for each privileged mode */
    uint32_t banked_sp[NUM_BANKS]; /* Banked SP (r13) per mode */
    uint32_t banked_lr[NUM_BANKS]; /* Banked LR (r14) per mode */
    uint32_t fiq_regs[5];     /* Banked r8-r12 for FIQ mode */
    uint32_t usr_regs[5];     /* Banked r8-r12 for non-FIQ modes (saved when entering FIQ) */

    int halted;    /* Non-zero when CPU is halted (waiting for interrupt via HALTCNT/SWI) */
    int cycles;    /* Cumulative cycle counter (for timing coordination with PPU/APU) */
    int branched;  /* Flag set by instruction handlers when PC is explicitly modified;
                    * tells the step loop not to auto-advance PC */

    GBAMemory *mem;  /* Pointer to memory bus (owned externally) */
} GBACPU;

/* ====================================================================
 * Inline helpers
 * ==================================================================== */

/* Map CPU mode bits to bank index (0-5) for indexing spsr/banked_sp/banked_lr.
 * USR and SYS share bank 0 since SYS is just privileged USR. */
static inline int gba_mode_bank(uint32_t mode) {
    switch (mode) {
        case MODE_USR: case MODE_SYS: return 0;
        case MODE_FIQ: return 1;
        case MODE_IRQ: return 2;
        case MODE_SVC: return 3;
        case MODE_ABT: return 4;
        case MODE_UND: return 5;
        default: return 0;
    }
}

/* Read 16-bit value from IO array */
static inline uint16_t io_read16(const GBAMemory *mem, uint32_t off) {
    return (uint16_t)(mem->io[off] | (mem->io[off + 1] << 8));
}

/* Write 16-bit value to IO array (raw, no side effects) */
static inline void io_write16_raw(GBAMemory *mem, uint32_t off, uint16_t val) {
    mem->io[off] = val & 0xFF;
    mem->io[off + 1] = (val >> 8) & 0xFF;
}

/* Read 32-bit value from IO array */
static inline uint32_t io_read32(const GBAMemory *mem, uint32_t off) {
    return mem->io[off]
         | (mem->io[off + 1] << 8)
         | (mem->io[off + 2] << 16)
         | (mem->io[off + 3] << 24);
}

/* Write 32-bit value to IO array (raw) */
static inline void io_write32_raw(GBAMemory *mem, uint32_t off, uint32_t val) {
    mem->io[off]     = val & 0xFF;
    mem->io[off + 1] = (val >> 8) & 0xFF;
    mem->io[off + 2] = (val >> 16) & 0xFF;
    mem->io[off + 3] = (val >> 24) & 0xFF;
}

/* Sign-extend a `bits`-wide value to 32 bits using two's complement.
 * Used extensively for branch offset decoding in both ARM and Thumb. */
static inline uint32_t sign_extend(uint32_t value, int bits) {
    uint32_t mask = 1u << (bits - 1);
    if (value & mask)
        return value | (~((1u << bits) - 1) & MASK_32);
    return value;
}

/* ====================================================================
 * Function declarations — Memory
 * ==================================================================== */
void     gba_mem_init(GBAMemory *mem);
void     gba_mem_free(GBAMemory *mem);
void     gba_mem_load_rom(GBAMemory *mem, const uint8_t *data, uint32_t size);
void     gba_mem_load_bios(GBAMemory *mem, const uint8_t *data, uint32_t size);
uint8_t  gba_mem_read8(GBAMemory *mem, uint32_t addr);
uint16_t gba_mem_read16(GBAMemory *mem, uint32_t addr);
uint32_t gba_mem_read32(GBAMemory *mem, uint32_t addr);
void     gba_mem_write8(GBAMemory *mem, uint32_t addr, uint8_t val);
void     gba_mem_write16(GBAMemory *mem, uint32_t addr, uint16_t val);
void     gba_mem_write32(GBAMemory *mem, uint32_t addr, uint32_t val);

/* ====================================================================
 * Function declarations — CPU
 * ==================================================================== */
void gba_cpu_init(GBACPU *cpu, GBAMemory *mem);
void gba_install_bios_stubs(GBAMemory *mem);
int  gba_cpu_step(GBACPU *cpu);
void gba_cpu_check_interrupts(GBACPU *cpu);
void gba_cpu_switch_mode(GBACPU *cpu, uint32_t new_mode);
void gba_cpu_raise_irq(GBACPU *cpu);

/* Run multiple steps until at least target_cycles are consumed.
 * Returns the actual number of cycles consumed. */
int  gba_cpu_run(GBACPU *cpu, int target_cycles);

/* ====================================================================
 * Function declarations — Instruction decoders
 * ==================================================================== */
int gba_execute_arm(GBACPU *cpu, uint32_t instruction);
int gba_execute_thumb(GBACPU *cpu, uint16_t instruction);

/* ====================================================================
 * Function declarations — HLE BIOS
 * ==================================================================== */
void gba_hle_swi(GBACPU *cpu, int swi_num);

#endif /* GBA_CORE_H */
