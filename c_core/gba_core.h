/*
 * gba_core.h — GBA emulator C core header
 *
 * Defines structures and function declarations for the CPU, memory bus,
 * ARM/Thumb decoders, and HLE BIOS. Used by Cython wrapper.
 */
#ifndef GBA_CORE_H
#define GBA_CORE_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ====================================================================
 * Constants
 * ==================================================================== */

/* CPU Modes */
#define MODE_USR 0x10
#define MODE_FIQ 0x11
#define MODE_IRQ 0x12
#define MODE_SVC 0x13
#define MODE_ABT 0x17
#define MODE_UND 0x1B
#define MODE_SYS 0x1F

/* Register indices */
#define REG_SP 13
#define REG_LR 14
#define REG_PC 15

/* CPSR flag masks */
#define CPSR_N (1u << 31)
#define CPSR_Z (1u << 30)
#define CPSR_C (1u << 29)
#define CPSR_V (1u << 28)
#define CPSR_I (1u << 7)
#define CPSR_F (1u << 6)
#define CPSR_T (1u << 5)

/* Memory region sizes */
#define BIOS_SIZE    0x4000     /* 16 KB */
#define EWRAM_SIZE   0x40000    /* 256 KB */
#define IWRAM_SIZE   0x8000     /* 32 KB */
#define IO_SIZE      0x400      /* 1 KB */
#define PALETTE_SIZE 0x400      /* 1 KB */
#define VRAM_SIZE    0x18000    /* 96 KB */
#define OAM_SIZE     0x400      /* 1 KB */
#define SRAM_SIZE    0x10000    /* 64 KB */

/* Exception vectors */
#define VECTOR_RESET 0x00
#define VECTOR_UND   0x04
#define VECTOR_SWI   0x08
#define VECTOR_IRQ   0x18

/* IO register offsets (relative to 0x04000000) */
#define IO_KEYINPUT 0x130
#define IO_IE       0x200
#define IO_IF       0x202
#define IO_IME      0x208
#define IO_HALTCNT  0x301

/* DMA register offsets */
#define IO_DMA0SAD   0x0B0
#define IO_DMA0CNT_H 0x0BA
#define DMA_BLOCK_SIZE 12

/* Timer register offsets */
#define IO_TM0CNT_L  0x100
#define IO_TM0CNT_H  0x102

/* Defaults */
#define DEFAULT_SP   0x03007F00
#define ROM_START    0x08000000
#define MASK_32      0xFFFFFFFF

/* Number of banked mode slots:
 * 0=USR/SYS, 1=FIQ, 2=IRQ, 3=SVC, 4=ABT, 5=UND */
#define NUM_BANKS 6

/* ====================================================================
 * Callback type for IO writes that need side effects (DMA/timer)
 * ==================================================================== */
typedef void (*io_write_cb_t)(uint32_t offset, uint32_t val, uint32_t old_val, int width, void *ctx);

/* ====================================================================
 * Memory structure
 * ==================================================================== */
typedef struct GBAMemory {
    uint8_t bios[BIOS_SIZE];
    uint8_t ewram[EWRAM_SIZE];
    uint8_t iwram[IWRAM_SIZE];
    uint8_t io[IO_SIZE];
    uint8_t palette[PALETTE_SIZE];
    uint8_t vram[VRAM_SIZE];
    uint8_t oam[OAM_SIZE];
    uint8_t sram[SRAM_SIZE];
    uint8_t *rom;
    uint32_t rom_size;

    /* Flash emulation state */
    int flash_mode;       /* 0=normal, 1=id_mode, 2=erase, 3=write_byte, 4=bank_switch */
    int flash_cmd_step;   /* command sequence step (0, 1, 2) */
    int flash_bank;       /* current 64KB bank (0 or 1 for 128KB flash) */
    uint8_t flash_mfr;    /* manufacturer ID */
    uint8_t flash_dev;    /* device ID */

    /* Callback for special IO writes (DMA control, timer control) */
    io_write_cb_t io_write_cb;
    void *io_write_ctx;

    /* Pointer back to CPU (for HALTCNT writes) */
    struct GBACPU *cpu;
} GBAMemory;

/* ====================================================================
 * CPU structure
 * ==================================================================== */
typedef struct GBACPU {
    uint32_t regs[16];
    uint32_t cpsr;
    uint32_t spsr[NUM_BANKS];
    uint32_t banked_sp[NUM_BANKS];
    uint32_t banked_lr[NUM_BANKS];
    uint32_t fiq_regs[5];   /* Banked r8-r12 for FIQ mode */
    uint32_t usr_regs[5];   /* Banked r8-r12 for non-FIQ modes */

    int halted;
    int cycles;
    int branched;  /* set by instruction handlers when PC is explicitly modified */

    GBAMemory *mem;
} GBACPU;

/* ====================================================================
 * Inline helpers
 * ==================================================================== */

/* Map CPU mode to bank index */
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

/* Sign-extend a value */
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
