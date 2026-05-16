/*
 * memory.c — GBA memory bus implementation
 *
 * Routes reads/writes to the correct memory region based on address.
 * Translates the Cython gba/memory.pyx to pure C.
 *
 * The GBA address space uses the top byte (bits 24-27) as a region selector:
 *   0x00 = BIOS       0x02 = EWRAM      0x03 = IWRAM      0x04 = IO
 *   0x05 = Palette    0x06 = VRAM        0x07 = OAM
 *   0x08-0x0D = ROM (mirrored across 3 waitstate regions)
 *   0x0E-0x0F = SRAM/Flash (8-bit bus, flash command protocol)
 *
 * IO writes trigger side effects via a callback mechanism — the Cython
 * layer registers a callback to handle DMA transfers, timer reloads, and
 * sound FIFO pushes when their control registers are written.
 *
 * Flash emulation implements the standard JEDEC command sequence used by
 * Sanyo LE26FV10N1TS and similar chips. Games detect save type by attempting
 * the ID command and checking manufacturer/device bytes at offset 0/1.
 */

#include "gba_core.h"
#include <stdio.h>

/* ====================================================================
 * Internal helpers
 * ==================================================================== */

/* Resolve a memory region pointer and masked offset for the given address.
 * Returns a pointer to the start of the region, or NULL for unmapped/IO.
 * Sets *out_offset to the byte offset within the region.
 * Sets *out_offset to (uint32_t)-1 for completely unmapped addresses.
 *
 * The GBA mirrors regions within their natural size (e.g., EWRAM 256KB
 * repeats every 256KB in the 0x02 page). ROM mirrors within rom_size. */
static uint8_t *resolve_region(GBAMemory *mem, uint32_t addr, uint32_t *out_offset) {
    uint32_t page = (addr >> 24) & 0xFF;
    uint32_t offset;

    switch (page) {
    case 0x00:
        *out_offset = addr & (BIOS_SIZE - 1);
        return mem->bios;
    case 0x02:
        *out_offset = addr & (EWRAM_SIZE - 1);
        return mem->ewram;
    case 0x03:
        *out_offset = addr & (IWRAM_SIZE - 1);
        return mem->iwram;
    case 0x04:
        /* IO is handled separately by callers (needs side-effect logic) */
        *out_offset = addr & (IO_SIZE - 1);
        return NULL;
    case 0x05:
        *out_offset = addr & (PALETTE_SIZE - 1);
        return mem->palette;
    case 0x06:
        /* VRAM mirroring: 0x06000000-0x06017FFF is 96KB. Addresses in the
         * 128KB alias (0x18000-0x1FFFF) wrap back to 0x10000-0x17FFF. */
        offset = addr & 0x1FFFF;
        if (offset >= VRAM_SIZE)
            offset -= 0x8000;
        *out_offset = offset;
        return mem->vram;
    case 0x07:
        *out_offset = addr & (OAM_SIZE - 1);
        return mem->oam;
    case 0x08: case 0x09: case 0x0A: case 0x0B:
    case 0x0C: case 0x0D:
        /* ROM: three 32MB mirror regions (Wait State 0/1/2).
         * We don't emulate different waitstates — all ROM accesses are equal. */
        if (mem->rom == NULL || mem->rom_size == 0) {
            *out_offset = (uint32_t)-1;
            return NULL;
        }
        *out_offset = (addr & 0x01FFFFFF) % mem->rom_size;
        return mem->rom;
    case 0x0E: case 0x0F:
        *out_offset = addr & (SRAM_SIZE - 1);
        return mem->sram;
    default:
        *out_offset = (uint32_t)-1;
        return NULL;
    }
}

/* Check if the address page is IO (0x04) */
static inline int is_io_page(uint32_t addr) {
    return ((addr >> 24) & 0xFF) == 0x04;
}

/* Check if the address page is ROM (0x08-0x0D) */
static inline int is_rom_page(uint32_t addr) {
    uint32_t page = (addr >> 24) & 0xFF;
    return page >= 0x08 && page <= 0x0D;
}

/* IO write16 with side-effect handling.
 * Certain IO registers have hardware-triggered behavior on write:
 *   - IF (0x202): write-1-to-clear semantics (acknowledge interrupts)
 *   - DMA (0x0B0-0x0DF): may trigger immediate or scheduled transfers
 *   - Timer (0x100-0x10F): may reload counter or start/stop timer
 *   - FIFO (0x0A0-0x0A7): push audio samples (write-only, no storage in IO array)
 *   - SOUNDCNT_H (0x082): bits 11/15 are self-clearing FIFO reset flags
 */
static void io_do_write16(GBAMemory *mem, uint32_t off, uint16_t val) {
    uint16_t old_val;
    off &= ~1u;  /* Force halfword alignment */

    /* IF register: writing a 1 bit CLEARS that pending interrupt flag.
     * This is how games acknowledge IRQs — see GBATEK "IE, IF" section. */
    if (off == IO_IF) {
        uint16_t current = io_read16(mem, IO_IF);
        io_write16_raw(mem, IO_IF, current & ~val);
        return;
    }

    /* DMA registers: 0x0B0 to 0x0E0 (4 channels, 12 bytes each) */
    if (off >= 0x0B0 && off < 0x0E0) {
        old_val = io_read16(mem, off);
        io_write16_raw(mem, off, val);
        if (mem->io_write_cb) {
            mem->io_write_cb(off, val, old_val, 16, mem->io_write_ctx);
        }
        return;
    }

    /* Timer registers: 0x100-0x10F */
    if (off >= 0x100 && off < 0x110) {
        old_val = io_read16(mem, off);
        io_write16_raw(mem, off, val);
        if (mem->io_write_cb) {
            mem->io_write_cb(off, val, old_val, 16, mem->io_write_ctx);
        }
        return;
    }

    /* Sound FIFO registers: 0x0A0-0x0A3 (FIFO_A), 0x0A4-0x0A7 (FIFO_B) */
    if (off >= 0x0A0 && off < 0x0A8) {
        /* Don't write to IO memory — FIFOs are write-only push buffers */
        if (mem->io_write_cb) {
            mem->io_write_cb(off, val, 0, 16, mem->io_write_ctx);
        }
        return;
    }

    /* SOUNDCNT_H (0x082): bits 11 and 15 are FIFO reset strobes — they
     * auto-clear and should not be stored. Mask = 0x770F preserves volume/
     * enable bits. See GBATEK "SOUNDCNT_H" register layout. */
    if (off == 0x082) {
        old_val = io_read16(mem, off);
        io_write16_raw(mem, off, val & 0x770F);  /* mask out reset bits (11,15) */
        if (mem->io_write_cb) {
            mem->io_write_cb(off, val, old_val, 16, mem->io_write_ctx);
        }
        return;
    }

    /* Default: just write */
    io_write16_raw(mem, off, val);
}

/* IO write8 with side-effect handling.
 * Most 8-bit IO writes just store the byte. Special cases:
 *   - HALTCNT (0x301): halts the CPU until the next interrupt
 *   - IF byte writes: same write-1-to-clear as 16-bit, per-byte
 */
static void io_do_write8(GBAMemory *mem, uint32_t off, uint8_t val) {
    /* HALTCNT — writing any value halts the CPU. The CPU wakes on the
     * next enabled interrupt (checked in gba_cpu_check_interrupts). */
    if (off == IO_HALTCNT) {
        mem->io[off] = val;
        if (mem->cpu) {
            mem->cpu->halted = 1;
        }
        return;
    }

    /* For 8-bit writes to DMA/timer regions, still write and notify */
    if ((off >= 0x0B0 && off < 0x0E0) || (off >= 0x100 && off < 0x110)) {
        uint8_t old_val = mem->io[off];
        mem->io[off] = val;
        if (mem->io_write_cb) {
            mem->io_write_cb(off, val, old_val, 8, mem->io_write_ctx);
        }
        return;
    }

    /* IF register byte writes: write-to-clear the relevant byte */
    if (off == IO_IF || off == IO_IF + 1) {
        uint16_t current = io_read16(mem, IO_IF);
        if (off == IO_IF) {
            current &= ~((uint16_t)val);
        } else {
            current &= ~((uint16_t)val << 8);
        }
        io_write16_raw(mem, IO_IF, current);
        return;
    }

    mem->io[off] = val;
}

/* IO write32 with side-effect handling — split into two 16-bit writes.
 * The GBA hardware processes 32-bit IO writes as two sequential 16-bit
 * writes (low half first), so we mirror that behavior for correctness. */
static void io_do_write32(GBAMemory *mem, uint32_t off, uint32_t val) {
    off &= ~3u;
    io_do_write16(mem, off, (uint16_t)(val & 0xFFFF));
    io_do_write16(mem, off + 2, (uint16_t)((val >> 16) & 0xFFFF));
}

/* ====================================================================
 * Public API
 * ==================================================================== */

void gba_mem_init(GBAMemory *mem) {
    memset(mem->bios, 0, BIOS_SIZE);
    memset(mem->ewram, 0, EWRAM_SIZE);
    memset(mem->iwram, 0, IWRAM_SIZE);
    memset(mem->io, 0, IO_SIZE);
    memset(mem->palette, 0, PALETTE_SIZE);
    memset(mem->vram, 0, VRAM_SIZE);
    memset(mem->oam, 0, OAM_SIZE);
    memset(mem->sram, 0xFF, SRAM_SIZE); /* Flash: erased state = 0xFF (all bits set) */
    mem->rom = NULL;
    mem->rom_size = 0;
    mem->io_write_cb = NULL;
    mem->io_write_ctx = NULL;
    mem->cpu = NULL;

    /* Flash emulation defaults: Sanyo LE26FV10N1TS-28 (64KB).
     * Many commercial games (e.g., Sonic Advance, Pokemon) use this chip.
     * Manufacturer 0x62 = Sanyo, Device 0x13 = 64KB single-bank. */
    mem->flash_mode = 0;
    mem->flash_cmd_step = 0;
    mem->flash_bank = 0;
    mem->flash_mfr = 0x62;  /* Sanyo */
    mem->flash_dev = 0x13;  /* 64KB */

    /* KEYINPUT (0x04000130): active-low, all buttons released = 0x03FF */
    mem->io[0x130] = 0xFF;
    mem->io[0x131] = 0x03;
}

void gba_mem_free(GBAMemory *mem) {
    if (mem->rom) {
        free(mem->rom);
        mem->rom = NULL;
        mem->rom_size = 0;
    }
}

void gba_mem_load_rom(GBAMemory *mem, const uint8_t *data, uint32_t size) {
    if (mem->rom) {
        free(mem->rom);
    }
    mem->rom = (uint8_t *)malloc(size);
    if (mem->rom) {
        memcpy(mem->rom, data, size);
        mem->rom_size = size;
    } else {
        mem->rom_size = 0;
    }
}

void gba_mem_load_bios(GBAMemory *mem, const uint8_t *data, uint32_t size) {
    uint32_t copy_size = size < BIOS_SIZE ? size : BIOS_SIZE;
    memcpy(mem->bios, data, copy_size);
}

/* ---- Reads ----
 * All reads enforce alignment silently (the GBA bus ignores low address bits
 * for 16/32-bit accesses). Unaligned 32-bit LDR is handled at the CPU level
 * with a rotate (ARM7TDMI quirk), not here.
 */

/* Flash read handler for 0x0E region.
 * In normal mode, reads come from SRAM (banked for 128KB chips).
 * In ID mode (entered via 0x90 command), offset 0 returns manufacturer ID
 * and offset 1 returns device ID — this is how games auto-detect flash type. */
static uint8_t flash_read8(GBAMemory *mem, uint32_t addr) {
    uint32_t offset = addr & 0xFFFF;
    if (mem->flash_mode == 1) {
        /* ID mode: return manufacturer/device ID */
        if (offset == 0) return mem->flash_mfr;
        if (offset == 1) return mem->flash_dev;
        return 0;
    }
    return mem->sram[(mem->flash_bank * 0x10000 + offset) & (SRAM_SIZE - 1)];
}

uint8_t gba_mem_read8(GBAMemory *mem, uint32_t addr) {
    uint32_t offset;
    uint32_t page = (addr >> 24) & 0xFF;

    if (is_io_page(addr)) {
        offset = addr & (IO_SIZE - 1);
        return mem->io[offset];
    }

    /* Flash/SRAM region */
    if (page == 0x0E || page == 0x0F) {
        return flash_read8(mem, addr);
    }

    uint8_t *region = resolve_region(mem, addr, &offset);
    if (region == NULL || offset == (uint32_t)-1)
        return 0;
    return region[offset];
}

uint16_t gba_mem_read16(GBAMemory *mem, uint32_t addr) {
    uint32_t offset;
    addr &= ~1u;

    if (is_io_page(addr)) {
        offset = addr & (IO_SIZE - 1);
        return io_read16(mem, offset);
    }

    uint8_t *region = resolve_region(mem, addr, &offset);
    if (region == NULL || offset == (uint32_t)-1)
        return 0;
    return (uint16_t)(region[offset] | (region[offset + 1] << 8));
}

uint32_t gba_mem_read32(GBAMemory *mem, uint32_t addr) {
    uint32_t offset;
    addr &= ~3u;

    if (is_io_page(addr)) {
        offset = addr & (IO_SIZE - 1);
        return io_read32(mem, offset);
    }

    uint8_t *region = resolve_region(mem, addr, &offset);
    if (region == NULL || offset == (uint32_t)-1)
        return 0;
    return (uint32_t)(region[offset]
         | (region[offset + 1] << 8)
         | (region[offset + 2] << 16)
         | (region[offset + 3] << 24));
}

/* ---- Writes ----
 * ROM region writes are silently ignored (read-only cartridge bus).
 * Flash/SRAM writes go through the flash command state machine.
 */

/* Flash write handler for 0x0E region.
 *
 * Implements the JEDEC-standard flash command protocol:
 *   1. Write 0xAA to 0x5555 (cmd_step 0→1)
 *   2. Write 0x55 to 0x2AAA (cmd_step 1→2)
 *   3. Write command byte to 0x5555 (cmd_step 2→execute)
 *
 * Commands: 0x90=enter ID, 0xF0=reset, 0x80=erase prepare,
 *           0x10=chip erase, 0x30=sector erase, 0xA0=write byte,
 *           0xB0=bank switch (128KB chips only).
 *
 * See GBATEK "GBA Cart Backup - Flash ROM" for full protocol details.
 */
static void flash_write8(GBAMemory *mem, uint32_t addr, uint8_t val) {
    uint32_t offset = addr & 0xFFFF;

    /* Single byte write mode */
    if (mem->flash_mode == 3) {
        mem->sram[(mem->flash_bank * 0x10000 + offset) & (SRAM_SIZE - 1)] = val;
        mem->flash_mode = 0;
        mem->flash_cmd_step = 0;
        return;
    }

    /* Bank switch mode */
    if (mem->flash_mode == 4 && offset == 0x0000) {
        mem->flash_bank = val & 1;
        mem->flash_mode = 0;
        mem->flash_cmd_step = 0;
        return;
    }

    /* Command sequence detection */
    if (offset == 0x5555 && mem->flash_cmd_step == 0 && val == 0xAA) {
        mem->flash_cmd_step = 1;
        return;
    }
    if (offset == 0x2AAA && mem->flash_cmd_step == 1 && val == 0x55) {
        mem->flash_cmd_step = 2;
        return;
    }
    if (offset == 0x5555 && mem->flash_cmd_step == 2) {
        /* Execute command */
        switch (val) {
        case 0x90: /* Enter ID mode */
            mem->flash_mode = 1;
            break;
        case 0xF0: /* Exit ID mode / reset */
            mem->flash_mode = 0;
            break;
        case 0x80: /* Erase prepare */
            mem->flash_mode = 2;
            break;
        case 0x10: /* Erase entire chip (after 0x80 prepare) */
            if (mem->flash_mode == 2) {
                memset(mem->sram, 0xFF, SRAM_SIZE);
                mem->flash_mode = 0;
            }
            break;
        case 0xA0: /* Write single byte */
            mem->flash_mode = 3;
            break;
        case 0xB0: /* Bank switch (128KB flash) */
            mem->flash_mode = 4;
            break;
        default:
            mem->flash_mode = 0;
            break;
        }
        mem->flash_cmd_step = 0;
        return;
    }

    /* Sector erase (4KB sectors, command sent to sector base after erase prepare) */
    if (mem->flash_mode == 2 && mem->flash_cmd_step == 2 && val == 0x30) {
        uint32_t sector_base = (mem->flash_bank * 0x10000 + (offset & 0xF000)) & (SRAM_SIZE - 1);
        memset(&mem->sram[sector_base], 0xFF, 0x1000);
        mem->flash_mode = 0;
        mem->flash_cmd_step = 0;
        return;
    }

    /* Direct 0xF0 reset (can be sent without command sequence) */
    if (val == 0xF0) {
        mem->flash_mode = 0;
        mem->flash_cmd_step = 0;
        return;
    }

    mem->flash_cmd_step = 0;
}

void gba_mem_write8(GBAMemory *mem, uint32_t addr, uint8_t val) {
    uint32_t offset;
    uint32_t page = (addr >> 24) & 0xFF;

    if (is_io_page(addr)) {
        offset = addr & (IO_SIZE - 1);
        io_do_write8(mem, offset, val);
        return;
    }

    if (is_rom_page(addr))
        return;

    /* Flash/SRAM region */
    if (page == 0x0E || page == 0x0F) {
        flash_write8(mem, addr, val);
        return;
    }

    uint8_t *region = resolve_region(mem, addr, &offset);
    if (region == NULL || offset == (uint32_t)-1)
        return;
    region[offset] = val;
}

void gba_mem_write16(GBAMemory *mem, uint32_t addr, uint16_t val) {
    uint32_t offset;
    addr &= ~1u;
    val &= 0xFFFF;

    if (is_io_page(addr)) {
        offset = addr & (IO_SIZE - 1);
        io_do_write16(mem, offset, val);
        return;
    }

    if (is_rom_page(addr))
        return;

    uint8_t *region = resolve_region(mem, addr, &offset);
    if (region == NULL || offset == (uint32_t)-1)
        return;
    region[offset] = val & 0xFF;
    region[offset + 1] = (val >> 8) & 0xFF;
}

void gba_mem_write32(GBAMemory *mem, uint32_t addr, uint32_t val) {
    uint32_t offset;
    addr &= ~3u;

    if (is_io_page(addr)) {
        offset = addr & (IO_SIZE - 1);
        io_do_write32(mem, offset, val);
        return;
    }

    if (is_rom_page(addr))
        return;

    uint8_t *region = resolve_region(mem, addr, &offset);
    if (region == NULL || offset == (uint32_t)-1)
        return;
    region[offset] = val & 0xFF;
    region[offset + 1] = (val >> 8) & 0xFF;
    region[offset + 2] = (val >> 16) & 0xFF;
    region[offset + 3] = (val >> 24) & 0xFF;
}
