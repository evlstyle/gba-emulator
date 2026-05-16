/*
 * cpu.c — GBA ARM7TDMI CPU core
 *
 * Implements CPU initialization, mode switching, interrupt handling,
 * and the main step/run loop. Translates logic from gba/cpu.pyx.
 *
 * The ARM7TDMI is the GBA's sole processor — a 32-bit RISC core running
 * at 16.78 MHz with two instruction sets (ARM 32-bit, Thumb 16-bit).
 * It uses a 3-stage pipeline: fetch → decode → execute. We simplify this
 * by making PC point to the instruction being executed, then simulating
 * the pipeline offset (+8 for ARM, +4 for Thumb) during execution.
 *
 * Interrupt flow:
 *   1. Hardware sets a bit in IF (Interrupt Flags)
 *   2. gba_cpu_check_interrupts() checks if (IE & IF) != 0
 *   3. If IME=1 and CPSR.I=0, raises IRQ via gba_cpu_raise_irq()
 *   4. CPU enters IRQ mode, branches to BIOS IRQ handler at 0x18
 *   5. BIOS stub calls the game's handler at [0x03007FFC]
 */

#include "gba_core.h"
#include <stdio.h>

/* ====================================================================
 * Initialization
 *
 * Sets up CPU state to match what the real GBA BIOS leaves behind after
 * its startup sequence (logo display, checksum, etc.). We skip all that
 * and jump directly to the ROM entry point at 0x08000000.
 * ==================================================================== */

void gba_cpu_init(GBACPU *cpu, GBAMemory *mem) {
    memset(cpu->regs, 0, sizeof(cpu->regs));
    cpu->cpsr = MODE_SYS | CPSR_I;  /* Start in System mode, IRQs disabled */
    memset(cpu->spsr, 0, sizeof(cpu->spsr));
    memset(cpu->banked_sp, 0, sizeof(cpu->banked_sp));
    memset(cpu->banked_lr, 0, sizeof(cpu->banked_lr));
    memset(cpu->fiq_regs, 0, sizeof(cpu->fiq_regs));
    memset(cpu->usr_regs, 0, sizeof(cpu->usr_regs));

    cpu->regs[REG_SP] = DEFAULT_SP;
    cpu->regs[REG_PC] = ROM_START;

    /* Initialize stack pointers for each mode (same as real BIOS) */
    cpu->banked_sp[0] = DEFAULT_SP;                     /* USR/SYS: 0x03007F00 */
    cpu->banked_sp[gba_mode_bank(MODE_IRQ)] = 0x03007FA0; /* IRQ */
    cpu->banked_sp[gba_mode_bank(MODE_SVC)] = 0x03007FE0; /* SVC */

    cpu->halted = 0;
    cpu->cycles = 0;
    cpu->branched = 0;
    cpu->mem = mem;
}

/* ====================================================================
 * Mode switching
 *
 * The ARM7TDMI has 6 execution modes, each with banked SP and LR.
 * Switching modes requires saving the current SP/LR to the old bank
 * and restoring from the new bank. FIQ additionally banks r8-r12
 * for faster interrupt entry (no need to push/pop 5 extra registers).
 *
 * The mode bits are the low 5 bits of CPSR. This function is called:
 *   - On exception entry (IRQ, SWI, UND)
 *   - On exception return (restoring SPSR to CPSR)
 *   - On explicit MSR writes to CPSR mode bits
 * ==================================================================== */

void gba_cpu_switch_mode(GBACPU *cpu, uint32_t new_mode) {
    uint32_t old_mode = cpu->cpsr & 0x1F;
    int old_bank, new_bank, i;

    if (old_mode == new_mode) {
        cpu->cpsr = (cpu->cpsr & ~0x1F) | new_mode;
        return;
    }

    /* Save current SP/LR to old mode's bank */
    old_bank = gba_mode_bank(old_mode);
    cpu->banked_sp[old_bank] = cpu->regs[REG_SP];
    cpu->banked_lr[old_bank] = cpu->regs[REG_LR];

    /* Handle FIQ r8-r12 banking */
    if (old_mode == MODE_FIQ && new_mode != MODE_FIQ) {
        /* Leaving FIQ: save FIQ r8-r12, restore normal r8-r12 */
        for (i = 0; i < 5; i++) {
            cpu->fiq_regs[i] = cpu->regs[8 + i];
            cpu->regs[8 + i] = cpu->usr_regs[i];
        }
    } else if (old_mode != MODE_FIQ && new_mode == MODE_FIQ) {
        /* Entering FIQ: save normal r8-r12, load FIQ r8-r12 */
        for (i = 0; i < 5; i++) {
            cpu->usr_regs[i] = cpu->regs[8 + i];
            cpu->regs[8 + i] = cpu->fiq_regs[i];
        }
    }

    /* Update CPSR mode bits */
    cpu->cpsr = (cpu->cpsr & ~0x1F) | new_mode;

    /* Load new mode's banked SP/LR */
    new_bank = gba_mode_bank(new_mode);
    cpu->regs[REG_SP] = cpu->banked_sp[new_bank];
    cpu->regs[REG_LR] = cpu->banked_lr[new_bank];
}

/* ====================================================================
 * Install minimal BIOS stubs when no real BIOS is loaded.
 *
 * The IRQ stub at 0x18→0x80 emulates what the real BIOS IRQ handler
 * does: push context, switch to SYS mode, call the game's handler
 * (address stored at [0x03007FFC]), then restore and return from IRQ.
 * ==================================================================== */

static void bios_write32(GBAMemory *mem, uint32_t addr, uint32_t val) {
    mem->bios[addr]     = val & 0xFF;
    mem->bios[addr + 1] = (val >> 8) & 0xFF;
    mem->bios[addr + 2] = (val >> 16) & 0xFF;
    mem->bios[addr + 3] = (val >> 24) & 0xFF;
}

void gba_install_bios_stubs(GBAMemory *mem) {
    /* Only install if BIOS is empty (no real BIOS loaded) */
    if (gba_mem_read32(mem, 0x00000018) != 0)
        return;

    /* 0x18: B 0x80 — IRQ vector, branch to handler at 0x80 */
    bios_write32(mem, 0x18, 0xEA000018);

    /*
     * IRQ handler stub at 0x80:
     *   0x80: STMFD SP!, {R0-R3,R12,LR}   — save context to IRQ stack
     *   0x84: MOV R0, #0x04000000          — R0 = IO base
     *   0x88: SUB LR, LR, #4              — adjust LR for return (IRQ convention)
     *   0x8C: STR LR, [SP, #-4]!          — save adjusted LR  (not needed, but safe)
     *                                        Actually, let's keep it simple:
     *
     * Real BIOS approach: push, read handler from [0x03FFFFFC],
     * call it in IRQ mode, pop, return via SUBS PC, LR, #4.
     */
    bios_write32(mem, 0x80, 0xE92D500F); /* STMFD SP!, {R0-R3,R12,LR} */
    bios_write32(mem, 0x84, 0xE3A00301); /* MOV R0, #0x04000000 */
    bios_write32(mem, 0x88, 0xE5101004); /* LDR R1, [R0, #-4] — R1 = [0x03FFFFFC] = handler */
    bios_write32(mem, 0x8C, 0xE1A0E00F); /* MOV LR, PC — LR = 0x94 (return addr) */
    bios_write32(mem, 0x90, 0xE12FFF11); /* BX R1 — call handler (supports Thumb) */
    bios_write32(mem, 0x94, 0xE8BD500F); /* LDMFD SP!, {R0-R3,R12,LR} */
    bios_write32(mem, 0x98, 0xE25EF004); /* SUBS PC, LR, #4 — return from IRQ */
}

/* ====================================================================
 * Interrupt handling
 *
 * GBA interrupt model (see GBATEK "Interrupt Control"):
 *   IE (0x04000200): bitmask of which IRQ sources are enabled
 *   IF (0x04000202): bitmask of which IRQs are currently pending
 *   IME (0x04000208): master enable (bit 0 must be set for any IRQ)
 *
 * The CPU additionally requires CPSR.I=0 (IRQs not masked) to actually
 * take an interrupt. If halted, any (IE & IF) match wakes the CPU
 * regardless of IME/CPSR.I — it just won't vector to the handler.
 * ==================================================================== */

void gba_cpu_check_interrupts(GBACPU *cpu) {
    uint16_t ime, ie, if_;

    ie  = io_read16(cpu->mem, IO_IE);
    if_ = io_read16(cpu->mem, IO_IF);

    if (ie & if_) {
        cpu->halted = 0;

        ime = io_read16(cpu->mem, IO_IME);
        if ((ime & 1) && !(cpu->cpsr & CPSR_I))
            gba_cpu_raise_irq(cpu);
    }
}

void gba_cpu_raise_irq(GBACPU *cpu) {
    uint32_t handler, first_instr;
    uint16_t ie, if_, served;

    /* Check if a real BIOS IRQ handler is installed (vector at 0x18 is non-zero)
     * AND the game has registered an IRQ handler at [0x03007FFC].
     * If both exist and the handler code is valid, use the standard path
     * (branch to BIOS vector which dispatches to the game's handler).
     * Otherwise fall through to HLE IRQ acknowledgment. */

    if (gba_mem_read32(cpu->mem, VECTOR_IRQ) != 0) {
        handler = gba_mem_read32(cpu->mem, 0x03007FFC);
        if (handler != 0) {
            first_instr = gba_mem_read32(cpu->mem, handler & ~3u);
            if (first_instr != 0) {
                goto standard_irq;
            }
        }
    }

    /* HLE IRQ: when no real BIOS/handler is available, we emulate what the
     * BIOS IRQ handler does: acknowledge pending interrupts by clearing IF
     * bits and writing to the IntrCheck flag at 0x03007FF8 (used by
     * IntrWait/VBlankIntrWait SWI calls to detect completion). */
    ie  = io_read16(cpu->mem, IO_IE);
    if_ = io_read16(cpu->mem, IO_IF);
    served = ie & if_;

    if (served) {
        io_write16_raw(cpu->mem, IO_IF, if_ & ~served);
        {
            uint16_t check = gba_mem_read16(cpu->mem, 0x03007FF8);
            gba_mem_write16(cpu->mem, 0x03007FF8, check | served);
        }
    }
    return;

standard_irq:
    /* Standard IRQ entry — mirrors ARM7TDMI exception behavior:
     *   1. Save CPSR → SPSR_irq
     *   2. Switch to IRQ mode (banks SP/LR)
     *   3. Set LR_irq = return address (PC + 4, accounting for pipeline)
     *   4. Disable IRQs (CPSR.I = 1) and force ARM mode (CPSR.T = 0)
     *   5. Branch to exception vector at 0x00000018
     */
    {
        uint32_t return_addr = (cpu->regs[REG_PC] + 4) & MASK_32;

        /* Save CPSR to SPSR_irq */
        cpu->spsr[gba_mode_bank(MODE_IRQ)] = cpu->cpsr;

        /* Switch to IRQ mode FIRST (banks R13/R14) */
        gba_cpu_switch_mode(cpu, MODE_IRQ);

        /* Now set LR_irq (after mode switch so we write the IRQ bank's LR) */
        cpu->regs[REG_LR] = return_addr;

        cpu->cpsr |= CPSR_I;
        cpu->cpsr &= ~CPSR_T;
        cpu->regs[REG_PC] = VECTOR_IRQ;
    }
}

/* ====================================================================
 * Main step / run loop
 *
 * Each step executes one instruction and returns its cycle cost.
 * The pipeline simulation works as follows:
 *   - Before execution: PC is set to (current_instruction_addr + pipeline_offset)
 *     where pipeline_offset is +8 for ARM, +4 for Thumb
 *   - This means instructions reading PC see "current + 8" (ARM) or
 *     "current + 4" (Thumb), matching real hardware behavior
 *   - After execution: if no branch occurred, PC is reset to next_instruction_addr
 *   - If a branch occurred (cpu->branched=1), PC is left as-is
 * ==================================================================== */

int gba_cpu_step(GBACPU *cpu) {
    uint32_t pc, instruction, pipeline_pc;
    int cycles;

    /* Always check interrupts — they can un-halt the CPU */
    gba_cpu_check_interrupts(cpu);

    if (cpu->halted)
        return 1;

    if (cpu->cpsr & CPSR_T) {
        /* Thumb mode — PC must be halfword-aligned */
        pc = cpu->regs[REG_PC] & ~1u;
        instruction = gba_mem_read16(cpu->mem, pc);

        /* Set pipeline: PC points 2 instructions ahead */
        pipeline_pc = (pc + 4) & MASK_32;
        cpu->regs[REG_PC] = pipeline_pc;
        cpu->branched = 0;

        cycles = gba_execute_thumb(cpu, (uint16_t)instruction);

        /* If no branch taken, advance to next instruction */
        if (!cpu->branched && cpu->regs[REG_PC] == pipeline_pc)
            cpu->regs[REG_PC] = (pc + 2) & MASK_32;
    } else {
        /* ARM mode — PC must be word-aligned */
        pc = cpu->regs[REG_PC] & ~3u;
        instruction = gba_mem_read32(cpu->mem, pc);

        /* Set pipeline: PC points 2 instructions ahead */
        pipeline_pc = (pc + 8) & MASK_32;
        cpu->regs[REG_PC] = pipeline_pc;
        cpu->branched = 0;

        cycles = gba_execute_arm(cpu, instruction);

        /* If no branch taken, advance to next instruction */
        if (!cpu->branched && cpu->regs[REG_PC] == pipeline_pc)
            cpu->regs[REG_PC] = (pc + 4) & MASK_32;
    }

    /* Debug: detect PC going to unmapped memory (silent — use cpu->branched as debug counter) */
#if 0
    {
        uint32_t new_pc = cpu->regs[REG_PC];
        uint32_t region = (new_pc >> 24) & 0xFF;
        if (region != 0x00 && region != 0x02 && region != 0x03 &&
            region != 0x06 && region != 0x08 && region != 0x09 &&
            region != 0x0A && region != 0x0B && region != 0x0C &&
            region != 0x0D) {
            printf("PC CORRUPT: 0x%08X -> 0x%08X (instr=0x%08X at 0x%08X, %s mode)\n",
                   pc, new_pc, instruction, pc,
                   (cpu->cpsr & CPSR_T) ? "Thumb" : "ARM");
            printf("  R0=0x%08X R1=0x%08X R2=0x%08X R3=0x%08X\n",
                   cpu->regs[0], cpu->regs[1], cpu->regs[2], cpu->regs[3]);
            printf("  R12=0x%08X SP=0x%08X LR=0x%08X CPSR=0x%08X\n",
                   cpu->regs[12], cpu->regs[13], cpu->regs[14], cpu->cpsr);
        }
    }
#endif

    cpu->cycles += cycles;
    return cycles;
}

int gba_cpu_run(GBACPU *cpu, int target_cycles) {
    int total = 0;
    while (total < target_cycles) {
        total += gba_cpu_step(cpu);
    }
    return total;
}
