# cython: boundscheck=False, wraparound=False, cdivision=True
"""GBA timer system — 4 cascadable 16-bit timers.

The GBA has 4 hardware timers (TM0-TM3).  Each timer is a 16-bit up-counter
that overflows from 0xFFFF → reload value and optionally fires an IRQ.

Key features (see GBATEK "GBA Timers"):
  - Prescaler: divides the 16.78 MHz clock by 1/64/256/1024
  - Cascade: when enabled, timer only increments on previous timer's overflow
  - IRQ: optional interrupt on overflow
  - APU binding: Timer 0/1 overflows drive Direct Sound FIFO sample consumption

Deferred APU dispatch (_pending_apu_t0/_pending_apu_t1):
  Timer overflow handling is done in a cdef chain (_tick_timer → _handle_overflow
  → _cascade_tick).  Calling apu.on_timer_overflow() from within this chain
  would require cpdef (Python dispatch), which breaks the cdef-only fast path.
  Instead, we accumulate overflow counts in _pending_apu_t0/t1 during the cdef
  chain, then dispatch them to the APU at the end of tick() where cpdef is safe.
"""

cimport cython

from .constants import IRQ_TIMER0, TIMER_PRESCALERS

# IRQ flag bits for each timer (Timer0 = bit 3 of IF, Timer1 = bit 4, etc.)
_IRQ_FLAGS = [
    IRQ_TIMER0,
    IRQ_TIMER0 << 1,
    IRQ_TIMER0 << 2,
    IRQ_TIMER0 << 3,
]


cdef class _Timer:
    cdef public unsigned int counter, reload, control, prescaler_counter

    def __init__(self):
        self.counter = 0
        self.reload = 0
        self.control = 0
        self.prescaler_counter = 0


cdef class Timers:
    """Manages the four GBA hardware timers.

    Each timer has:
      - counter: current 16-bit value (counts up)
      - reload: value loaded into counter on overflow or enable 0→1
      - control: prescaler (bits 0-1), cascade (bit 2), IRQ (bit 6), enable (bit 7)
      - prescaler_counter: sub-tick accumulator for fractional prescaler division
    """
    cdef public list timers
    cdef public object io   # CMemory or IoRegisters — for writing counter back and IRQs
    cdef public object apu  # APU — receives overflow notifications for sound playback
    # Pending APU overflows — accumulated during the cdef tick chain and
    # dispatched at the end of tick().  This avoids calling cpdef methods
    # (apu.on_timer_overflow) from within a pure cdef call chain.
    cdef int _pending_apu_t0
    cdef int _pending_apu_t1

    def __init__(self):
        self.timers = [_Timer() for _ in range(4)]
        self.io = None
        self.apu = None
        self._pending_apu_t0 = 0
        self._pending_apu_t1 = 0

    # -- Query helpers ---------------------------------------------------------

    cdef bint _enabled(self, int timer_id):
        return (self.timers[timer_id].control & (1 << 7)) != 0

    cpdef bint enabled(self, int timer_id):
        return self._enabled(timer_id)

    cdef bint _cascade(self, int timer_id):
        return (self.timers[timer_id].control & (1 << 2)) != 0

    cdef bint _irq_enabled(self, int timer_id):
        return (self.timers[timer_id].control & (1 << 6)) != 0

    cdef unsigned int _prescaler(self, int timer_id):
        return TIMER_PRESCALERS[self.timers[timer_id].control & 3]

    # -- Control writes --------------------------------------------------------

    cpdef write_control(self, int timer_id, unsigned int value, unsigned int old_value):
        """Called when TMxCNT_H is written."""
        cdef unsigned int old_enable, new_enable

        tm = self.timers[timer_id]
        old_enable = (old_value >> 7) & 1
        new_enable = (value >> 7) & 1
        tm.control = value

        if new_enable and not old_enable:
            # 0→1: reload counter and reset prescaler
            tm.counter = tm.reload
            tm.prescaler_counter = 0

    cpdef write_reload(self, int timer_id, unsigned int value):
        """Called when TMxCNT_L is written (sets reload value, not counter)."""
        self.timers[timer_id].reload = value & 0xFFFF

    # -- Tick ------------------------------------------------------------------

    cpdef tick(self, int cycles):
        """Advance all non-cascade timers by *cycles* CPU cycles.

        Cascade timers are not driven by the system clock directly — they only
        increment when the previous timer overflows (handled by _cascade_tick).
        After ticking all timers, we dispatch any accumulated APU overflow
        counts.  This two-phase approach keeps the inner loop in pure cdef.
        """
        cdef int tid

        for tid in range(4):
            if not self._enabled(tid):
                continue
            if self._cascade(tid):
                continue  # cascade timers only tick on previous overflow
            self._tick_timer(tid, cycles)

        # Dispatch accumulated APU overflows (outside cdef chain so we can
        # call the cpdef on_timer_overflow method safely)
        if self.apu is not None:
            if self._pending_apu_t0 > 0:
                self.apu.on_timer_overflow(0, self._pending_apu_t0)
                self._pending_apu_t0 = 0
            if self._pending_apu_t1 > 0:
                self.apu.on_timer_overflow(1, self._pending_apu_t1)
                self._pending_apu_t1 = 0

    cdef void _tick_timer(self, int timer_id, int cycles):
        cdef unsigned int prescaler, ticks, new_val
        cdef int overflows

        tm = self.timers[timer_id]
        prescaler = self._prescaler(timer_id)

        tm.prescaler_counter += cycles
        ticks = tm.prescaler_counter // prescaler
        tm.prescaler_counter %= prescaler

        if ticks == 0:
            return

        new_val = tm.counter + ticks
        if new_val > 0xFFFF:
            overflows = self._handle_overflow(timer_id, new_val)
            # Cascade to next timer
            if timer_id < 3 and overflows > 0:
                self._cascade_tick(timer_id + 1, overflows)
        else:
            tm.counter = new_val

        # Write counter back to IO so game reads see current value
        if self.io is not None:
            self.io.io_write_raw16(0x100 + timer_id * 4, tm.counter & 0xFFFF)

    cdef int _handle_overflow(self, int timer_id, unsigned int raw_value):
        """Process overflows, returns the number of overflow events.

        When counter exceeds 0xFFFF, it wraps: counter = reload + (excess % range).
        Multiple overflows can occur in a single tick if the prescaler yields
        many ticks at once (e.g., very low reload values like 0xFFFF give
        range=1, meaning every tick is an overflow).
        """
        cdef unsigned int reload, range_size, excess
        cdef int overflows

        tm = self.timers[timer_id]
        reload = tm.reload
        range_size = 0x10000 - reload
        if range_size == 0:
            range_size = 1  # edge case: reload == 0x10000 treated as 1-tick range

        excess = raw_value - 0x10000
        overflows = 1 + excess // range_size
        tm.counter = reload + (excess % range_size)

        if self._irq_enabled(timer_id) and self.io is not None:
            self.io.request_interrupt(_IRQ_FLAGS[timer_id])

        # Accumulate APU overflows for deferred dispatch.
        # Only timers 0 and 1 can drive Direct Sound (per SOUNDCNT_H bits 10/14).
        if timer_id == 0:
            self._pending_apu_t0 += overflows
        elif timer_id == 1:
            self._pending_apu_t1 += overflows

        return overflows

    cdef void _cascade_tick(self, int timer_id, int ticks):
        """Increment a cascade timer by *ticks* (from previous timer overflow)."""
        cdef unsigned int new_val
        cdef int overflows

        if timer_id > 3:
            return
        if not self._enabled(timer_id) or not self._cascade(timer_id):
            return

        tm = self.timers[timer_id]
        new_val = tm.counter + ticks
        if new_val > 0xFFFF:
            overflows = self._handle_overflow(timer_id, new_val)
            if timer_id < 3:
                self._cascade_tick(timer_id + 1, overflows)
        else:
            tm.counter = new_val

        # Write counter back to IO
        if self.io is not None:
            self.io.io_write_raw16(0x100 + timer_id * 4, tm.counter & 0xFFFF)
