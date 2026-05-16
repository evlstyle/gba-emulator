"""GBA timer system — 4 cascadable 16-bit timers."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .constants import IRQ_TIMER0, TIMER_PRESCALERS

if TYPE_CHECKING:
    from .io_registers import IoRegisters

_IRQ_FLAGS = [
    IRQ_TIMER0,
    IRQ_TIMER0 << 1,
    IRQ_TIMER0 << 2,
    IRQ_TIMER0 << 3,
]


class _Timer:
    __slots__ = ('counter', 'reload', 'control', 'prescaler_counter')

    def __init__(self) -> None:
        self.counter: int = 0
        self.reload: int = 0
        self.control: int = 0
        self.prescaler_counter: int = 0


class Timers:
    """Manages the four GBA hardware timers."""

    def __init__(self) -> None:
        self.timers = [_Timer() for _ in range(4)]
        self.io: IoRegisters | None = None

    # -- Query helpers ---------------------------------------------------------

    def enabled(self, timer_id: int) -> bool:
        return bool(self.timers[timer_id].control & (1 << 7))

    def _cascade(self, timer_id: int) -> bool:
        return bool(self.timers[timer_id].control & (1 << 2))

    def _irq_enabled(self, timer_id: int) -> bool:
        return bool(self.timers[timer_id].control & (1 << 6))

    def _prescaler(self, timer_id: int) -> int:
        return TIMER_PRESCALERS[self.timers[timer_id].control & 3]

    # -- Control writes --------------------------------------------------------

    def write_control(self, timer_id: int, value: int, old_value: int) -> None:
        """Called when TMxCNT_H is written."""
        tm = self.timers[timer_id]
        old_enable = (old_value >> 7) & 1
        new_enable = (value >> 7) & 1
        tm.control = value

        if new_enable and not old_enable:
            # 0→1: reload counter and reset prescaler
            tm.counter = tm.reload
            tm.prescaler_counter = 0

    def write_reload(self, timer_id: int, value: int) -> None:
        """Called when TMxCNT_L is written (sets reload value, not counter)."""
        self.timers[timer_id].reload = value & 0xFFFF

    # -- Tick ------------------------------------------------------------------

    def tick(self, cycles: int) -> None:
        """Advance all non-cascade timers by *cycles* CPU cycles."""
        for tid in range(4):
            if not self.enabled(tid):
                continue
            if self._cascade(tid):
                continue  # cascade timers only tick on previous overflow
            self._tick_timer(tid, cycles)

    def _tick_timer(self, timer_id: int, cycles: int) -> None:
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

    def _handle_overflow(self, timer_id: int, raw_value: int) -> int:
        """Process overflows, returns the number of overflow events."""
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

        return overflows

    def _cascade_tick(self, timer_id: int, ticks: int) -> None:
        """Increment a cascade timer by *ticks* (from previous timer overflow)."""
        if timer_id > 3:
            return
        if not self.enabled(timer_id) or not self._cascade(timer_id):
            return

        tm = self.timers[timer_id]
        new_val = tm.counter + ticks
        if new_val > 0xFFFF:
            overflows = self._handle_overflow(timer_id, new_val)
            if timer_id < 3:
                self._cascade_tick(timer_id + 1, overflows)
        else:
            tm.counter = new_val
