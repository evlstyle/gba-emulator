"""GBA joypad input handler.

Maps keyboard input (via pygame) to the GBA KEYINPUT register (0x04000130).
Bits are active-low: 0 = pressed, 1 = released.

Bit layout:
  0: A      1: B       2: Select  3: Start
  4: Right  5: Left    6: Up      7: Down
  8: R      9: L
"""

from pygame.locals import (
    K_z, K_x, K_RETURN, K_BACKSPACE,
    K_RIGHT, K_LEFT, K_UP, K_DOWN,
    K_a, K_s,
)

# Map pygame key constants to GBA KEYINPUT bit positions
_KEY_MAP: dict[int, int] = {
    K_z:         0,   # A
    K_x:         1,   # B
    K_BACKSPACE: 2,   # Select
    K_RETURN:    3,   # Start
    K_RIGHT:     4,   # Right
    K_LEFT:      5,   # Left
    K_UP:        6,   # Up
    K_DOWN:      7,   # Down
    K_s:         8,   # R shoulder
    K_a:         9,   # L shoulder
}


class Input:
    """Translates keyboard events into the GBA KEYINPUT register value."""

    def __init__(self) -> None:
        # All 10 button bits set to 1 (released) — active-low
        self.key_state: int = 0x03FF

    def key_down(self, pygame_key: int) -> None:
        """Handle a key-press event. Clears the corresponding bit (active-low)."""
        bit = _KEY_MAP.get(pygame_key)
        if bit is not None:
            self.key_state &= ~(1 << bit)

    def key_up(self, pygame_key: int) -> None:
        """Handle a key-release event. Sets the corresponding bit (active-low)."""
        bit = _KEY_MAP.get(pygame_key)
        if bit is not None:
            self.key_state |= (1 << bit)

    @property
    def keyinput(self) -> int:
        """Current value of the KEYINPUT register (read-only on real hardware)."""
        return self.key_state
