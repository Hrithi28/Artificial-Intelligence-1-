"""Camera-free tests: build synthetic 21-point hands and check the classifier. Run: python test_gestures.py"""

from gestures import (classify, fingers_up, GestureDebouncer,
                      MOVE, LEFT_CLICK, RIGHT_CLICK, SCROLL, DOUBLE_CLICK, IDLE)

# (dx, dy) of each finger's MCP relative to the wrist; y is negative = up the frame
MCP = {"index": (-70, -300), "middle": (0, -320), "ring": (60, -300), "pinky": (110, -250)}
BASE = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}


def make_hand(up=(), pinch=None, origin=(320, 420), rotate=False):
    """Create 21 landmarks. `up` = fingers extended; `pinch` = 'index'/'middle' puts the thumb tip on that tip."""
    ox, oy = origin
    lm = [None] * 21
    lm[0] = (ox, oy)
    for name, base in BASE.items():
        mx, my = MCP[name]
        extended = name in up
        steps = [(0, 0), (0, -100), (0, -170), (0, -240)] if extended else [(0, 0), (0, -80), (0, -30), (0, 0)]
        for i, (sx, sy) in enumerate(steps):
            lm[base + i] = (ox + mx + sx, oy + my + sy)
    # thumb: 1..4
    lm[1], lm[2], lm[3], lm[4] = (ox - 60, oy - 60), (ox - 130, oy - 130), (ox - 180, oy - 190), (ox - 220, oy - 240)
    if pinch:
        tx, ty = lm[BASE[pinch] + 3]
        lm[4] = (tx + 8, ty + 8)
    if rotate:  # rotate 90 degrees: classification must not depend on hand orientation
        lm = [(ox - (y - oy), oy + (x - ox)) for x, y in lm]
    return lm


def check(name, got, expected):
    status = "PASS" if got == expected else "FAIL"
    print(f"{status}  {name:<34} -> {got}")
    assert got == expected, f"{name}: expected {expected}, got {got}"


if __name__ == "__main__":
    check("index finger only", classify(make_hand(up=("index",))), MOVE)
    check("thumb+index pinch", classify(make_hand(up=("middle", "ring", "pinky"), pinch="index")), LEFT_CLICK)
    check("thumb+middle pinch", classify(make_hand(up=("index", "ring", "pinky"), pinch="middle")), RIGHT_CLICK)
    check("index+middle (V sign)", classify(make_hand(up=("index", "middle"))), SCROLL)
    check("index+middle+ring", classify(make_hand(up=("index", "middle", "ring"))), DOUBLE_CLICK)
    check("fist", classify(make_hand(up=())), IDLE)
    check("open palm", classify(make_hand(up=("index", "middle", "ring", "pinky"))), IDLE)
    check("MOVE when hand rotated 90 deg", classify(make_hand(up=("index",), rotate=True)), MOVE)
    check("MOVE when hand is far away (small)",
          classify([(320 + (x - 320) * 0.4, 240 + (y - 240) * 0.4) for x, y in make_hand(up=("index",))]), MOVE)

    ups = fingers_up(make_hand(up=("index", "ring")))
    check("fingers_up map", (ups["index"], ups["middle"], ups["ring"], ups["pinky"]), (True, False, True, False))

    d = GestureDebouncer(frames=3)
    seq = [d.update(g) for g in [MOVE, MOVE, LEFT_CLICK, MOVE, MOVE, MOVE, MOVE]]
    check("debouncer ignores 1-frame flicker", seq, [IDLE, IDLE, IDLE, IDLE, IDLE, MOVE, MOVE])
    print("\nAll gesture tests passed.")
