"""New, explicit A2-compatible witness; NOT the historical FPS encoder.

The three states define a multi-template, recursively face-continuous Hilbert-type
ordering. R is the initial state, C completes the supplied A2 path, and S follows
the Skilling convention. No point-specific special case is used.
"""



INITIAL_MAP = (0, 1, 3, 2, 7, 6, 4, 5)
C_ORDER = (5, 1, 0, 2, 3, 7, 6, 4)
# Entries are indexed by emitted digit. Phi maps the physical lower-bit residual
# to the child state's coordinates: out[i] = in[perm[i]] XOR (mask * flip[i]).
S_PHI = (
    ((2, 0, 1), (0, 0, 0)),
    ((1, 0, 2), (0, 0, 0)),
    ((0, 1, 2), (0, 0, 0)),
    ((2, 1, 0), (1, 0, 1)),
    ((2, 1, 0), (0, 0, 0)),
    ((0, 1, 2), (0, 0, 0)),
    ((1, 0, 2), (1, 1, 0)),
    ((2, 0, 1), (1, 1, 0)),
)
C_PHI = (
    ((0, 1, 2), (1, 0, 1)),
    ((2, 0, 1), (1, 1, 0)),
    ((1, 0, 2), (0, 1, 1)),
    ((0, 1, 2), (1, 0, 1)),
    ((0, 1, 2), (0, 0, 0)),
    ((0, 1, 2), (0, 0, 0)),
    ((2, 0, 1), (1, 1, 0)),
    ((1, 0, 2), (1, 1, 0)),
)
GATES = {
    "R": ((0, 0, 0), (1, 0, 0)),
    "C": ((1, 0, 1), (1, 0, 0)),
    "S": ((0, 0, 0), (1, 0, 0)),
}


def octant_bits(raw):
    return (raw >> 2 & 1, raw >> 1 & 1, raw & 1)


def transform(point, perm, flip, mask):
    return tuple(point[perm[i]] ^ (mask if flip[i] else 0) for i in range(3))


def inverse_transform(point, perm, flip, mask):
    result = [0, 0, 0]
    for i in range(3):
        result[perm[i]] = point[i] ^ (mask if flip[i] else 0)
    return tuple(result)


def make_codebook():
    standard_order = tuple(INITIAL_MAP.index(digit) for digit in range(8))
    result = {}
    for state, order, transforms in (("S", standard_order, S_PHI), ("C", C_ORDER, C_PHI)):
        result[state] = [dict(raw_octant=raw, digit=digit, next_state="S",
                              perm=transforms[digit][0], flip=transforms[digit][1])
                         for digit, raw in enumerate(order)]
    result["R"] = [dict(row) for row in result["S"]]
    result["R"][7].update(next_state="C", perm=(1, 0, 2), flip=(1, 1, 0))
    return {state: result[state] for state in ("R", "C", "S")}


CODEBOOK = make_codebook()
BY_RAW = {s: {r["raw_octant"]: r for r in rows} for s, rows in CODEBOOK.items()}
BY_DIGIT = {s: {r["digit"]: r for r in rows} for s, rows in CODEBOOK.items()}


def raw_to_digit(state):
    return tuple(BY_RAW[state][raw]["digit"] for raw in range(8))


def validate_bits(bits):
    if type(bits) is not int or bits < 1:
        raise ValueError("bits must be a positive integer")


def validate_point(point, bits):
    validate_bits(bits)
    if len(point) != 3 or any(type(v) is not int or not 0 <= v < 1 << bits for v in point):
        raise ValueError("point must contain three integers in [0, 2**bits)")


def encode(point, bits, state="R", trace=False):
    validate_point(point, bits)
    if state not in CODEBOOK:
        raise ValueError("unknown state")
    point = tuple(point)
    code, rows = 0, []
    for level in range(bits):
        remaining_bits = bits - 1 - level
        raw = sum(((point[i] >> remaining_bits) & 1) << (2-i) for i in range(3))
        row = BY_RAW[state][raw]
        mask = (1 << remaining_bits) - 1
        residual = tuple(v & mask for v in point)
        next_point = transform(residual, row["perm"], row["flip"], mask)
        if trace:
            rows.append(dict(level=level, state=state, coordinate=point, raw_octant=raw,
                             digit=row["digit"], contribution=row["digit"] << (3*remaining_bits),
                             perm=row["perm"], flip=row["flip"], next_state=row["next_state"],
                             remaining_before_transform=residual, remaining_after_transform=next_point))
        code = code * 8 + row["digit"]
        state, point = row["next_state"], next_point
    return (code, rows) if trace else code


def decode(code, bits, state="R"):
    validate_bits(bits)
    if type(code) is not int or not 0 <= code < 1 << (3*bits):
        raise ValueError("code must be an integer in [0, 2**(3*bits))")
    if state not in CODEBOOK:
        raise ValueError("unknown state")
    stack = []
    for remaining_bits in range(bits-1, -1, -1):
        digit = code >> (3*remaining_bits) & 7
        row = BY_DIGIT[state][digit]
        stack.append((remaining_bits, row))
        state = row["next_state"]
    point = (0, 0, 0)
    for remaining_bits, row in reversed(stack):
        residual = inverse_transform(point, row["perm"], row["flip"], (1 << remaining_bits)-1)
        high = octant_bits(row["raw_octant"])
        point = tuple((high[i] << remaining_bits) + residual[i] for i in range(3))
    return point


def manhattan(a, b):
    return sum(abs(x-y) for x, y in zip(a, b))


def gate_certificate():
    """Finite induction obligations for arbitrary depth, not just a sample test."""
    states = []
    for state, rows in CODEBOOK.items():
        rows = sorted(rows, key=lambda r: r["digit"])
        entries, exits, octants = [], [], []
        for row in rows:
            octant = octant_bits(row["raw_octant"])
            octants.append(octant)
            gates = GATES[row["next_state"]]
            for source, destination in ((gates[0], entries), (gates[1], exits)):
                local = inverse_transform(source, row["perm"], row["flip"], 1)
                destination.append(tuple(2*octant[i]+local[i] for i in range(3)))
        states.append(dict(
            state=state, start_corner=GATES[state][0], end_corner=GATES[state][1],
            raw_octant_order=[r["raw_octant"] for r in rows],
            child_entry_corners_at_side_four=entries, child_exit_corners_at_side_four=exits,
            interface_manhattan_distances=[manhattan(exits[i], entries[i+1]) for i in range(7)],
            start_corner_matches=entries[0] == tuple(3*x for x in GATES[state][0]),
            end_corner_matches=exits[-1] == tuple(3*x for x in GATES[state][1]),
            one_level_face_adjacent=all(manhattan(octants[i], octants[i+1]) == 1 for i in range(7)),
            octants_are_permutation=sorted(r["raw_octant"] for r in rows) == list(range(8)),
            transforms_are_cube_isometries=all(sorted(r["perm"]) == [0, 1, 2] and
                all(v in (0, 1) for v in r["flip"]) for r in rows),
        ))
    passed = all(all(row[k] for k in ("start_corner_matches", "end_corner_matches",
                 "one_level_face_adjacent", "octants_are_permutation", "transforms_are_cube_isometries"))
                 and row["interface_manhattan_distances"] == [1]*7 for row in states)
    return dict(all_passed=passed, states=states)
