"""Prefix checks for the single-component SMILES alphabet used by this project.

This inexpensive state machine only rejects impossible prefixes or endings.
RDKit is the authority on chemistry, valence, aromaticity, and the final domain.
"""

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Prefix:
    # Atom serials start at 1. A branch stores the atom to return to.
    current: int = 0
    atoms: int = 0
    heavy: int = 0
    branches: tuple = ()
    rings: tuple = ()
    closed: int = 0
    bracket: str = ""  # raw content starting with "[" until the matching "]"
    last: str = "start"  # start / atom / branch / bond
    suffix: str = ""  # allow l after C and r after B, also across token boundaries

    def complete(self, rules):
        return (
            self.last == "atom"
            and not self.branches
            and not self.bracket
            and not self.rings
            and self.closed >= rules["min_rings"]
            and rules["min_heavy"] <= self.heavy <= rules["max_heavy"]
        )

    def advance(self, token, rules, free_chars):
        """Consume the whole token atomically. free_chars is the space left *after* it."""
        if free_chars < 0:
            return None
        cur, atoms, heavy = self.current, self.atoms, self.heavy
        branches, rings = list(self.branches), dict(self.rings)
        closed, bracket, last, suffix = self.closed, self.bracket, self.last, self.suffix
        for ch in token:
            tail, suffix = suffix, ""
            if bracket:
                if ch == "]":
                    weight = _bracket_atom(bracket[1:])
                    if weight is None:
                        return None
                    bracket = ""
                elif ch in "[]()=#/\\":
                    return None
                else:
                    bracket += ch
                    continue
            elif ch == "[":
                bracket = "["
                continue
            elif ch in "lr":
                if ch != tail:
                    return None
                continue
            elif ch == "(":
                if last != "atom":
                    return None
                branches.append(cur)
                last = "branch"
                continue
            elif ch == ")":
                if not branches or last != "atom":
                    return None
                cur = branches.pop()
                continue
            elif ch in "-=#/\\":
                if last not in ("atom", "branch"):
                    return None
                last = "bond"
                continue
            elif ch.isdigit():
                if last not in ("atom", "bond") or not cur:
                    return None
                if ch in rings:
                    if rings.pop(ch) == cur:
                        return None
                    closed += 1
                else:
                    rings[ch] = cur
                last = "atom"
                continue
            elif ch in "BCNOPSFIcnosp":
                weight = 1
                suffix = "l" if ch == "C" else "r" if ch == "B" else ""
            else:
                return None
            atoms += 1
            heavy += weight
            if heavy > rules["max_heavy"]:
                return None
            cur, last = atoms, "atom"
        # A ring needs a second label. An unopened ring needs two. Never invent closing text.
        pending = len(rings) + 2 * max(0, rules["min_rings"] - closed - len(rings))
        remaining = len(branches) + pending + int(bool(bracket))
        remaining += max(0, rules["min_heavy"] - heavy - int(bool(bracket)))
        if remaining > free_chars:
            return None
        return Prefix(
            cur, atoms, heavy, tuple(branches), tuple(rings.items()), closed, bracket, last, suffix
        )


@lru_cache(maxsize=4096)
def _bracket_atom(body):
    # Charge, stereochemistry, isotope and implicit H counts are not ring numbers.
    symbol = body.lstrip("0123456789")
    if not symbol or symbol[0] not in "BCNOPSFIHcnosp":
        return None
    return int(symbol[0] != "H")
