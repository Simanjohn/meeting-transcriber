"""Approved word list, user-defined corrections, and meeting suggestions.

Nothing here learns on its own: terms and corrections only change when the user
explicitly adds or approves them.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

# Words we never suggest as names/terms.
STOPWORDS = set(
    """
a about above after again against all am an and any are aren't as at be because been before being below between both but by can can't cannot could couldn't did didn't do does doesn't doing don't down during each few for from further had hadn't has hasn't have haven't having he he'd he'll he's her here here's hers herself him himself his how how's i i'd i'll i'm i've if in into is isn't it it's its itself let's me more most mustn't my myself no nor not of off on once only or other ought our ours ourselves out over own same shan't she she'd she'll she's should shouldn't so some such than that that's the their theirs them themselves then there there's these they they'd they'll they're they've this those through to too under until up very was wasn't we we'd we'll we're we've were weren't what what's when when's where where's which while who who's whom why why's with won't would wouldn't you you'd you'll you're you've your yours yourself yourselves
okay ok yeah yes right well really actually like know think going got get one two three today said say says also still even back thing things something anything everything nothing someone anyone everyone people use used using make made makes take took taken give gave given want wanted need needed look looked looking come came coming go went gone going keep kept tell told ask asked try tried work worked working
will would should could may might must shall
""".split()
)


def _resolve_path(path: str | os.PathLike | None) -> Path:
    if path is not None:
        return Path(path)
    from .paths import get_paths

    return get_paths().wordlist_file


def _normalize_terms(raw: Iterable) -> list[str]:
    terms: list[str] = []
    seen: set[str] = set()
    for item in raw:
        term = str(item).strip()
        if term and term.lower() not in seen:
            seen.add(term.lower())
            terms.append(term)
    return terms


def apply_corrections(
    text: str, terms: Iterable[str], corrections: dict[str, str]
) -> str:
    """Apply only user-approved fixes: explicit corrections + name capitalization."""
    if not text:
        return text
    # 1. Explicit user-approved wrong -> right corrections (longest first)
    for wrong in sorted(corrections.keys(), key=len, reverse=True):
        right = corrections[wrong]
        pattern = r"(?<!\w)" + re.escape(wrong) + r"(?!\w)"
        text = re.sub(pattern, lambda m, r=right: r, text, flags=re.IGNORECASE)
    # 2. Canonical capitalization of approved names/terms (skip risky ones)
    for term in sorted(terms, key=len, reverse=True):
        if not any(ch.isupper() for ch in term):
            continue  # all-lowercase term: don't force casing
        if term.lower() in STOPWORDS:
            continue  # e.g. IT -> it, Will -> will: leave alone
        pattern = r"(?<!\w)" + re.escape(term) + r"(?!\w)"
        text = re.sub(pattern, lambda m, t=term: t, text, flags=re.IGNORECASE)
    return text


def suggest_candidates(
    text: str,
    terms: Iterable[str],
    corrections: dict[str, str],
    min_count: int = 2,
    limit: int = 40,
) -> list[tuple[str, int]]:
    """Find frequent words in the transcript that are not already approved."""
    existing = {t.lower() for t in terms}
    corr_keys = {k.lower() for k in corrections.keys()}
    counts: dict[str, int] = {}
    display: dict[str, str] = {}
    for m in re.finditer(r"[A-Za-z][A-Za-z'’-]*", text or ""):
        w = m.group(0).strip("'’-")
        if len(w) < 3:
            continue
        lw = w.lower()
        if lw in STOPWORDS or lw in existing or lw in corr_keys:
            continue
        counts[lw] = counts.get(lw, 0) + 1
        if lw not in display or (w[0].isupper() and not display[lw][0].isupper()):
            display[lw] = w
    items = [(display[lw], c) for lw, c in counts.items() if c >= min_count]
    items.sort(key=lambda x: (-x[1], x[0].lower()))
    return items[:limit]


@dataclass
class WordList:
    """Approved names/terms plus user-defined wrong -> right corrections."""

    terms: list[str] = field(default_factory=list)
    corrections: dict[str, str] = field(default_factory=dict)

    # ---------- persistence ----------
    @classmethod
    def load(cls, path: str | os.PathLike | None = None) -> "WordList":
        """Load the word list. Missing or malformed files give an empty list."""
        p = _resolve_path(path)
        terms: list[str] = []
        corrections: dict[str, str] = {}
        try:
            if p.exists():
                with open(p, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    raw_terms = data.get("terms", [])
                    raw_corrections = data.get("corrections", {})
                    if isinstance(raw_terms, list):
                        terms = _normalize_terms(raw_terms)
                    if isinstance(raw_corrections, dict):
                        for k, v in raw_corrections.items():
                            ks, vs = str(k).strip(), str(v).strip()
                            if ks and vs:
                                corrections[ks] = vs
        except Exception:
            pass
        return cls(terms=terms, corrections=corrections)

    def save(self, path: str | os.PathLike | None = None) -> None:
        """Write the word list atomically so a crash cannot corrupt it."""
        p = _resolve_path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {"terms": list(self.terms), "corrections": dict(self.corrections)}
        tmp = p.with_name(p.name + ".tmp")
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            os.replace(tmp, p)
        finally:
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass

    # ---------- editing ----------
    def add_term(self, term: str) -> bool:
        term = str(term).strip()
        if not term:
            return False
        if any(t.lower() == term.lower() for t in self.terms):
            return False
        self.terms.append(term)
        return True

    def remove_term(self, term: str) -> bool:
        target = str(term).strip().lower()
        for i, existing in enumerate(self.terms):
            if existing.lower() == target:
                del self.terms[i]
                return True
        return False

    def add_correction(self, wrong: str, right: str) -> bool:
        wrong, right = str(wrong).strip(), str(right).strip()
        if not wrong or not right:
            return False
        self.corrections[wrong] = right
        return True

    def remove_correction(self, wrong: str) -> bool:
        wrong = str(wrong).strip()
        if wrong in self.corrections:
            del self.corrections[wrong]
            return True
        return False

    # ---------- use ----------
    def hotwords(self) -> str | None:
        """String passed to faster-whisper as hotwords (None when empty)."""
        return ", ".join(self.terms) if self.terms else None

    def apply(self, text: str) -> str:
        return apply_corrections(text, self.terms, self.corrections)

    def suggest(
        self, text: str, min_count: int = 2, limit: int = 40
    ) -> list[tuple[str, int]]:
        return suggest_candidates(
            text, self.terms, self.corrections, min_count=min_count, limit=limit
        )

    # ---------- sharing with teammates (JSON) ----------
    def to_dict(self) -> dict:
        return {"terms": list(self.terms), "corrections": dict(self.corrections)}

    @classmethod
    def from_dict(cls, data: object) -> "WordList":
        """Validate a decoded JSON word list, raising ValueError if malformed."""
        if not isinstance(data, dict):
            raise ValueError("The file must contain a JSON object.")
        if "terms" not in data and "corrections" not in data:
            raise ValueError('The file has no "terms" or "corrections" fields.')
        raw_terms = data.get("terms", [])
        raw_corr = data.get("corrections", {})
        if not isinstance(raw_terms, list):
            raise ValueError('"terms" must be a list of words.')
        if not isinstance(raw_corr, dict):
            raise ValueError('"corrections" must be an object of wrong -> right pairs.')
        terms = _normalize_terms(raw_terms)
        corrections: dict[str, str] = {}
        lowered: dict[str, str] = {}
        for key, value in raw_corr.items():
            wrong, right = str(key).strip(), str(value).strip()
            if not wrong or not right or wrong == right:
                continue
            old = lowered.get(wrong.lower())
            if old is not None:
                corrections.pop(old, None)
            corrections[wrong] = right
            lowered[wrong.lower()] = wrong
        return cls(terms=terms, corrections=corrections)

    @classmethod
    def import_json(cls, path: str | os.PathLike) -> "WordList":
        """Read a team word list JSON file; raises ValueError with a clear reason."""
        p = Path(path)
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
        except json.JSONDecodeError as exc:
            raise ValueError(f"That file is not valid JSON ({exc.msg}).") from exc
        except OSError as exc:
            raise ValueError(f"Could not read that file: {exc}") from exc
        return cls.from_dict(data)

    def export_json(self, path: str | os.PathLike) -> None:
        """Write the approved list as shareable JSON (atomically)."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
            os.replace(tmp, p)
        finally:
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass

    def merge(self, other: "WordList") -> tuple[int, int]:
        """Merge another word list in. Returns (new terms, changed corrections)."""
        added_terms = 0
        for term in other.terms:
            if self.add_term(term):
                added_terms += 1
        changed_corr = 0
        for wrong, right in other.corrections.items():
            existing = next(
                (k for k in self.corrections if k.lower() == wrong.lower()), None
            )
            if existing is not None:
                if self.corrections[existing] != right:
                    self.corrections[existing] = right
                    changed_corr += 1
            else:
                if wrong != right:
                    self.corrections[wrong] = right
                    changed_corr += 1
        return added_terms, changed_corr


# ---------- Backwards-compatible helpers (used by the old Tkinter app) ----------
def load_words(
    path: str | os.PathLike | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Load approved terms + corrections from disk."""
    wl = WordList.load(path)
    return wl.terms, wl.corrections


def save_words(
    terms: Iterable[str],
    corrections: dict[str, str],
    path: str | os.PathLike | None = None,
) -> None:
    """Write approved terms + corrections to disk."""
    WordList(terms=list(terms), corrections=dict(corrections)).save(path)


def migrate_legacy_wordlist(paths=None) -> bool:
    """Copy the old prototype's wordlist.json into the new data folder once."""
    if paths is None:
        from .paths import get_paths

        paths = get_paths()
    src = paths.legacy_wordlist_file
    dst = paths.wordlist_file
    if src is None or not Path(src).exists() or dst.exists():
        return False
    wl = WordList.load(src)
    if not wl.terms and not wl.corrections:
        return False
    wl.save(dst)
    return True
