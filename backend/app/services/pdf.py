"""A small, dependency-free PDF writer.

Why this exists instead of reportlab: Skyguard has to run on an air-gapped
machine, and a mission report is text plus a simple vector map - headings,
paragraphs, tables, polylines and markers. All of that is expressible with the
fourteen fonts every PDF reader already has built in, so no font embedding and
no third-party library are needed. One fewer large dependency to ship offline,
and the output is a plain, uncompressed PDF that any reader opens.

What it deliberately does NOT do: images, transparency, compression, Unicode
beyond WinAnsi (text is encoded to cp1252; anything outside it becomes "?").
If a report ever needs a photographic map tile, that is the point to reach for
a real library - not before.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

A4_WIDTH = 595.28
A4_HEIGHT = 841.89

#: Character widths in 1/1000 of the font size, for codes 32..126. Taken from
#: the standard Adobe metrics so wrapping is measured, not guessed.
_HELVETICA = (
    "278 278 355 556 556 889 667 191 333 333 389 584 278 333 278 278 "
    "556 556 556 556 556 556 556 556 556 556 278 278 584 584 584 556 1015 "
    "667 667 722 722 667 611 778 722 278 500 667 556 833 722 778 667 778 "
    "722 667 611 722 667 944 667 667 611 278 278 278 469 556 333 "
    "556 556 500 556 556 278 556 556 222 222 500 222 833 556 556 556 556 "
    "333 500 278 556 500 722 500 500 500 334 260 334 584"
)
_HELVETICA_BOLD = (
    "278 333 474 556 556 889 722 238 333 333 389 584 278 333 278 278 "
    "556 556 556 556 556 556 556 556 556 556 333 333 584 584 584 611 975 "
    "722 722 722 722 667 611 778 722 278 556 722 611 833 722 778 667 778 "
    "722 667 611 722 667 944 667 667 611 333 278 333 584 556 333 "
    "556 611 556 611 556 333 611 611 278 278 556 278 889 611 611 611 611 "
    "389 556 333 611 556 778 556 556 500 389 280 389 584"
)

_WIDTHS = {
    "F1": [int(w) for w in _HELVETICA.split()],
    "F2": [int(w) for w in _HELVETICA_BOLD.split()],
    "F3": [600] * 95,
}
_FONT_NAMES = {"F1": "Helvetica", "F2": "Helvetica-Bold", "F3": "Courier"}


def text_width(text: str, *, font: str = "F1", size: float = 10.0) -> float:
    table = _WIDTHS[font]
    total = 0
    for char in text:
        code = ord(char)
        total += table[code - 32] if 32 <= code <= 126 else table[0]
    return total * size / 1000.0


def wrap(text: str, width: float, *, font: str = "F1", size: float = 10.0) -> list[str]:
    """Greedy word wrap measured with the real font metrics."""
    lines: list[str] = []
    for paragraph in text.split("\n"):
        words = paragraph.split()
        if not words:
            lines.append("")
            continue
        current = words[0]
        for word in words[1:]:
            candidate = f"{current} {word}"
            if text_width(candidate, font=font, size=size) <= width:
                current = candidate
            else:
                lines.append(current)
                current = word
        lines.append(current)
    return lines


def _escape(text: str) -> bytes:
    raw = text.encode("cp1252", errors="replace")
    return raw.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")


@dataclass
class _Page:
    ops: list[bytes] = field(default_factory=list)


class Document:
    """A paginated A4 document with a top-down cursor."""

    def __init__(
        self,
        *,
        margin: float = 48.0,
        width: float = A4_WIDTH,
        height: float = A4_HEIGHT,
    ) -> None:
        self.width = width
        self.height = height
        self.margin = margin
        self.pages: list[_Page] = []
        self._page: _Page | None = None
        self.y = 0.0
        self.footer_text: str | None = None
        self.new_page()

    # --- geometry -----------------------------------------------------
    @property
    def content_width(self) -> float:
        return self.width - 2 * self.margin

    @property
    def bottom(self) -> float:
        return self.margin + 28.0  # leave room for the footer

    def new_page(self) -> None:
        self._page = _Page()
        self.pages.append(self._page)
        self.y = self.height - self.margin

    def ensure(self, needed: float) -> None:
        if self.y - needed < self.bottom:
            self.new_page()

    def _emit(self, op: bytes) -> None:
        assert self._page is not None
        self._page.ops.append(op)

    # --- drawing ------------------------------------------------------
    def set_fill(self, rgb: tuple[float, float, float]) -> None:
        self._emit(f"{rgb[0]:.3f} {rgb[1]:.3f} {rgb[2]:.3f} rg".encode("ascii"))

    def set_stroke(self, rgb: tuple[float, float, float]) -> None:
        self._emit(f"{rgb[0]:.3f} {rgb[1]:.3f} {rgb[2]:.3f} RG".encode("ascii"))

    def draw_text(
        self,
        text: str,
        x: float,
        y: float,
        *,
        font: str = "F1",
        size: float = 10.0,
    ) -> None:
        self._emit(
            b"BT /" + font.encode("ascii") + f" {size:.2f} Tf {x:.2f} {y:.2f} Td (".encode("ascii")
            + _escape(text)
            + b") Tj ET"
        )

    def line(self, x1: float, y1: float, x2: float, y2: float, *, width: float = 0.6) -> None:
        self._emit(
            f"{width:.2f} w {x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S".encode("ascii")
        )

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        fill: bool = False,
        width: float = 0.6,
    ) -> None:
        verb = b"f" if fill else b"S"
        self._emit(f"{width:.2f} w {x:.2f} {y:.2f} {w:.2f} {h:.2f} re ".encode("ascii") + verb)

    def polyline(self, points: Sequence[tuple[float, float]], *, width: float = 1.2) -> None:
        if len(points) < 2:
            return
        parts = [f"{width:.2f} w {points[0][0]:.2f} {points[0][1]:.2f} m"]
        parts.extend(f"{x:.2f} {y:.2f} l" for x, y in points[1:])
        parts.append("S")
        self._emit(" ".join(parts).encode("ascii"))

    def dot(self, x: float, y: float, r: float = 2.2) -> None:
        self._emit(f"{x - r:.2f} {y - r:.2f} {2 * r:.2f} {2 * r:.2f} re f".encode("ascii"))

    # --- flow layout ----------------------------------------------------
    def heading(self, text: str, *, size: float = 14.0, gap: float = 10.0) -> None:
        self.ensure(size + gap + 6)
        self.y -= gap
        self.set_fill((0.0, 0.0, 0.0))
        self.draw_text(text, self.margin, self.y - size, font="F2", size=size)
        self.y -= size + 4
        self.set_stroke((0.75, 0.75, 0.75))
        self.line(self.margin, self.y, self.width - self.margin, self.y)
        self.y -= 8

    def paragraph(
        self,
        text: str,
        *,
        font: str = "F1",
        size: float = 10.0,
        leading: float = 13.0,
        colour: tuple[float, float, float] = (0.1, 0.1, 0.1),
        indent: float = 0.0,
    ) -> None:
        self.set_fill(colour)
        for line in wrap(text, self.content_width - indent, font=font, size=size):
            self.ensure(leading)
            self.draw_text(line, self.margin + indent, self.y - size, font=font, size=size)
            self.y -= leading

    def key_values(self, pairs: Iterable[tuple[str, str]], *, label_width: float = 150.0) -> None:
        for label, value in pairs:
            self.ensure(14)
            self.set_fill((0.35, 0.35, 0.35))
            self.draw_text(label, self.margin, self.y - 10, font="F1", size=9.5)
            self.set_fill((0.05, 0.05, 0.05))
            for index, line in enumerate(
                wrap(value, self.content_width - label_width, font="F2", size=9.5)
            ):
                if index:
                    self.ensure(12)
                self.draw_text(
                    line, self.margin + label_width, self.y - 10, font="F2", size=9.5
                )
                self.y -= 12 if index else 0
            self.y -= 14

    def table(
        self,
        headers: Sequence[str],
        rows: Sequence[Sequence[str]],
        widths: Sequence[float],
        *,
        size: float = 8.5,
        empty_note: str = "None recorded.",
    ) -> None:
        if not rows:
            self.paragraph(empty_note, colour=(0.45, 0.45, 0.45))
            return

        def header_band() -> None:
            self.ensure(20)
            self.set_fill((0.90, 0.90, 0.90))
            self.rect(self.margin, self.y - 14, self.content_width, 15, fill=True)
            self.set_fill((0.1, 0.1, 0.1))
            x = self.margin + 4
            for head, w in zip(headers, widths):
                self.draw_text(head, x, self.y - 10.5, font="F2", size=size)
                x += w
            self.y -= 18

        header_band()
        for row in rows:
            cells = [
                wrap(str(cell), w - 8, font="F1", size=size)
                for cell, w in zip(row, widths)
            ]
            height = max(len(c) for c in cells) * (size + 2.5) + 4
            if self.y - height < self.bottom:
                self.new_page()
                header_band()
            self.set_fill((0.12, 0.12, 0.12))
            x = self.margin + 4
            for lines, w in zip(cells, widths):
                yy = self.y - size
                for line in lines:
                    self.draw_text(line, x, yy, font="F1", size=size)
                    yy -= size + 2.5
                x += w
            self.y -= height
            self.set_stroke((0.86, 0.86, 0.86))
            self.line(self.margin, self.y + 2, self.width - self.margin, self.y + 2, width=0.4)
        self.y -= 4

    # --- output ---------------------------------------------------------
    def _stamp_footers(self) -> None:
        if self.footer_text is None:
            return
        total = len(self.pages)
        for index, page in enumerate(self.pages, start=1):
            label = f"{self.footer_text}   |   Page {index} of {total}"
            page.ops.append(b"0.45 0.45 0.45 rg")
            page.ops.append(
                b"BT /F1 8.00 Tf "
                + f"{self.margin:.2f} {self.margin - 6:.2f} Td (".encode("ascii")
                + _escape(label)
                + b") Tj ET"
            )

    def render(self) -> bytes:
        self._stamp_footers()
        objects: list[bytes] = []

        def add(body: bytes) -> int:
            objects.append(body)
            return len(objects)

        font_refs: dict[str, int] = {}
        for key, name in _FONT_NAMES.items():
            font_refs[key] = add(
                b"<< /Type /Font /Subtype /Type1 /BaseFont /"
                + name.encode("ascii")
                + b" /Encoding /WinAnsiEncoding >>"
            )
        resources = (
            b"<< /Font << "
            + b" ".join(
                f"/{key} {ref} 0 R".encode("ascii") for key, ref in sorted(font_refs.items())
            )
            + b" >> >>"
        )

        pages_ref = len(objects) + 1 + 2 * len(self.pages)
        page_refs: list[int] = []
        for page in self.pages:
            stream = b"\n".join(page.ops) + b"\n"
            content_ref = add(
                f"<< /Length {len(stream)} >>\nstream\n".encode("ascii")
                + stream
                + b"endstream"
            )
            page_refs.append(
                add(
                    f"<< /Type /Page /Parent {pages_ref} 0 R "
                    f"/MediaBox [0 0 {self.width:.2f} {self.height:.2f}] ".encode("ascii")
                    + b"/Resources "
                    + resources
                    + f" /Contents {content_ref} 0 R >>".encode("ascii")
                )
            )
        actual_pages_ref = add(
            b"<< /Type /Pages /Kids ["
            + b" ".join(f"{ref} 0 R".encode("ascii") for ref in page_refs)
            + f"] /Count {len(page_refs)} >>".encode("ascii")
        )
        assert actual_pages_ref == pages_ref, "page tree reference was mispredicted"
        catalog_ref = add(f"<< /Type /Catalog /Pages {pages_ref} 0 R >>".encode("ascii"))

        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets: list[int] = []
        for index, body in enumerate(objects, start=1):
            offsets.append(len(out))
            out += f"{index} 0 obj\n".encode("ascii") + body + b"\nendobj\n"
        xref_at = len(out)
        size = len(objects) + 1
        out += f"xref\n0 {size}\n".encode("ascii")
        out += b"0000000000 65535 f \n"
        for offset in offsets:
            out += f"{offset:010d} 00000 n \n".encode("ascii")
        out += (
            f"trailer\n<< /Size {size} /Root {catalog_ref} 0 R >>\n"
            f"startxref\n{xref_at}\n%%EOF\n"
        ).encode("ascii")
        return bytes(out)
