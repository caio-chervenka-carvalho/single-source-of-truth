"""Image placeholder replacement for rendered L4 DOCX documents."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

from docx.document import Document as DocxDocument
from docx.shared import Emu
from docx.text.paragraph import Paragraph
from PIL import Image

from ..contracts.normalized_l4_generation import ImageRegistryItem, NormalizedL4Document
from .placeholder_replacer import find_placeholder_occurrences

EMU_PER_INCH = 914400
DEFAULT_IMAGE_DPI = 96
IMAGE_SUFFIXES = (".png", ".jpeg", ".jpg")


@dataclass(frozen=True)
class ImageInsertionResult:
    """Non-fatal image insertion outcome for one rendered DOCX."""

    inserted_placeholders: tuple[str, ...]
    failed_placeholders: tuple[str, ...]
    warnings: tuple[str, ...]


def insert_l4_images(
    *,
    document: DocxDocument,
    normalized_document: NormalizedL4Document,
    normalized_json_path: Path,
) -> ImageInsertionResult:
    """Replace registered L4 image placeholders with actual inline images."""

    warnings: list[str] = []
    inserted: list[str] = []
    failed: list[str] = []
    printable_width, printable_height = _printable_box(document)

    for image_item in sorted(
        normalized_document.l4_information.images.values(),
        key=lambda item: item.placeholder,
    ):
        placeholder = image_item.placeholder
        occurrences = [
            occurrence
            for occurrence in find_placeholder_occurrences(document, {placeholder})
            if occurrence.placeholder == placeholder
        ]
        if len(occurrences) != 1:
            warnings.append(
                f"Image placeholder {placeholder} expected once during insertion; "
                f"found {len(occurrences)}."
            )
            failed.append(placeholder)
            continue

        image_path = resolve_image_path(
            image_item=image_item,
            normalized_document=normalized_document,
            normalized_json_path=normalized_json_path,
        )
        if image_path is None:
            warnings.append(
                f"Image source not found for {placeholder}: {image_item.path}"
            )
            failed.append(placeholder)
            continue

        try:
            width = _target_width(
                image_path=image_path,
                printable_width=printable_width,
                printable_height=printable_height,
            )
            _replace_placeholder_with_image(
                paragraph=occurrences[0].paragraph,
                placeholder=placeholder,
                image_path=image_path,
                width=width,
            )
        except Exception as exc:
            warnings.append(f"Image source could not be inserted for {placeholder}: {exc}")
            failed.append(placeholder)
            continue
        inserted.append(placeholder)

    return ImageInsertionResult(
        inserted_placeholders=tuple(inserted),
        failed_placeholders=tuple(failed),
        warnings=tuple(warnings),
    )


def resolve_image_path(
    *,
    image_item: ImageRegistryItem,
    normalized_document: NormalizedL4Document,
    normalized_json_path: Path,
) -> Path | None:
    """Resolve stored image paths across repo-relative and extracted-source layouts."""

    candidates = _candidate_paths(
        raw_path=image_item.path,
        processed_images_dir=normalized_document.metadata.processed_images_dir,
        normalized_json_path=normalized_json_path,
    )
    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate
        for suffix in IMAGE_SUFFIXES:
            alternate = candidate.with_suffix(suffix)
            if alternate.exists() and alternate.is_file():
                return alternate
    return None


def _replace_placeholder_with_image(
    *,
    paragraph: Paragraph,
    placeholder: str,
    image_path: Path,
    width: Emu,
) -> None:
    before, matched, after = paragraph.text.partition(placeholder)
    if not matched:
        raise ValueError(f"{placeholder} disappeared before image insertion.")

    _clear_paragraph(paragraph)
    if before:
        paragraph.add_run(before)
    paragraph.add_run().add_picture(str(image_path), width=width)
    if after:
        paragraph.add_run(after)


def _target_width(
    *,
    image_path: Path,
    printable_width: Emu,
    printable_height: Emu,
) -> Emu:
    with Image.open(image_path) as image:
        image.load()
        width_px = image.width
        height_px = image.height
        dpi = _image_dpi(image)
    native_width = int((width_px / dpi) * EMU_PER_INCH)
    native_height = int((height_px / dpi) * EMU_PER_INCH)
    if native_width <= 0 or native_height <= 0:
        return printable_width
    scale = min(
        1.0,
        int(printable_width) / native_width,
        int(printable_height) / native_height,
    )
    return Emu(max(1, int(native_width * scale)))


def _image_dpi(image: Image.Image) -> int:
    raw_dpi = image.info.get("dpi", (DEFAULT_IMAGE_DPI, DEFAULT_IMAGE_DPI))
    if isinstance(raw_dpi, tuple) and raw_dpi:
        dpi = raw_dpi[0]
    else:
        dpi = raw_dpi
    try:
        value = int(dpi)
    except (TypeError, ValueError):
        return DEFAULT_IMAGE_DPI
    if value <= 0 or value > 1200:
        return DEFAULT_IMAGE_DPI
    return value


def _printable_box(document: DocxDocument) -> tuple[Emu, Emu]:
    widths: list[int] = []
    heights: list[int] = []
    for section in document.sections:
        widths.append(int(section.page_width - section.left_margin - section.right_margin))
        height = int(section.page_height - section.top_margin - section.bottom_margin)
        header_footer = int(section.header_distance + section.footer_distance)
        if height > header_footer:
            height -= header_footer
        heights.append(height)
    width = min(widths)
    height = min(heights)
    return Emu(width), Emu(min(width, height))


def _candidate_paths(
    *,
    raw_path: str,
    processed_images_dir: str | None,
    normalized_json_path: Path,
) -> list[Path]:
    repo_root = Path.cwd()
    roots = [
        Path(),
        normalized_json_path.parent,
        repo_root,
        repo_root / "src",
    ]
    raw_variants = _path_variants(raw_path)
    candidates: list[Path] = []
    for variant in raw_variants:
        if variant.is_absolute():
            candidates.append(variant)
            continue
        candidates.extend(root / variant for root in roots)

    file_name = raw_variants[-1].name if raw_variants else Path(raw_path).name
    if processed_images_dir:
        for processed_dir in _path_variants(processed_images_dir):
            processed_candidates = (
                [processed_dir]
                if processed_dir.is_absolute()
                else [root / processed_dir for root in roots]
            )
            candidates.extend(path / file_name for path in processed_candidates)
    return _dedupe_paths(candidates)


def _path_variants(value: str) -> list[Path]:
    variants = [Path(value)]
    if "\\" in value or ":" in value:
        windows_path = PureWindowsPath(value)
        parts = [part for part in windows_path.parts if part not in {windows_path.drive, "\\"}]
        if parts:
            variants.append(Path(*parts))
    return _dedupe_paths(variants)


def _dedupe_paths(paths: list[Path]) -> list[Path]:
    seen: set[str] = set()
    deduped: list[Path] = []
    for path in paths:
        key = str(path)
        if not key or key in seen:
            continue
        deduped.append(path)
        seen.add(key)
    return deduped


def _clear_paragraph(paragraph: Paragraph) -> None:
    for child in list(paragraph._p):
        if child.tag.endswith("}pPr"):
            continue
        paragraph._p.remove(child)
