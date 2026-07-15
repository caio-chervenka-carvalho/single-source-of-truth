"""Deterministic DOCX template rendering service."""

from __future__ import annotations

import json
import re
import shutil
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

from docx import Document

from .diagnostics import write_manifest_and_diagnostics
from .exceptions import (
    DocxTemplateRenderingError,
    DocxTemplateRenderingInputError,
    DocxTemplateRenderingValidationError,
)
from .failure_document import build_failure_document_content
from .image_replacer import ImageInsertionResult, insert_l4_images
from .models import (
    DocumentValidationStatus,
    DocxTemplateRenderingManifest,
    GeneratedDocxDocument,
    RenderingStatus,
    RenderSmokeStatus,
)
from .placeholder_replacer import (
    FAILURE_PLACEHOLDERS,
    SUCCESS_PLACEHOLDERS,
    available_paragraph_styles,
    find_placeholder_occurrences,
    replace_inline_text_placeholder,
    replace_placeholders,
)
from .rendering import create_temporary_render_root, render_docx_to_pngs
from .text_parser import parse_section_text
from .validators import (
    expected_remaining_tokens_from_texts,
    expected_text_fragments_from_texts,
    load_normalized_l4_document,
    load_template_document,
    replacement_texts_from_document,
    validate_generated_docx,
    validate_normalized_l4_required_text,
    validate_template_placeholders,
)

DEFAULT_TEMPLATE_PATH = Path(
    "src/modules/l4_taxonomy/template/level_4_taxonomy_template.docx"
)
DEFAULT_FAILURE_TEMPLATE_PATH = Path(
    "src/modules/l4_taxonomy/template/failed_level_4_taxonomy_template.docx"
)


class DocxTemplateRenderingService:
    """Render normalized L4 JSON artifacts into DOCX template copies."""

    def render(
        self,
        *,
        input_artifact_dir: str | Path,
        output_artifact_dir: str | Path,
        template_path: str | Path | None = None,
    ) -> DocxTemplateRenderingManifest:
        """Render one source-document artifact folder into DOCX outputs."""

        run_id = str(uuid.uuid4())
        input_dir = Path(input_artifact_dir)
        output_dir = Path(output_artifact_dir)
        selected_success_template_path = (
            Path(template_path) if template_path is not None else DEFAULT_TEMPLATE_PATH
        )

        warnings: list[str] = []
        errors: list[str] = []
        document_entries: list[GeneratedDocxDocument] = []
        diagnostics: dict[str, Any] = {}
        temporary_render_root = create_temporary_render_root(run_id)

        try:
            if not input_dir.exists() or not input_dir.is_dir():
                raise DocxTemplateRenderingInputError(
                    f"Input artifact directory does not exist: {input_dir}"
                )
            output_dir.mkdir(parents=True, exist_ok=True)

            normalized_files = sorted(input_dir.glob("*.normalized_l4.json"))
            selected_template_path = (
                selected_success_template_path
                if normalized_files
                else DEFAULT_FAILURE_TEMPLATE_PATH
            )
            selected_template_placeholders = (
                SUCCESS_PLACEHOLDERS if normalized_files else FAILURE_PLACEHOLDERS
            )
            template_document = load_template_document(selected_template_path)
            template_warnings = validate_template_placeholders(
                template_document,
                selected_template_placeholders,
            )
            warnings.extend(template_warnings)
            diagnostics["template_warnings"] = template_warnings

            upstream_manifest_path = input_dir / "manifest.json"
            upstream_diagnostics_path = input_dir / "diagnostics.json"
            upstream_manifest = _load_optional_json(upstream_manifest_path, warnings)
            upstream_diagnostics = _load_optional_json(upstream_diagnostics_path, warnings)

            if normalized_files:
                for normalized_file in normalized_files:
                    document_entries.append(
                        self._render_normalized_l4_file(
                            normalized_file=normalized_file,
                            output_dir=output_dir,
                            template_path=selected_success_template_path,
                            temporary_render_root=temporary_render_root,
                        )
                    )
            else:
                document_entries.append(
                    self._render_failure_document(
                        input_dir=input_dir,
                        output_dir=output_dir,
                        template_path=DEFAULT_FAILURE_TEMPLATE_PATH,
                        upstream_manifest=upstream_manifest,
                        upstream_diagnostics=upstream_diagnostics,
                        temporary_render_root=temporary_render_root,
                    )
                )

            for entry in document_entries:
                warnings.extend(entry.warnings)
                errors.extend(entry.errors)

            diagnostics.update(
                {
                    "input_artifact_dir": str(input_dir),
                    "output_artifact_dir": str(output_dir),
                    "template_path": str(selected_template_path),
                    "normalized_l4_files": [str(path) for path in normalized_files],
                    "document_diagnostics": [
                        entry.model_dump(mode="json") for entry in document_entries
                    ],
                    "temporary_render_root": str(temporary_render_root),
                    "upstream_manifest_path": (
                        str(upstream_manifest_path) if upstream_manifest_path.exists() else None
                    ),
                    "upstream_diagnostics_path": (
                        str(upstream_diagnostics_path)
                        if upstream_diagnostics_path.exists()
                        else None
                    ),
                }
            )

            manifest = DocxTemplateRenderingManifest(
                run_id=run_id,
                source_artifact_dir=str(input_dir),
                template_path=str(selected_template_path),
                output_dir=str(output_dir),
                rendering_status=_rendering_status(
                    document_entries=document_entries,
                    errors=errors,
                ),
                normalized_l4_input_count=len(normalized_files),
                generated_docx_count=sum(
                    1
                    for entry in document_entries
                    if entry.validation_status == DocumentValidationStatus.PASSED
                ),
                failure_docx_generated=any(entry.failure_document for entry in document_entries),
                generated_documents=document_entries,
                warnings=_dedupe(warnings),
                errors=_dedupe(errors),
                upstream_manifest_path=(
                    str(upstream_manifest_path) if upstream_manifest_path.exists() else None
                ),
                upstream_diagnostics_path=(
                    str(upstream_diagnostics_path) if upstream_diagnostics_path.exists() else None
                ),
                temporary_render_root=str(temporary_render_root),
            )
        except DocxTemplateRenderingError:
            raise
        except Exception as exc:
            raise DocxTemplateRenderingError(f"Unexpected DOCX rendering failure: {exc}") from exc

        return write_manifest_and_diagnostics(
            manifest=manifest,
            output_dir=output_dir,
            diagnostics=diagnostics,
        )

    def _render_normalized_l4_file(
        self,
        *,
        normalized_file: Path,
        output_dir: Path,
        template_path: Path,
        temporary_render_root: Path,
    ) -> GeneratedDocxDocument:
        warnings: list[str] = []
        errors: list[str] = []
        try:
            normalized_document = load_normalized_l4_document(normalized_file)
            validate_normalized_l4_required_text(normalized_document)
            section_texts = replacement_texts_from_document(normalized_document)
            output_path = _unique_output_path(
                output_dir
                / (
                    f"{_sanitize_filename(
                        normalized_document.l4_title,
                        normalized_document.candidate_id,
                    )}.docx"
                )
            )
            image_result = self._render_template_copy(
                template_path=template_path,
                output_path=output_path,
                section_texts=section_texts,
                placeholder_sections=SUCCESS_PLACEHOLDERS,
                normalized_document=normalized_document,
                normalized_file=normalized_file,
                warnings=warnings,
            )
            expected_tokens = _expected_tokens_after_image_insertion(
                section_texts=section_texts,
                image_result=image_result,
            )
            expected_fragments = expected_text_fragments_from_texts(section_texts)
            validate_generated_docx(
                docx_path=output_path,
                expected_remaining_tokens=expected_tokens,
                expected_text_fragments=expected_fragments,
                approved_placeholders=set(SUCCESS_PLACEHOLDERS),
            )
            render_status, page_count, render_error = _render_smoke(
                docx_path=output_path,
                temporary_render_root=temporary_render_root,
            )
            if render_error:
                _record_render_message(
                    render_status=render_status,
                    render_error=render_error,
                    warnings=warnings,
                    errors=errors,
                )
            return GeneratedDocxDocument(
                input_json_path=str(normalized_file),
                l4_document_id=normalized_document.l4_document_id,
                candidate_id=normalized_document.candidate_id,
                l4_title=normalized_document.l4_title,
                output_docx_path=str(output_path),
                rendered_page_count=page_count,
                validation_status=DocumentValidationStatus.PASSED,
                render_smoke_status=RenderSmokeStatus(render_status),
                failure_document=False,
                failure_reasons=[],
                warnings=_dedupe(warnings),
                errors=_dedupe(errors),
            )
        except Exception as exc:
            errors.append(str(exc))
            return GeneratedDocxDocument(
                input_json_path=str(normalized_file),
                l4_document_id=None,
                candidate_id=None,
                l4_title=None,
                output_docx_path=None,
                rendered_page_count=None,
                validation_status=DocumentValidationStatus.FAILED,
                render_smoke_status=RenderSmokeStatus.SKIPPED,
                failure_document=False,
                failure_reasons=[],
                warnings=_dedupe(warnings),
                errors=_dedupe(errors),
            )

    def _render_failure_document(
        self,
        *,
        input_dir: Path,
        output_dir: Path,
        template_path: Path,
        upstream_manifest: dict[str, Any] | None,
        upstream_diagnostics: dict[str, Any] | None,
        temporary_render_root: Path,
    ) -> GeneratedDocxDocument:
        warnings: list[str] = []
        errors: list[str] = []
        try:
            content = build_failure_document_content(
                input_artifact_dir=input_dir,
                upstream_manifest=upstream_manifest,
                upstream_diagnostics=upstream_diagnostics,
            )
            output_path = _unique_output_path(
                output_dir
                / f"failed_{_sanitize_filename(content.process_name, input_dir.name)}.docx"
            )
            self._render_template_copy(
                template_path=template_path,
                output_path=output_path,
                section_texts=content.section_texts,
                placeholder_sections=FAILURE_PLACEHOLDERS,
                warnings=warnings,
            )
            expected_tokens: Counter[str] = Counter()
            expected_fragments = expected_text_fragments_from_texts(content.section_texts)
            validate_generated_docx(
                docx_path=output_path,
                expected_remaining_tokens=expected_tokens,
                expected_text_fragments=expected_fragments,
                approved_placeholders=set(FAILURE_PLACEHOLDERS),
                failure_document=True,
            )
            render_status, page_count, render_error = _render_smoke(
                docx_path=output_path,
                temporary_render_root=temporary_render_root,
            )
            if render_error:
                _record_render_message(
                    render_status=render_status,
                    render_error=render_error,
                    warnings=warnings,
                    errors=errors,
                )
            return GeneratedDocxDocument(
                input_json_path=None,
                l4_document_id=None,
                candidate_id=None,
                l4_title="L4 Document Not Generated",
                output_docx_path=str(output_path),
                rendered_page_count=page_count,
                validation_status=DocumentValidationStatus.PASSED,
                render_smoke_status=RenderSmokeStatus(render_status),
                failure_document=True,
                failure_reasons=list(content.failure_reasons),
                warnings=_dedupe(warnings),
                errors=_dedupe(errors),
            )
        except Exception as exc:
            errors.append(str(exc))
            return GeneratedDocxDocument(
                input_json_path=None,
                l4_document_id=None,
                candidate_id=None,
                l4_title="L4 Document Not Generated",
                output_docx_path=None,
                rendered_page_count=None,
                validation_status=DocumentValidationStatus.FAILED,
                render_smoke_status=RenderSmokeStatus.SKIPPED,
                failure_document=True,
                failure_reasons=[],
                warnings=_dedupe(warnings),
                errors=_dedupe(errors),
            )

    def _render_template_copy(
        self,
        *,
        template_path: Path,
        output_path: Path,
        section_texts: dict[str, str],
        placeholder_sections: dict[str, str],
        normalized_document: Any | None = None,
        normalized_file: Path | None = None,
        warnings: list[str],
    ) -> ImageInsertionResult | None:
        shutil.copy2(template_path, output_path)
        document = Document(output_path)
        style_names = available_paragraph_styles(document)
        image_result: ImageInsertionResult | None = None
        if "{{l4_title}}" in placeholder_sections:
            warnings.extend(
                replace_inline_text_placeholder(
                    document=document,
                    placeholder="{{l4_title}}",
                    replacement_text=section_texts["l4_title"],
                )
            )
        replacements = {}
        for placeholder, section_name in placeholder_sections.items():
            if placeholder == "{{l4_title}}":
                continue
            parsed = parse_section_text(
                section_name=section_name,
                text=section_texts[section_name],
                available_styles=style_names,
                suppress_initial_heading_text=(
                    section_texts.get("l4_title")
                    if section_name == "l4_normalized_text"
                    else None
                ),
            )
            warnings.extend(parsed.warnings)
            replacements[placeholder] = parsed.blocks
        warnings.extend(replace_placeholders(document=document, replacements=replacements))
        remaining = [
            occurrence.placeholder
            for occurrence in find_placeholder_occurrences(document, set(placeholder_sections))
        ]
        if remaining:
            raise DocxTemplateRenderingValidationError(
                "Approved placeholders remain after replacement: " + ", ".join(remaining)
            )
        if normalized_document is not None and normalized_file is not None:
            image_result = insert_l4_images(
                document=document,
                normalized_document=normalized_document,
                normalized_json_path=normalized_file,
            )
            warnings.extend(image_result.warnings)
        document.save(output_path)
        return image_result


def _expected_tokens_after_image_insertion(
    *,
    section_texts: dict[str, str],
    image_result: ImageInsertionResult | None,
) -> Counter[str]:
    expected_tokens = expected_remaining_tokens_from_texts(section_texts)
    if image_result is None:
        return expected_tokens
    for placeholder in image_result.inserted_placeholders:
        expected_tokens.pop(placeholder, None)
    return expected_tokens


def _render_smoke(
    *,
    docx_path: Path,
    temporary_render_root: Path,
) -> tuple[str, int | None, str | None]:
    result = render_docx_to_pngs(docx_path=docx_path, render_root=temporary_render_root)
    return result.status, result.page_count, result.error


def _record_render_message(
    *,
    render_status: str,
    render_error: str | None,
    warnings: list[str],
    errors: list[str],
) -> None:
    if not render_error:
        return
    if render_status == "skipped":
        warnings.append(render_error)
        return
    errors.append(render_error)


def _load_optional_json(path: Path, warnings: list[str]) -> dict[str, Any] | None:
    if not path.exists():
        warnings.append(f"Optional JSON artifact not found: {path}")
        return None
    try:
        value = json.loads(path.read_text())
    except Exception as exc:
        warnings.append(f"Optional JSON artifact could not be read: {path}: {exc}")
        return None
    if not isinstance(value, dict):
        warnings.append(f"Optional JSON artifact is not an object: {path}")
        return None
    return value


def _sanitize_filename(title: str, fallback: str) -> str:
    value = title.strip() or fallback.strip()
    value = _clean_filename_text(value)
    if not value:
        value = _clean_filename_text(fallback)
    return value[:180] or "rendered_l4"


def _clean_filename_text(value: str) -> str:
    value = value.replace("/", "-").replace("\\", "-")
    value = re.sub(r"[:*?\"<>|]+", " ", value)
    value = re.sub(r"[\x00-\x1f]+", " ", value)
    return re.sub(r"\s+", " ", value).strip(" .")


def _unique_output_path(path: Path) -> Path:
    if not path.exists():
        return path
    for index in range(2, 1000):
        candidate = path.with_name(f"{path.stem} ({index}){path.suffix}")
        if not candidate.exists():
            return candidate
    raise DocxTemplateRenderingValidationError(
        f"Could not create a unique output path for {path}"
    )


def _rendering_status(
    *,
    document_entries: list[GeneratedDocxDocument],
    errors: list[str],
) -> RenderingStatus:
    passed = any(
        entry.validation_status == DocumentValidationStatus.PASSED
        for entry in document_entries
    )
    failed = bool(errors) or any(entry.errors for entry in document_entries)
    if passed and not failed:
        return RenderingStatus.COMPLETED
    if passed and failed:
        return RenderingStatus.PARTIAL
    return RenderingStatus.FAILED


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for value in values:
        normalized = " ".join(str(value).split())
        if not normalized or normalized in seen:
            continue
        deduped.append(normalized)
        seen.add(normalized)
    return deduped
