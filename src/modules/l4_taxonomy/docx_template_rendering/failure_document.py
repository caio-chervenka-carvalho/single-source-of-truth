"""Deterministic failure-document assembly for zero-L4 scenarios."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FailureContentFallbackProvider = Callable[[dict[str, Any]], dict[str, str] | None]


@dataclass(frozen=True)
class FailureDocumentContent:
    """Template-ready failure document values."""

    process_name: str
    source_file_name: str
    generation_status: str
    failure_reasons: tuple[str, ...]
    section_texts: dict[str, str]
    fallback_attempted: bool = False
    fallback_used: bool = False


def build_failure_document_content(
    *,
    input_artifact_dir: Path,
    upstream_manifest: dict[str, Any] | None,
    upstream_diagnostics: dict[str, Any] | None,
    fallback_provider: FailureContentFallbackProvider | None = None,
) -> FailureDocumentContent:
    """Build deterministic placeholder text from manifest and diagnostics fields."""

    manifest = upstream_manifest or {}
    diagnostics = upstream_diagnostics or {}
    nested_diagnostics = diagnostics.get("diagnostics")
    if not isinstance(nested_diagnostics, dict):
        nested_diagnostics = {}

    process_name = _first_text(
        manifest.get("document_id"),
        diagnostics.get("document_id"),
        input_artifact_dir.name.replace("_", " "),
        default="unknown source document",
    )
    source_file_name = _first_text(
        manifest.get("source_file_name"),
        diagnostics.get("source_file_name"),
        process_name,
        default=process_name,
    )
    generation_status = _first_text(
        manifest.get("generation_status"),
        diagnostics.get("generation_status"),
        nested_diagnostics.get("generation_status"),
        default="unknown",
    )

    blocked_candidates = _candidate_entries(manifest.get("blocked_candidates"))
    skipped_candidates = _candidate_entries(manifest.get("skipped_candidates"))
    review_flags = _review_flags_from_entries(blocked_candidates + skipped_candidates)
    failure_reasons = _failure_reasons(
        blocked_candidates=blocked_candidates,
        skipped_candidates=skipped_candidates,
        review_flags=review_flags,
        diagnostics=diagnostics,
    )
    recommended_actions = _recommended_actions(review_flags)
    human_review_required = _human_review_required(review_flags)

    section_texts = {
        "introduction_purpose": (
            "This rendering records an unsuccessful normalized L4 generation attempt for "
            f"{process_name}. No normalized L4 JSON artifact was available for DOCX "
            "text rendering."
        ),
        "failure_reason": _failure_reason_text(
            failure_reasons=failure_reasons,
            blocked_candidates=blocked_candidates,
            skipped_candidates=skipped_candidates,
            human_review_required=human_review_required,
            recommended_actions=recommended_actions,
            diagnostics=diagnostics,
            nested_diagnostics=nested_diagnostics,
        ),
        "sub_process_general_concepts": _source_context_text(
            process_name=process_name,
            source_file_name=source_file_name,
            generation_status=generation_status,
            blocked_candidates=blocked_candidates,
            skipped_candidates=skipped_candidates,
        ),
    }
    fallback_attempted = _deterministic_content_insufficient(
        manifest=manifest,
        diagnostics=diagnostics,
        failure_reasons=failure_reasons,
    )
    fallback_used = False
    if fallback_attempted:
        provider = fallback_provider or _default_failure_content_fallback
        fallback = provider(
            _grounding_payload(
                input_artifact_dir=input_artifact_dir,
                manifest=manifest,
                diagnostics=diagnostics,
                section_texts=section_texts,
            )
        )
        if fallback:
            section_texts = _merge_fallback_content(
                deterministic=section_texts,
                fallback=fallback,
            )
            fallback_used = True
    return FailureDocumentContent(
        process_name=process_name,
        source_file_name=source_file_name,
        generation_status=generation_status,
        failure_reasons=tuple(failure_reasons),
        section_texts=section_texts,
        fallback_attempted=fallback_attempted,
        fallback_used=fallback_used,
    )


def _source_context_text(
    *,
    process_name: str,
    source_file_name: str,
    generation_status: str,
    blocked_candidates: list[dict[str, Any]],
    skipped_candidates: list[dict[str, Any]],
) -> str:
    lines = [
        f"Source document: {source_file_name}",
        f"Source process or document name: {process_name}",
        f"Normalized L4 generation status: {generation_status}",
        f"Blocked candidate count: {len(blocked_candidates)}",
        f"Skipped candidate count: {len(skipped_candidates)}",
    ]
    if blocked_candidates or skipped_candidates:
        lines.append("")
        lines.append("Candidate summary:")
        for entry in blocked_candidates + skipped_candidates:
            lines.append(f"- {_candidate_id(entry)}: {_candidate_reason(entry)}")
    return "\n".join(lines)


def _failure_reason_text(
    *,
    failure_reasons: list[str],
    blocked_candidates: list[dict[str, Any]],
    skipped_candidates: list[dict[str, Any]],
    human_review_required: bool,
    recommended_actions: list[str],
    diagnostics: dict[str, Any],
    nested_diagnostics: dict[str, Any],
) -> str:
    lines = ["L4 Document Not Generated", "", "Failure reasons:"]
    for reason in failure_reasons or ["No normalized L4 JSON artifacts were available."]:
        lines.append(f"- {reason}")

    if blocked_candidates or skipped_candidates:
        lines.extend(["", "Blocked or skipped candidates:"])
        for entry in blocked_candidates + skipped_candidates:
            lines.append(f"- {_candidate_id(entry)}: {_candidate_reason(entry)}")
    troubleshooting = _troubleshooting_text(
        human_review_required=human_review_required,
        recommended_actions=recommended_actions,
        diagnostics=diagnostics,
        nested_diagnostics=nested_diagnostics,
    )
    if troubleshooting:
        lines.extend(["", troubleshooting])
    return "\n".join(lines)


def _troubleshooting_text(
    *,
    human_review_required: bool,
    recommended_actions: list[str],
    diagnostics: dict[str, Any],
    nested_diagnostics: dict[str, Any],
) -> str:
    lines = [f"Human review required: {'Yes' if human_review_required else 'No'}"]
    if recommended_actions:
        lines.extend(["", "Recommended next actions:"])
        for action in recommended_actions:
            lines.append(f"- {action}")

    fallback_reason = _first_text(
        nested_diagnostics.get("fallback_reason"),
        diagnostics.get("fallback_reason"),
        default="",
    )
    if fallback_reason:
        lines.extend(["", f"Relevant diagnostic note: {fallback_reason}"])

    candidate_count = nested_diagnostics.get("candidate_count")
    eligible_count = nested_diagnostics.get("eligible_candidate_count")
    if candidate_count is not None or eligible_count is not None:
        candidate_count_text = candidate_count if candidate_count is not None else "unknown"
        eligible_count_text = eligible_count if eligible_count is not None else "unknown"
        lines.extend(
            [
                "",
                "Generation diagnostics:",
                f"- Candidate count: {candidate_count_text}",
                f"- Eligible candidate count: {eligible_count_text}",
            ]
        )
    return "\n".join(lines)


def _appendix_text(
    *,
    input_artifact_dir: Path,
    process_name: str,
    source_file_name: str,
    generation_status: str,
    manifest: dict[str, Any],
    diagnostics: dict[str, Any],
    blocked_candidates: list[dict[str, Any]],
    skipped_candidates: list[dict[str, Any]],
) -> str:
    blocked_ids = ", ".join(_candidate_id(entry) for entry in blocked_candidates) or "None"
    skipped_ids = ", ".join(_candidate_id(entry) for entry in skipped_candidates) or "None"
    lines = [
        f"Run ID: {_first_text(diagnostics.get('run_id'), default='unknown')}",
        f"Source document ID: {process_name}",
        f"Source file name: {source_file_name}",
        f"Generation status: {generation_status}",
        f"Source artifact directory: {input_artifact_dir}",
        f"Manifest file: {manifest.get('manifest_path') or 'manifest.json'}",
        f"Diagnostics file: {diagnostics.get('diagnostics_path') or 'diagnostics.json'}",
        f"Blocked candidate IDs: {blocked_ids}",
        f"Skipped candidate IDs: {skipped_ids}",
    ]
    return "\n".join(lines)


def _deterministic_content_insufficient(
    *,
    manifest: dict[str, Any],
    diagnostics: dict[str, Any],
    failure_reasons: list[str],
) -> bool:
    if manifest or diagnostics:
        specific_reasons = [
            reason
            for reason in failure_reasons
            if reason != "No normalized L4 JSON artifacts were produced."
        ]
        return not specific_reasons and not _has_context_signal(manifest, diagnostics)
    return True


def _has_context_signal(manifest: dict[str, Any], diagnostics: dict[str, Any]) -> bool:
    signal_keys = (
        "document_id",
        "source_file_name",
        "generation_status",
        "blocked_candidates",
        "skipped_candidates",
        "review_flags",
    )
    if any(manifest.get(key) for key in signal_keys):
        return True
    if any(diagnostics.get(key) for key in signal_keys):
        return True
    nested = diagnostics.get("diagnostics")
    return isinstance(nested, dict) and bool(nested)


def _grounding_payload(
    *,
    input_artifact_dir: Path,
    manifest: dict[str, Any],
    diagnostics: dict[str, Any],
    section_texts: dict[str, str],
) -> dict[str, Any]:
    return {
        "input_artifact_dir": str(input_artifact_dir),
        "manifest": manifest,
        "diagnostics": diagnostics,
        "deterministic_section_texts": section_texts,
    }


def _default_failure_content_fallback(payload: dict[str, Any]) -> dict[str, str] | None:
    from .failure_ai import build_openai_failure_content

    return build_openai_failure_content(grounding_payload=payload)


def _merge_fallback_content(
    *,
    deterministic: dict[str, str],
    fallback: dict[str, str],
) -> dict[str, str]:
    merged = dict(deterministic)
    for key in ("introduction_purpose", "failure_reason", "sub_process_general_concepts"):
        value = _first_text(fallback.get(key), default="")
        if value:
            merged[key] = value
    return merged


def _failure_reasons(
    *,
    blocked_candidates: list[dict[str, Any]],
    skipped_candidates: list[dict[str, Any]],
    review_flags: list[dict[str, Any]],
    diagnostics: dict[str, Any],
) -> list[str]:
    values: list[str] = []
    if not blocked_candidates and not skipped_candidates:
        values.append("No normalized L4 JSON artifacts were produced.")
    for entry in blocked_candidates + skipped_candidates:
        values.append(_candidate_reason(entry))
    for flag in review_flags:
        message = _first_text(flag.get("message"), default="")
        if message:
            values.append(message)
    if diagnostics and diagnostics.get("generation_status"):
        values.append(f"Generation status: {diagnostics['generation_status']}")
    return _dedupe(values)


def _recommended_actions(review_flags: list[dict[str, Any]]) -> list[str]:
    return _dedupe(
        [
            str(flag["recommended_action"])
            for flag in review_flags
            if flag.get("recommended_action")
        ]
    )


def _human_review_required(review_flags: list[dict[str, Any]]) -> bool:
    return any(
        flag.get("code") == "human_review_required"
        or flag.get("severity") in {"warning", "error"}
        for flag in review_flags
    )


def _review_flags_from_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    flags: list[dict[str, Any]] = []
    for entry in entries:
        raw_flags = entry.get("review_flags")
        if isinstance(raw_flags, list):
            flags.extend(flag for flag in raw_flags if isinstance(flag, dict))
    return flags


def _candidate_entries(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [entry for entry in value if isinstance(entry, dict)]


def _candidate_id(entry: dict[str, Any]) -> str:
    return _first_text(entry.get("candidate_id"), default="unknown_candidate")


def _candidate_reason(entry: dict[str, Any]) -> str:
    return _first_text(entry.get("reason"), default="No reason provided.")


def _first_text(*values: Any, default: str) -> str:
    for value in values:
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    return default


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for value in values:
        normalized = " ".join(value.split())
        if not normalized or normalized in seen:
            continue
        deduped.append(normalized)
        seen.add(normalized)
    return deduped
