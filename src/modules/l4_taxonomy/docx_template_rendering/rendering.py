"""Temporary DOCX render-smoke support for visual QA."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RenderSmokeResult:
    """Result of rendering one DOCX to temporary page images."""

    status: str
    page_count: int | None
    render_dir: str | None
    error: str | None = None


def create_temporary_render_root(run_id: str) -> Path:
    """Create a temporary QA directory for rendered page images."""

    safe_run_id = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in run_id)
    return Path(tempfile.mkdtemp(prefix=f"sst_docx_template_rendering_{safe_run_id}_"))


def render_docx_to_pngs(
    *,
    docx_path: Path,
    render_root: Path,
) -> RenderSmokeResult:
    """Render a DOCX to PNG page images under a temporary QA directory."""

    soffice = _find_soffice()
    if soffice is None:
        return RenderSmokeResult(
            status="skipped",
            page_count=None,
            render_dir=None,
            error="LibreOffice soffice executable was not found.",
        )
    try:
        import pypdfium2 as pdfium
    except Exception as exc:  # pragma: no cover - optional environment failure
        return RenderSmokeResult(
            status="skipped",
            page_count=None,
            render_dir=None,
            error=f"pypdfium2 is unavailable for PDF-to-PNG rendering: {exc}",
        )

    document_render_dir = render_root / _safe_dir_name(docx_path.stem)
    document_render_dir.mkdir(parents=True, exist_ok=True)
    convert_dir = document_render_dir / "pdf"
    convert_dir.mkdir(parents=True, exist_ok=True)
    profile_dir = document_render_dir / "lo-profile"
    profile_dir.mkdir(parents=True, exist_ok=True)

    env = _render_environment(profile_dir)
    cmd = [
        soffice,
        f"-env:UserInstallation=file://{profile_dir}",
        "--invisible",
        "--headless",
        "--norestore",
        "--convert-to",
        "pdf",
        "--outdir",
        str(convert_dir),
        str(docx_path.resolve()),
    ]
    proc = subprocess.run(
        cmd,
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    expected_pdf = convert_dir / f"{docx_path.stem}.pdf"
    if proc.returncode != 0 or not expected_pdf.exists():
        message = " ".join(part for part in (proc.stdout.strip(), proc.stderr.strip()) if part)
        return RenderSmokeResult(
            status="failed",
            page_count=None,
            render_dir=str(document_render_dir),
            error=message or "LibreOffice did not produce a PDF.",
        )

    try:
        pdf = pdfium.PdfDocument(str(expected_pdf))
        page_count = len(pdf)
        for page_index in range(page_count):
            page = pdf[page_index]
            bitmap = page.render(scale=2)
            image = bitmap.to_pil()
            image.save(document_render_dir / f"page-{page_index + 1}.png")
            _close_if_available(bitmap)
            _close_if_available(page)
        _close_if_available(pdf)
    except Exception as exc:
        return RenderSmokeResult(
            status="failed",
            page_count=None,
            render_dir=str(document_render_dir),
            error=f"PDF-to-PNG rendering failed: {exc}",
        )

    return RenderSmokeResult(
        status="passed",
        page_count=page_count,
        render_dir=str(document_render_dir),
        error=None,
    )


def _find_soffice() -> str | None:
    _prepend_bundled_override_bin()
    return shutil.which("soffice") or shutil.which("libreoffice")


def _prepend_bundled_override_bin() -> None:
    python_path = Path(sys.executable).resolve()
    for parent in python_path.parents:
        if parent.name == "dependencies":
            override_dir = parent / "bin" / "override"
            if override_dir.is_dir():
                current_path = os.environ.get("PATH", "")
                entries = [entry for entry in current_path.split(os.pathsep) if entry]
                if str(override_dir) not in entries:
                    os.environ["PATH"] = os.pathsep.join([str(override_dir), *entries])
            return


def _render_environment(profile_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["HOME"] = str(profile_dir)
    env.setdefault("XDG_CONFIG_HOME", str(profile_dir / "xdg_config"))
    env.setdefault("XDG_CACHE_HOME", str(profile_dir / "xdg_cache"))
    Path(env["XDG_CONFIG_HOME"]).mkdir(parents=True, exist_ok=True)
    Path(env["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)
    if sys.platform == "darwin" and Path("/private/tmp").is_dir():
        env["TMPDIR"] = "/private/tmp"
        env["TEMP"] = "/private/tmp"
        env["TMP"] = "/private/tmp"
    return env


def _safe_dir_name(value: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "-_ " else "_" for ch in value)
    cleaned = "_".join(cleaned.split())
    return cleaned[:120] or "rendered_docx"


def _close_if_available(value: object) -> None:
    close = getattr(value, "close", None)
    if callable(close):
        close()
