"""Validate GLSL ES extensions absent from glslang on a driver that advertises them."""

from __future__ import annotations

import re
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

from . import linking, probes
from .model import Feature, Result

# Limit the driver check to the stages and operations of these native ES templates.
_PROBES = {
    ("clip-distance", "vertex"): ("GL_EXT_clip_cull_distance", "gl_ClipDistance"),
    ("cull-distance", "vertex"): ("GL_EXT_clip_cull_distance", "gl_CullDistance"),
    ("viewport-index", "fragment"): ("GL_OES_viewport_array", "gl_ViewportIndex"),
}


@dataclass(frozen=True)
class DriverCheck:
    extension: str
    builtin: str
    diagnostic: str

    def unsupported(self, error: str) -> bool:
        """Only glslang's unsupported-extension error may be retried."""
        return bool(
            re.fullmatch(
                rf"ERROR: 0:\d+: '#extension' : extension not supported: {self.extension}",
                error,
            )
        )

    def uses(self, source: str) -> bool:
        text = re.sub(r"//[^\n]*|/\*.*?\*/", "", source, flags=re.DOTALL)
        # The round trip may redeclare the vertex array even after losing
        # its store. Require a write to the element exercised by the probe.
        operation = rf"\b{self.builtin}\b"
        if self.builtin != "gl_ViewportIndex":
            operation += r"\s*\[\s*0u?\s*\]\s*=(?!=)"
        return bool(
            re.search(
                rf"(?m)^[ \t]*#extension[ \t]+{self.extension}[ \t]*:[ \t]*require[ \t]*$",
                text,
            )
            and re.search(operation, text)
        )

    def judge(
        self, result: Result, translated: str, *, partner: Feature | None = None
    ) -> Result:
        """Check both unmodified shaders in the same ES driver context, including on a compile-only run."""
        # A matrix result identifies the input language. The ES control is the target's own probe.
        feature = partner or result.feature
        native = probes.build(feature, "gles").source
        diagnostic = f"glslangValidator: {self.diagnostic}"
        subject = "the target's own probe" if partner else "the probe itself"
        untested = replace(
            result,
            outcome="untested",
            validator="",
            detail=f"{subject} is rejected: {self.diagnostic}",
        )
        if not self.uses(native):
            return untested

        job = {
            "id": 0,
            "stage": feature.stage,
            "sources": [native, translated or native],
            "extension": self.extension,
        }
        with tempfile.TemporaryDirectory(prefix="crosstl-gles-") as root:
            records, context = linking._link_chunk(
                "opengles", [job], Path(root, "driver")
            )
        record = records.get(0)
        if not context or not record or record.get("extension") != self.extension:
            return untested
        compiler = f"{context} ({record['version']})"
        if record["native"]["status"] != "linked":
            reason = linking._said(record["native"])
            return replace(
                untested,
                detail=f"{untested.detail}\nOn {compiler}, the native shader {reason}",
            )
        if result.outcome != "supported":
            # Keep any unrelated compiler error, placeholder or translator refusal.
            return replace(result, detail=f"{result.detail}\n{diagnostic}")
        if record["translated"]["status"] != "linked":
            reason = linking._said(record["translated"])
            return replace(
                result,
                outcome="wrong",
                validator=compiler,
                detail=f"on {context}, the translation {reason}\n{diagnostic}",
            )
        if not self.uses(translated):
            return replace(
                result,
                outcome="wrong",
                validator=compiler,
                detail=f"translation lost {self.builtin} or {self.extension}\n{diagnostic}",
            )
        return replace(
            result,
            # The vertex worker reads the exact pair that passed these driver checks.
            sources=(
                (native, translated)
                if not partner and not result.into and feature.stage == "vertex"
                else result.sources
            ),
            validator=compiler,
            linked=context,
            detail=f"compiled and linked by {compiler}\n{diagnostic}",
        )


def retry(feature: Feature, language: str, diagnostic: str) -> DriverCheck | None:
    if language != "gles" or feature.language != language or feature.target:
        return None
    entry = _PROBES.get((feature.name, feature.stage))
    if entry:
        check = DriverCheck(*entry, diagnostic)
        if check.unsupported(diagnostic):
            return check
    return None
