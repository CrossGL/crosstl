"""Choose a varying companion only for an exact row or two matching matrix entries."""

from __future__ import annotations

from . import vulkan_clip, vulkan_derivatives, vulkan_helper_lane, vulkan_interpolants
from .model import DIRECTIONS, PAIR, Feature, Result


def supports(feature: Feature, *, draw=False, paired=False) -> bool:
    # The direct ES rows already have their own driver-side projections.
    if feature.language == "gles" and not paired:
        return False
    return (
        (not paired and vulkan_helper_lane.supports(feature))
        or vulkan_clip.supports(feature)
        or vulkan_derivatives.supports(feature, draw=draw)
        or vulkan_interpolants.supports(feature)
    )


def counterpart(language: str, name: str, target: str) -> str:
    return (
        vulkan_clip.counterpart(language, name, target)
        or vulkan_derivatives.counterpart(language, name, target)
        or vulkan_interpolants.counterpart(language, name, target)
    )


def partners(source: Feature, target: Feature) -> bool:
    return (
        source.language != target.language
        and supports(source, paired=True)
        and supports(target, paired=True)
        and target.name == counterpart(source.language, source.name, target.language)
    )


def profile(language: str, name: str) -> str:
    return vulkan_derivatives.profile(language, name) if language == "rust" else ""


def accepts(result: Result) -> bool:
    """Check both compiler profiles and rule out a substituted reference."""
    feature = result.feature
    if result.reference or not supports(
        feature, draw=True, paired=result.direction == PAIR
    ):
        return False
    if result.direction == PAIR:
        name = counterpart(feature.language, feature.name, result.into)
        return bool(
            name
            and result.into != feature.language
            and result.partner_target == profile(result.into, name)
        )
    return result.direction in DIRECTIONS and not (result.into or result.partner_target)


def family(feature: Feature):
    if vulkan_helper_lane.supports(feature):
        return vulkan_helper_lane
    if vulkan_clip.supports(feature):
        return vulkan_clip
    if vulkan_interpolants.opcode(feature.language, feature.name):
        return vulkan_interpolants
    return vulkan_derivatives
