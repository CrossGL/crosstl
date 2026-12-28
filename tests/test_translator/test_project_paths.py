"""Resolved project paths preserve containment across Windows path namespaces."""

from pathlib import PurePosixPath, PureWindowsPath
from unittest.mock import Mock

import pytest

from crosstl.project.pipeline import _is_relative_to, _relpath


@pytest.mark.parametrize(
    "path,root,expected",
    [
        (r"\\?\C:\project\out\kernel.glsl", r"C:\project", "out/kernel.glsl"),
        (r"C:\project\out\kernel.glsl", r"\\?\C:\project", "out/kernel.glsl"),
        (r"\\?\C:\Project\out", r"c:\project", "out"),
        (r"\\?\C:\project", r"C:\project", "."),
        (r"\\?\UNC\server\share\project\out", r"\\server\share\project", "out"),
        (r"\\server\share\project\out", r"\\?\UNC\server\share\project", "out"),
        (r"\\?\unc\SERVER\SHARE\project\out", r"\\server\share\project", "out"),
        (r"\\?\C:\project\out", r"\\?\C:\project", "out"),
        (r"\\?\UNC\server\share\out", r"\\?\UNC\server\share", "out"),
        (r"C:\project\out", r"C:\project", "out"),
        (r"\\?\Volume{123}\project\out", r"\\?\Volume{123}\project", "out"),
    ],
)
def test_resolved_windows_namespace_paths_are_relative(path, root, expected):
    candidate = Mock(resolve=Mock(return_value=PureWindowsPath(path)))
    project = Mock(resolve=Mock(return_value=PureWindowsPath(root)))

    assert _relpath(candidate, project) == expected
    assert _is_relative_to(candidate, project)
    assert candidate.resolve.call_count == 2
    assert project.resolve.call_count == 2


@pytest.mark.parametrize(
    "path,root",
    [
        (r"\\?\D:\project\out", r"C:\project"),
        (r"\\?\C:\outside\out", r"C:\project"),
        (r"\\?\C:\project-other\out", r"C:\project"),
        (r"\\?\UNC\server\other\out", r"\\server\share"),
        (r"\\?\UNC\other\share\out", r"\\server\share"),
        (r"\\?\UNC\server\share\outside", r"\\server\share\project"),
        (r"\\?\Volume{123}\project\out", r"C:\project"),
        (r"\\.\C:\project\out", r"C:\project"),
    ],
)
def test_resolved_windows_paths_outside_project_are_rejected(path, root):
    candidate = Mock(resolve=Mock(return_value=PureWindowsPath(path)))
    project = Mock(resolve=Mock(return_value=PureWindowsPath(root)))

    assert not _is_relative_to(candidate, project)
    with pytest.raises(ValueError):
        _relpath(candidate, project)


def test_resolved_posix_path_preserves_literal_windows_namespace():
    path = PurePosixPath(r"/project/\\?\C:\out")
    candidate = Mock(resolve=Mock(return_value=path))
    project = Mock(resolve=Mock(return_value=PurePosixPath("/project")))

    assert _relpath(candidate, project) == r"\\?\C:\out"
    assert _is_relative_to(candidate, project)


@pytest.mark.parametrize("outside", [False, True])
def test_project_path_containment_resolves_symlinks(tmp_path, outside):
    root = tmp_path / "project"
    root.mkdir()
    target = (tmp_path if outside else root) / "target"
    target.mkdir()
    link = root / "link"
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"Symlink creation unavailable: {exc}")

    candidate = link / "kernel.glsl"
    assert _is_relative_to(candidate, root) is not outside
    if outside:
        with pytest.raises(ValueError):
            _relpath(candidate, root)
    else:
        assert _relpath(candidate, root) == "target/kernel.glsl"


@pytest.mark.parametrize(
    "error", [OSError("inaccessible"), RuntimeError("symlink loop")]
)
def test_project_path_resolution_errors_are_not_treated_as_relative(error):
    candidate = Mock(resolve=Mock(side_effect=error))
    project = Mock()

    with pytest.raises(type(error), match=str(error)):
        _relpath(candidate, project)
    with pytest.raises(type(error), match=str(error)):
        _is_relative_to(candidate, project)


@pytest.mark.parametrize("deleted_first", [False, True])
def test_expected_outputs_use_one_snapshot_during_parallel_replacement(
    monkeypatch, tmp_path, deleted_first
):
    from crosstl.project import pipeline

    # On NTFS the old handle can resolve to the delete-pending directory
    # while a second worker publishes the next version at the same path.
    project = PureWindowsPath(r"C:\project")
    deleted = PureWindowsPath(r"C:\$Extend\$Deleted\A17")
    root = tmp_path.resolve()
    calls = []

    def resolve(path):
        calls.append(path)
        if path == root:
            return project
        # A second lookup must not invalidate a successful containment check.
        if (calls.count(path) == 1) == deleted_first:
            return deleted
        return project / path.relative_to(root).as_posix()

    monkeypatch.setattr(pipeline, "_resolved_comparison_path", resolve)
    expected = pipeline._expected_artifact_identities(
        root,
        root / "out",
        [{"path": "a.metal"}, {"path": "b.metal"}],
        ["metal"],
        [None],
        set(),
    )
    assert expected == {
        ("a.metal", "metal", "out/metal/a.metal", None),
        ("b.metal", "metal", "out/metal/b.metal", None),
    }
    assert calls.count(root) == 1
    for name in ("a.metal", "b.metal"):
        assert calls.count(root / "out" / "metal" / name) == (2 if deleted_first else 1)


def test_retry_does_not_let_a_replaced_output_escape_the_project(monkeypatch, tmp_path):
    from crosstl.project import pipeline

    root = tmp_path.resolve()
    candidates = iter(
        [
            PureWindowsPath(r"C:\$Extend\$Deleted\A17"),
            PureWindowsPath(r"C:\outside\k.metal"),
        ]
    )

    def resolve(path):
        return PureWindowsPath(r"C:\project") if path == root else next(candidates)

    monkeypatch.setattr(pipeline, "_resolved_comparison_path", resolve)
    assert (
        pipeline._expected_artifact_identities(
            root, root / "out", [{"path": "k.metal"}], ["metal"], [None], set()
        )
        == set()
    )
