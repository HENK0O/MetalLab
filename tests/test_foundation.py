import pytest

from metallab.paths import workspace


def test_workspace_is_private(tmp_path):
    path = workspace(tmp_path / "lab")
    assert path.stat().st_mode & 0o777 == 0o700
    path.chmod(0o755)
    with pytest.raises(ValueError):
        workspace(path)
