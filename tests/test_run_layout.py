"""Documented run layout helpers stay aligned with the public directories."""

from histodae.io.layout import RUN_ROOT, RUN_SUBDIRS, run_artifact, run_dir


def test_run_layout_points_at_auto_analysis():
    assert str(RUN_ROOT) == "auto_analysis"
    assert "checkpoints" in RUN_SUBDIRS
    assert "embeddings" in RUN_SUBDIRS
    assert run_dir("example") == RUN_ROOT / "example"
    assert run_artifact("example", "embeddings") == RUN_ROOT / "example" / "embeddings"
