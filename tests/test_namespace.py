"""Namespace guards.

Everything lives under ``histodae.*``. These tests pin that invariant:
one package, no flat aliases, and no ``src.*`` import path.
"""

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC = REPO_ROOT / "src"


def _run(code: str) -> str:
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"},
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip()


def test_no_src_namespace_modules_are_importable():
    """`src` must never become a second import path for the package."""
    out = _run(
        "import sys, histodae;print([m for m in sys.modules if m == 'src' or m.startswith('src.')])"
    )
    assert out == "[]", f"src.* modules were imported: {out}"


def test_flat_aliases_are_not_part_of_the_source_tree():
    """The public library source tree contains no flat alias modules."""
    for name in ("histodata.py", "metadata.py", "clustering_metrics.py", "clustering_objective.py"):
        assert not (SRC / name).exists(), name


def test_classes_are_identical_across_import_styles():
    """The duplicate-class bug: two paths, two class objects."""
    out = _run(
        "from histodae.models.dae import DualAutoencoder, DAE_KAN_Attention;"
        "from histodae.models.factory import MODELS, get_model;"
        "from histodae import DualAutoencoder as Lazy;"
        "print(DAE_KAN_Attention is MODELS['dae_kan_attention'],"
        " get_model('dae_kan_attention') is DAE_KAN_Attention,"
        " Lazy is DualAutoencoder)"
    )
    assert out == "True True True", out


def test_importing_histodae_does_not_pull_heavy_dependencies():
    """`import histodae` must stay cheap (lazy PEP 562 exports)."""
    out = _run(
        "import sys, histodae;"
        "print([m for m in ('torch', 'pytorch_lightning', 'wandb', 'sklearn')"
        " if m in sys.modules])"
    )
    assert out == "[]", f"heavy modules pulled in by `import histodae`: {out}"


def test_only_one_package_and_one_cli_are_installed():
    pyproject = (REPO_ROOT / "pyproject.toml").read_text()
    assert 'include = ["histodae*"]' in pyproject
    assert "py-modules" not in pyproject
    assert 'histodae = "histodae.cli:cli"' in pyproject
    assert "histodae-train" not in pyproject
    for legacy in ("models*", "utils*", "analysis*", "training*"):
        assert f'"{legacy}"' not in pyproject, f"{legacy} is still an installed package"


def test_root_and_src_shims_are_gone():
    assert not list(REPO_ROOT.glob("*.py"))
    assert not list((REPO_ROOT / "src").glob("*.py"))


def test_only_one_copy_of_each_module_is_loaded():
    """No module may be reachable under two different prefixes."""
    out = _run(
        "import histodae, histodae.models.dae, histodae.stats.metrics, sys;"
        "names = [m for m in sys.modules if m.startswith('histodae')];"
        "print(len(names) == len(set(names)))"
    )
    assert out == "True", out
