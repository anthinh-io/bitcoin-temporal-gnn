"""The notebook: complete, valid code, and a setup cell that survives a second run."""

import json
import re
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from bitcointgnn.config import Config
from bitcointgnn.notebook import compare_auc, compare_live_run, live_config, table_html
from bitcointgnn.report import ATTENTION

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "attention_temporal_gcn.ipynb"
TAG = "attention-temporal-gcn-v1.0.0"


def cells(kind):
    content = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return ["".join(cell["source"]) for cell in content["cells"] if cell["cell_type"] == kind]


def test_every_code_cell_compiles():
    for source in cells("code"):
        compile(source, "cell", "exec")


def test_every_table_and_figure_of_the_chapter_has_one_heading():
    """Labels drop the chapter of the report: Table 5.6 is Table 6."""
    headings = re.findall(
        r"^#+ ((?:Table|Figure) \d+)\. ", "\n".join(cells("markdown")), re.MULTILINE
    )
    expected = [f"Table {n}" for n in range(1, 12)] + [f"Figure {n}" for n in range(1, 9)]
    assert sorted(headings) == sorted(expected)


def test_the_notebook_replays_saved_results_from_the_release_tag():
    setup = cells("code")[0]
    assert f'TAG = "{TAG}"' in setup
    assert "RETRAIN = False" in setup


def git(directory, *args):
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=directory,
        check=True,
        capture_output=True,
    )


@pytest.fixture
def fetch_repo():
    """The function of the setup cell, without the rest of the cell."""
    source = cells("code")[0]
    start = source.index("def fetch_repo(")
    end = source.index("\n\n\n", start)
    namespace = {"Path": Path, "subprocess": subprocess}
    exec(source[start:end], namespace)  # noqa: S102
    return namespace["fetch_repo"]


@pytest.fixture
def origin(tmp_path):
    """A repo with the tags v1 and v2 on two commits."""
    path = tmp_path / "origin"
    path.mkdir()
    git(path, "init", "-q")
    for tag in ("v1", "v2"):
        (path / "file.txt").write_text(tag)
        git(path, "add", "file.txt")
        git(path, "commit", "-q", "-m", tag)
        git(path, "tag", tag)
    return path.as_uri()


def test_a_second_run_of_the_setup_cell_reuses_the_clone(fetch_repo, origin, tmp_path):
    target = tmp_path / "clone"
    fetch_repo(origin, "v1", target)
    fetch_repo(origin, "v1", target)
    assert (target / "file.txt").read_text() == "v1"


def test_a_clone_at_another_tag_is_refused(fetch_repo, origin, tmp_path):
    target = tmp_path / "clone"
    fetch_repo(origin, "v1", target)
    with pytest.raises(RuntimeError, match="v1.*v2"):
        fetch_repo(origin, "v2", target)


def test_a_directory_that_is_not_a_clone_is_refused(fetch_repo, origin, tmp_path):
    target = tmp_path / "clone"
    target.mkdir()
    with pytest.raises(RuntimeError, match="v2"):
        fetch_repo(origin, "v2", target)


@pytest.mark.parametrize(("has_gpu", "epochs"), [(True, 100), (False, 10)])
def test_the_live_run_is_short_without_a_gpu(has_gpu, epochs):
    config = live_config(has_gpu)
    assert config == Config("btc_otc", 0.10, 1, ATTENTION, epochs=epochs)


def test_the_live_run_is_compared_with_the_saved_run_at_the_same_epochs(shipped_runs):
    saved = shipped_runs[("btc_otc", 0.10, 1, ATTENTION)]
    short = {"checkpoints": [{"epoch": 10, "auc_mean": 0.25}]}
    table = compare_live_run(short, shipped_runs)
    assert table["Epoch"].tolist() == ["10"]
    assert table["AUC, this session"].tolist() == ["0.2500"]
    assert table["AUC, saved run"].tolist() == [f"{saved['checkpoints'][0]['auc_mean']:.4f}"]


def test_a_retrained_grid_is_shown_next_to_the_saved_one(shipped_runs):
    table = compare_auc(shipped_runs, shipped_runs)
    assert table["AUC, retrained"].tolist() == table["AUC, saved runs"].tolist()
    assert table["AUC, saved runs"].iloc[0] == "0.6102 ± 0.0841"


def test_the_numbered_sections_are_those_of_the_report():
    """Sections of the report keep their number there without the chapter: 5.1.2 is 1.2."""
    headings = re.findall(r"^#+ (\d[\d.]*) (.+)$", "\n".join(cells("markdown")), re.MULTILINE)
    assert headings == [
        ("0.", "Setup"),
        ("1.", "Data"),
        ("1.1.", "Datasets"),
        ("1.2.", "Degree distribution"),
        ("1.3.", "Activity over time"),
        ("1.4.", "Cluster structure"),
        ("2.", "Experimental setup"),
        ("2.2.", "Hyperparameters"),
        ("3.", "Results"),
        ("3.1.", "Edge anomaly detection performance"),
        ("3.2.", "Contextual attention against mean pooling"),
        ("4.", "Discussion"),
        ("4.1.", "Case study"),
        ("4.2.", "Effect of anomalous edges in the GCN input"),
    ]


def test_the_setup_cell_installs_the_package_at_the_root_of_the_repo():
    assert '"install", "--quiet", str(REPO_DIR)]' in cells("code")[0]
    assert (NOTEBOOK.parents[1] / "pyproject.toml").exists()


def test_a_table_sets_text_and_background_together_for_light_and_dark_themes():
    html = table_html(pd.DataFrame({"Statistic": ["Nodes"], "Bitcoin-Alpha": ["3,783"]}))
    assert 'class="dataframe report-table"' in html
    assert "<td>3,783</td>" in html
    for theme in ("body.vscode-dark", "html[theme=dark]", 'body[data-jp-theme-light="false"]'):
        assert theme in html
    assert html.count("--table-text:") == html.count("--table-background:") == 2
    assert "color: var(--table-text)" in html
    assert "background: var(--table-background)" in html
