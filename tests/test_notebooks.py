"""Every notebook runs from start to end and writes its figure. Slow: run with  pytest --notebooks"""
import pytest

# notebook: file it writes (relative to the root of the project)
NOTEBOOKS = {
    "01_fit_3P1.ipynb": "paper/data/fits/fit_3P1.npz",
    "02_fit_1P1.ipynb": "paper/data/fits/fit_1P1.npz",
    "fig1_model_and_tuning.ipynb": "paper/figures/fig1.pdf",
    "fig2_3P1_polarizability.ipynb": "paper/figures/fig2.pdf",
    "fig3_1P1_polarizability.ipynb": "paper/figures/fig3.pdf",
    "fig4_angle_tuning.ipynb": "paper/figures/fig4.png",
    "fig6_lifetime_selection.ipynb": "paper/figures/fig6.pdf",
    "fig7_ground_state.ipynb": "paper/figures/fig7.pdf",
    "fig8_angle_wavelength_maps.ipynb": "paper/figures/fig8.png",
    "paper_numbers.ipynb": "paper/results/paper_numbers.txt",
}


def test_all_notebooks_are_listed(root):
    assert sorted(path.name for path in (root / "paper" / "notebooks").glob("*.ipynb")) == sorted(NOTEBOOKS)


def test_notebooks_are_saved_without_outputs_and_absolute_paths(root):
    nbformat = pytest.importorskip("nbformat")
    for name in NOTEBOOKS:
        notebook = nbformat.read(root / "paper" / "notebooks" / name, as_version = 4)
        for cell in notebook.cells:
            if cell.cell_type == "code":
                assert not cell.outputs, f"{name}: clear the outputs before committing"
                assert "C:/" not in cell.source and "C:\\" not in cell.source, f"{name}: absolute path"


@pytest.mark.notebooks
def test_example_notebook_runs(root):
    """The introductory notebook is saved with its outputs, so that it can be read on GitHub: here it is only executed."""
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    notebook = nbformat.read(root / "examples" / "getting_started.ipynb", as_version = 4)
    nbclient.NotebookClient(notebook, timeout = 600, kernel_name = "python3",
                            resources = {"metadata": {"path": str(root / "examples")}}).execute()


@pytest.mark.notebooks
@pytest.mark.parametrize("name", NOTEBOOKS)
def test_notebook_runs(name, root):
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    notebook = nbformat.read(root / "paper" / "notebooks" / name, as_version = 4)
    written = root / NOTEBOOKS[name]
    before = written.stat().st_mtime_ns if written.exists() else None
    nbclient.NotebookClient(notebook, timeout = 3600, kernel_name = "python3",
                            resources = {"metadata": {"path": str(root / "paper" / "notebooks")}}).execute()
    assert written.exists() and written.stat().st_mtime_ns != before, f"{name} did not write {NOTEBOOKS[name]}"
