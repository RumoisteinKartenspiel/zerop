"""Write paper.ipynb, extended_data.ipynb and supplement.ipynb (build products). Text and layout: structure.py and nm_supplement.py. The cell lists of the
first draft were removed on 2026-12-22 (git history has them); make_paper.sh executes the notebooks."""
import nbformat as nbf
from pathlib import Path
HERE = Path(__file__).resolve().parent


def build(cells, name):
    nb = nbf.v4.new_notebook(); nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, HERE / name)


if __name__ == "__main__":
    from structure import structure
    m, e, s = structure()
    build(m, "paper.ipynb"); build(e, "extended_data.ipynb"); build(s, "supplement.ipynb"); print("notebooks written")
