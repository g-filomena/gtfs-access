"""Run the notebooks from start to end, to check that they still work.

    python docs/notebooks/run.py supply ptal --out results
    python docs/notebooks/run.py --overpass http://127.0.0.1:12346/api --out results

When no name is provided, all the notebooks are run. The original files are not modified: the
notebooks with their outputs are saved in ``--out``, up to the cell that failed, if any. When
``--overpass`` is provided, only that server is used, rather than the public ones. The exit code
is the number of notebooks that failed.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError, CellTimeoutError, DeadKernelError

FOLDER = Path(__file__).resolve().parent


def run(name: str, out: Path, overpass: str | None = None, timeout: int = 18000) -> bool:
    """Run ``<name>.ipynb``, save it in ``out`` and return whether it was completed."""
    notebook = nbformat.read(FOLDER / f"{name}.ipynb", as_version=4)
    if overpass:
        source = f"import gtfs_access.osm\n\ngtfs_access.osm.OVERPASS_URLS = ({overpass!r},)"
        notebook.cells.insert(0, nbformat.v4.new_code_cell(source))
    client = NotebookClient(notebook, timeout=timeout, resources={"metadata": {"path": FOLDER}})
    start = time.perf_counter()
    try:
        client.execute()
        error = None
    except (CellExecutionError, CellTimeoutError, DeadKernelError) as raised:
        error = raised
    minutes = (time.perf_counter() - start) / 60
    out.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, out / f"{name}.ipynb")
    print(f"{name}: {'FAILED' if error else 'ran'} in {minutes:.1f} minutes", flush=True)
    if error:
        print(error, flush=True)
    return error is None


def main() -> int:
    names = sorted(path.stem for path in FOLDER.glob("*.ipynb"))
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", metavar="name", help=", ".join(names))
    parser.add_argument("--out", type=Path, required=True, help="folder for the notebooks run")
    parser.add_argument("--overpass", help="the only Overpass server to query, up to /api")
    args = parser.parse_args()
    unknown = set(args.names) - set(names)
    if unknown:
        parser.error(f"no notebook {', '.join(sorted(unknown))}")
    return sum(not run(name, args.out, args.overpass) for name in args.names or names)


if __name__ == "__main__":
    raise SystemExit(main())
