"""Build the thin, unsigned local Explorer MCPB from the checked-in manifest and launcher."""

import argparse
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


def build(destination: Path) -> None:
    if destination.suffix != ".mcpb":
        raise ValueError("The output filename must end in .mcpb")
    source = Path(__file__).resolve().parents[1] / "examples" / "desktop" / "extension"
    manifest = (source / "manifest.json").read_bytes()
    entry = json.loads(manifest)["server"]["entry_point"]
    contents = {"manifest.json": manifest, entry: (source / entry).read_bytes()}
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name, data in contents.items():
            info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compress_type=ZIP_DEFLATED)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as staging:
        finished = Path(staging) / "bundle"
        finished.write_bytes(buffer.getvalue())
        finished.replace(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    build(args.destination)
    print(args.destination.resolve())
