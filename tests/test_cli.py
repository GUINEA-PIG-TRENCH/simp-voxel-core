import json
from pathlib import Path

from simp_voxel_core.cli import main as cli_main


def test_cli_bench_and_demo_exports(tmp_path: Path, capsys) -> None:
    rc_b = cli_main(["bench", "--grids", "6x3x3,8x4x4", "--json"])
    assert rc_b == 0
    bench_out = json.loads(capsys.readouterr().out)
    assert len(bench_out["rows"]) == 2
    assert bench_out["rows"][0]["grid"] == "6x3x3"

    export_dir = tmp_path / "demo_out"
    rc_d = cli_main([
        "demo", "--nx", "6", "--ny", "3", "--nz", "3",
        "--max-iter", "4", "--export-dir", str(export_dir), "--json",
    ])
    assert rc_d == 0
    demo_out = json.loads(capsys.readouterr().out)
    assert demo_out["proof_verified"] is True
    assert (export_dir / "cantilever.stl").is_file()
    assert (export_dir / "cantilever.vti").is_file()
    assert (export_dir / "proof.json").is_file()
