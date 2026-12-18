"""Copy the existing K1 description and complete USD bundle into RoboNaldo."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--description", type=Path, default=Path("/workspace/IFI_BOOSTER_MIMIC/booster_assets-main/robots/K1"))
parser.add_argument("--usd-bundle", type=Path, default=Path("/workspace/IFI_BOOSTER_MIMIC/.cache/k1"))
parser.add_argument("--license", type=Path, default=Path("/workspace/IFI_BOOSTER_MIMIC/booster_assets-main/LICENSE"))
args = parser.parse_args()
destination = ROOT / "source/whole_body_tracking/whole_body_tracking/assets/booster_k1"
urdf = args.description / "K1_22dof.urdf"
tree = ET.parse(urdf)
meshes = {mesh.get("filename") for mesh in tree.iter("mesh")}
files = {Path("K1_22dof.urdf"): urdf, Path("K1_22dof.xml"): args.description / "K1_22dof.xml",
         Path("LICENSE"): args.license}
for mesh in meshes:
    files[Path(mesh)] = args.description / mesh
for name in ["K1_22dof.usd", "configuration/K1_22dof_base.usd",
             "configuration/K1_22dof_physics.usd", "configuration/K1_22dof_sensor.usd"]:
    files[Path("usd") / name] = args.usd_bundle / name

hashes = {}
for relative, source in files.items():
    if not source.is_file():
        raise FileNotFoundError(source)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    target = destination / relative
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() != digest:
        raise RuntimeError(f"Existing file differs; refusing to overwrite: {target}")
    hashes[str(relative)] = digest
for relative, source in files.items():
    target = destination / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        shutil.copy2(source, target)
manifest = {
    "description_source": str(args.description.resolve()),
    "usd_bundle_source": str(args.usd_bundle.resolve()), "sha256": hashes,
}
(destination / "source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(f"K1_ASSETS_READY {destination} ({len(files)} files; {len(meshes)} mesh dependencies)")
