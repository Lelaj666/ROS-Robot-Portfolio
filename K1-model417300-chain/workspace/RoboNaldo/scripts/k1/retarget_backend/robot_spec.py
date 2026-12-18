"""K1 specification for the vendored retargeter, with URDF speed caps."""

from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "source/whole_body_tracking/whole_body_tracking/assets"
URDF = ASSETS / "booster_k1/K1_22dof.urdf"
joints = [joint for joint in ET.parse(URDF).getroot().findall("joint") if joint.get("type") != "fixed"]
K1 = SimpleNamespace(
    name="k1", root_body="Trunk", mjcf_path=ASSETS / "booster_k1/K1_22dof.xml",
    joint_names=tuple(joint.get("name") for joint in joints),
    tracked_bodies=("Trunk", "Head_2", "Left_Hip_Roll", "Left_Shank", "left_foot_link",
                    "Right_Hip_Roll", "Right_Shank", "right_foot_link",
                    "Left_Arm_2", "Left_Arm_3", "left_hand_link", "Right_Arm_2", "Right_Arm_3", "right_hand_link"),
    default_q=tuple(-1.3 if j.get("name") == "Left_Shoulder_Roll" else
                    1.3 if j.get("name") == "Right_Shoulder_Roll" else 0.0 for j in joints),
    motors=tuple(SimpleNamespace(velocity=float(joint.find("limit").get("velocity"))) for joint in joints),
)
ROBOT = K1
NUM_J = len(K1.joint_names)
