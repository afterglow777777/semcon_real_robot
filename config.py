"""Everything that belongs to this robot cell.
Configured for the dual-arm reBot B601-RS + gripper_cheap + D435i + D405 workcell on Windows.
Switch ARM_SIDE ("left" or "right", or set env var SEMCON_ARM_SIDE) to choose which arm runs the single-arm SemCon loop."""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent

# ------------------------------------------------------------------ arm selection ("left" or "right")
ARM_SIDE = os.environ.get("SEMCON_ARM_SIDE", "left").strip().lower()
assert ARM_SIDE in ("left", "right"), f"ARM_SIDE must be 'left' or 'right', got {ARM_SIDE!r}"

_CELL_PROFILES = {
    "left": dict(
        can_channel="can1@1000000",        # Verified live: physical LEFT arm is enumerated as can1 in current Windows session
        wrist_serial="262422273589",       # Verified live: upright D405 on physical LEFT arm
        motor_zero_rad=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        motor_limits_rad=[[-2.8, 2.8], [0.0, 3.14], [0.0, 3.14], [-1.57, 1.57], [-1.57, 1.57], [-3.14, 3.14]],
        table_z=0.0011,                    # From 25mm optical-breadboard calibration (robot.local.json)
        # Official folded zero park/photo pose (post_photo_q_rad = [0,0,0,0,0,0] from robot.local.json startup_pose)
        q_photo=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        t_base_front=[
            [-0.210211, -0.821149,  0.530590,  0.008070],
            [-0.977640,  0.173415, -0.118946, -0.255087],
            [ 0.005660, -0.543729, -0.839242,  0.493105],
            [ 0.0,       0.0,       0.0,       1.0],
        ],
        # Calibrated gripper mapping & torque_ramp_hold policy (from E:\robot\calibration\grippers\20261205_214330_f10bfc & robot.local.json)
        gripper=dict(
            min_gap_m=0.0,
            max_gap_m=0.081,
            gap_m_motor_rad=[
                [0.000, -0.05120429098606109],
                [0.010,  0.5196053624153137],
                [0.020,  1.101965880393982],
                [0.030,  1.712827730178833],
                [0.040,  2.252896451950073],
                [0.055,  3.212631416320801],
                [0.066,  3.7856040477752684],
                [0.081,  4.743352603912354],
            ],
            kp=50.0,
            kd=4.0,
            closing_kd=1.2,
            closure_control="torque_ramp_hold",
            startup_torque_nm=1.0,
            contact_torque_nm=1.2,
            hold_torque_nm=1.2,
            contact_release_torque_nm=0.92,
            torque_ramp_s=0.3,
            max_speed_rad_s=2.0,
            max_accel_rad_s2=4.0,
            gap_tolerance_m=0.002,
            settle_velocity_rad_s=0.02,
            settle_s=0.15,
        ),
    ),
    "right": dict(
        can_channel="can0@1000000",        # Verified live: physical RIGHT arm is enumerated as can0 in current Windows session
        wrist_serial="262622274851",       # Verified live: D405 on physical RIGHT arm
        motor_zero_rad=[0.0, 0.0, 0.0, 0.0, 0.0, -3.141592653589793],  # Right arm J6 mounted 180 deg offset so camera stays on top
        motor_limits_rad=[[-2.8, 2.8], [0.0, 3.14], [0.0, 3.14], [-1.57, 1.57], [-1.57, 1.57], [-6.283185307179586, 0.0]],
        table_z=0.0018,                    # From 25mm optical-breadboard calibration (robot.local.json)
        # Official folded zero park/photo pose (post_photo_q_rad = [0,0,0,0,0,0] from robot.local.json startup_pose)
        q_photo=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        t_base_front=[
            [-0.193264, -0.824097,  0.532460,  0.003816],
            [-0.981145,  0.161225, -0.106591,  0.286953],
            [ 0.001996, -0.543021, -0.839717,  0.492142],
            [ 0.0,       0.0,       0.0,       1.0],
        ],
        # Calibrated gripper mapping & torque_ramp_hold policy (from E:\robot\calibration\grippers\20261205_214330_f10bfc & robot.local.json)
        gripper=dict(
            min_gap_m=0.0,
            max_gap_m=0.082,
            gap_m_motor_rad=[
                [0.000, -0.06347614377737046],
                [0.020,  1.0293011903762816],
                [0.040,  2.2249855041503905],
                [0.060,  3.383931016921997],
                [0.082,  4.673402976989746],
            ],
            kp=50.0,
            kd=4.0,
            closing_kd=1.2,
            closure_control="torque_ramp_hold",
            startup_torque_nm=1.0,
            contact_torque_nm=1.2,
            hold_torque_nm=1.2,
            contact_release_torque_nm=0.92,
            torque_ramp_s=0.3,
            max_speed_rad_s=2.0,
            max_accel_rad_s2=4.0,
            gap_tolerance_m=0.002,
            settle_velocity_rad_s=0.02,
            settle_s=0.15,
        ),
    ),
}
_P = _CELL_PROFILES[ARM_SIDE]
_G = _P["gripper"]

CAN_CHANNEL = _P["can_channel"]
CAN_HOST_ID = 253
FRONT_SERIAL = "247122071470"      # Intel RealSense D435i (USB 3.2)
WRIST_SERIAL = _P["wrist_serial"]  # Intel RealSense D405 on chosen arm

# Standard B601-RS fingers without external wired tactile pads -> motor-torque force & load estimation
TOUCH_MODE = "motor_estimate"
TOUCH_SENSOR_FACTORY = None

# ------------------------------------------------------------------ cell measurements
TABLE_Z = _P["table_z"]
Q_PHOTO = _P["q_photo"]
T_BASE_FRONT = _P["t_base_front"]

# Official Seeed D405_305_Mount wrist camera pose in gripper frame G (from ReBot_Arm_RS.urdf + d405.urdf)
T_TCP_WRIST = [
    [ 0.999963, -0.006768,  0.005353, -0.009075],
    [ 0.003071,  0.858856,  0.512208, -0.107614],
    [-0.008065, -0.512172,  0.858845, -0.093727],
    [ 0.0,       0.0,       0.0,       1.0],
]

# ------------------------------------------------------------------ official Seeed motion planner & hardware parameters
OFFICIAL_MOTION_PYTHON = r"E:\reBot-DevArm-main\taskgeo_dual_windows\.venv-motion\python.exe"
OFFICIAL_SDK_ROOT = r"E:\reBot-DevArm-main\taskgeo_dual_windows\references\reBotArm_control_py"
URDF_PATH = r"E:\reBot-DevArm-main\taskgeo_dual_windows\references\reBotArm_control_py\urdf\RS\urdf\ReBot_Arm_RS.urdf"
OFFICIAL_TRAJ_DT = 0.01            # Official RebotArmEndPose trajectory sampling period (100 Hz MIN_JERK)
WRIST_CAM_MASS_KG = 0.072

# Measured pad-centre TCP on physical B601-RS gripper (151.21 mm along link6 +Z, +90 deg about Z so G +x = link6 +y)
T_LINK6_TCP = [
    [0.0, -1.0, 0.0, 0.0],
    [1.0,  0.0, 0.0, 0.0],
    [0.0,  0.0, 1.0, 0.15121],
    [0.0,  0.0, 0.0, 1.0],
]
# Official ReBot_Arm_RS.urdf joint limits mapped to RobotModel (q_kin = -q_motor)
Q_LOWER = [-2.80, -3.14, -3.14, -1.57, -1.57, -3.14]
Q_UPPER = [ 2.80,  0.00,  0.00,  1.57,  1.57,  3.14]
# Collision boxes in G covering both D405 body and the full D405_305_Mount.STL bracket
TOOL_BOXES = [
    ((-0.025, -0.140, -0.127), (0.025, -0.080, -0.075)),
    ((-0.025, -0.085, -0.127), (0.025, -0.023, -0.064)),
]

KIN_SIGN = [-1.0, -1.0, -1.0, -1.0, -1.0, -1.0]
MOTOR_ZERO_RAD = _P["motor_zero_rad"]
# Official Seeed rebotarm_rs.yaml MIT gains (500 Hz continuous loop, zero software torque-disable limits)
ARM_MIT_KP = [50.0, 150.0, 150.0, 50.0, 50.0, 50.0]
ARM_MIT_KD = [3.0, 10.0, 10.0, 5.0, 4.0, 4.0]
MOTOR_LIMITS_RAD = _P["motor_limits_rad"]
CONTROL_HZ = 500.0
ARM_BLOCK_ENABLED = False          # Disabled: do not abort trajectories on motor-torque estimation spikes

# ------------------------------------------------------------------ calibrated gripper parameters
GRIPPER_SPEC = _G
GRIPPER_GAP_RAD_TABLE = _G["gap_m_motor_rad"]
GRIPPER_MIN_GAP_M = _G["min_gap_m"]
GRIPPER_MAX_GAP_M = _G["max_gap_m"]
GRIPPER_MIT_KP = _G["kp"]                                          # 50.0 (position/opening mode)
GRIPPER_MIT_KD = _G["kd"]                                          # 4.0  (position/opening mode)
GRIPPER_CLOSING_KD = _G["closing_kd"]                              # 1.2  (torque_ramp_hold mode, kp=0.0)
GRIPPER_CLOSURE_CONTROL = _G["closure_control"]                    # "torque_ramp_hold"
GRIPPER_STARTUP_TORQUE_NM = _G["startup_torque_nm"]                # 1.0 N*m
GRIPPER_CONTACT_TORQUE_NM = _G["contact_torque_nm"]                # 1.2 N*m
GRIPPER_HOLD_TORQUE_NM = _G["hold_torque_nm"]                      # 1.2 N*m
GRIPPER_CONTACT_RELEASE_TORQUE_NM = _G["contact_release_torque_nm"]  # 0.92 N*m
GRIPPER_TORQUE_RAMP_S = _G["torque_ramp_s"]                        # 0.3 s
GRIPPER_MAX_SPEED_RAD_S = _G["max_speed_rad_s"]                    # 2.0 rad/s
GRIPPER_MAX_ACCEL_RAD_S2 = _G["max_accel_rad_s2"]                  # 4.0 rad/s^2
GRIPPER_GAP_TOLERANCE_M = _G["gap_tolerance_m"]                    # 0.002 m
GRIPPER_SETTLE_VEL_RAD_S = _G["settle_velocity_rad_s"]             # 0.02 rad/s
GRIPPER_SETTLE_S = _G["settle_s"]                                  # 0.15 s
KP_FINGER = 35000.0                                                # Kept for upper-stack protocol & fake_drivers compatibility

# ------------------------------------------------------------------ motion speed & startup lifecycle (from robot.local.json)
MOTION_SPEED_SCALE = max(0.25, min(2.5, float(os.environ.get("SEMCON_SPEED_SCALE", "2.0"))))
JOINT_SPEED_MAX = round(0.5 * MOTION_SPEED_SCALE, 3)         # rad/s (2x default -> 1.0 rad/s; base 0.5 in robot.local.json)
JOINT_ACCEL_MAX = round(2.0 * MOTION_SPEED_SCALE, 3)         # rad/s^2 (2x default -> 4.0 rad/s^2)
JOINT_JERK_MAX = round(10.0 * MOTION_SPEED_SCALE, 3)         # rad/s^3 (2x default -> 20.0 rad/s^3)
RETURN_JOINT_SPEED_MAX = round(0.6 * MOTION_SPEED_SCALE, 3)  # rad/s (2x default -> 1.2 rad/s for startup_zero & return)
FINGER_SPEED_MAX = round(0.04 * MOTION_SPEED_SCALE, 4)       # m/s per finger (2x default -> 0.08 m/s)
STARTUP_TO_ZERO = True        # Move smoothly from passive origin_q -> [0,0,0,0,0,0] via official MIN_JERK on activation
RETURN_TARGET = "origin"      # Return all joints to exact startup origin_q (routed safely via folded zero [0,0,0,0,0,0])
AUTO_ZERO_ON_ERROR = os.environ.get("SEMCON_AUTO_ZERO_ON_ERROR", "1").strip().lower() not in ("0", "false", "no")  # Always lift & return to folded zero Q_PHOTO on any failure/error/stop

# ------------------------------------------------------------------ cameras
FRONT = dict(W=1280, H=720, fps=30)      # D435i (USB 3.2), full 30 FPS for live dynamic tracking
WRIST = dict(W=848, H=480, fps=15)       # 2x D405 (USB 3.2), 15 FPS so all 3 cameras stream concurrently on one USB 3.2 hub without frame drops
N_DEPTH_FRONT, N_DEPTH_WRIST = 5, 3      # depth frames merged into one picture

# ------------------------------------------------------------------ models and accounts
GOOGLE_KEY_FILE = str(HERE / ".keys" / ".google_api_key")
GOOGLE_PROJECT = "first-hearth-442707-f0"
DEEPSEEK_KEY_FILE = str(HERE / ".keys" / ".deepseek_api_key")
OPENAI_KEY_FILE = str(HERE / ".keys" / ".openai_api_key")
OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
DASHSCOPE_KEY_FILE = str(HERE / ".keys" / ".dashscope_api_key")
DASHSCOPE_BASE_URL = os.environ.get("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
REMOTE_VLM_URL = "http://143.89.47.122:8788"
REMOTE_VLM_TOKEN_FILE = str(HERE / ".keys" / ".qwen_vlm_token")
BRAIN_MODEL = "gpt-5.5"                 # Clean GitHub V3 single-stage Brain via official OpenAI API (e.g. gpt-5.5 / gpt-5.4 / gpt-5.4-mini)
INSPECTOR_MODEL = "gpt-5.4-mini"        # Fast closed-loop visual + physical Inspector via official OpenAI API (e.g. gpt-5.4-mini / gpt-5.5)
VOICE_TRANSCRIBE_MODEL = "gpt-4o-mini-transcribe"  # OpenAI speech-to-text for Chinese/English/mixed voice commands
VOICE_GROUND_MODEL = "gpt-5.4-mini"     # OpenAI scene-grounded voice/Chinese -> English instruction alignment

# Only used with --brain_model v22g. Keep the model and its switchable LoRA on the server.
V22G_HOST = os.environ.get("SEMCON_V22G_HOST", "isaac-xchenkp")
V22G_GPUS = os.environ.get("SEMCON_V22G_GPUS", "0,1")
# Shared by both two-stage planners. Defaults from semcon_open_v22g/eval_libero_decoupled.py.
V22G_PROFILE = dict(
    touch=dict(grip_n=6.0, max_n=14.0, friction=0.6, width_mm=None, load_n=None),
    max_line_cm=55.0, line_cm=15.0, lift_cm=12.0, turn_deg=90.0, radius_m=0.032,
)

# ------------------------------------------------------------------ TaskGeo & SAM 2.1 acceleration
TASKGEO_GPU = True        # taskgeo_gpu.py: the original's method computed on the GPU. False = the original planner
TASKGEO_COMPLETION = os.environ.get("SEMCON_TASKGEO_COMPLETION", "0").strip().lower() in ("1", "true", "yes")
TASKGEO_VOXEL = None      # m. None = all points. 0.0015 thins the cloud first: faster close to the object, but other grasps may win
FAST_COLLISION = os.environ.get("SEMCON_FAST_COLLISION", "1").strip().lower() not in ("0", "false", "no")
# Dual-arm execution policy: strictly one arm moves per phase while the idle peer stays parked at Q_PHOTO (zero inter-arm collision)
DUAL_SEQUENTIAL_ONLY = os.environ.get("SEMCON_DUAL_SEQUENTIAL", "1").strip().lower() not in ("0", "false", "no")
SAM_ROI = (0, 58, 925, 700)   # (x0, y0, x1, y1) tabletop workspace crop in 1280x720 D435i view (excludes parked arm at x>=925); None = full frame
SAM_DEPTH_GUIDED = True       # Prompt SAM only on pixels elevated >5.5 mm above fitted 3D table plane (plus bright/colored thin objects)
SAM_BFLOAT16 = True           # Run SAM 2.1 Hiera-Large under bfloat16 Tensor Core autocast (faster & halves VRAM)
OBJECT_GRASP_CACHE = False    # Clean GitHub default: run fresh GPU TaskGeo (~0.14s) without cross-step grasp caching
SCENE_PRECOMPUTE_GRASPS = False         # Clean GitHub default: no background scene precompute thread
SCENE_PRECOMPUTE_MAX_OBJECTS = 12
FAST_CLEAR_VIEW = False                 # Clean GitHub default: standard retract_photo between beats
FAST_CLEAR_VIEW_MAX_OCCLUSION = 0.08
DYNAMIC_TRACK_GRASP = False             # Clean GitHub default: only ONLINE_FOLLOW controls closed-loop follow
ONLINE_FOLLOW_WRIST_HANDOFF = False     # Keep False until T_TCP_WRIST is hand-eye calibrated against T_BASE_FRONT
TRACK_COMMIT_LEAD_S = 0.10    # Retain the already scheduled prefix while validating a correction.
TRACK_MAX_FRAME_AGE_S = 0.22  # Maximum acquisition-to-install delay (covers registration + IK + Ruckig + placement check).
TRACK_FOLLOW_POS_THRESH_M = 0.010       # 10 mm object translation triggers live Ruckig grasp-pose following
TRACK_FOLLOW_YAW_THRESH_DEG = 8.5       # 8.5 deg object yaw triggers live grasp-pose following
TRACK_FOLLOW_MAX_STEP_M = 0.18          # Follow hand-moved object up to 18 cm in a single step (cumulative unlimited)
TRACK_FOLLOW_MAX_STEP_DEG = 75.0        # Follow hand-rotated object up to 75 deg in a single step
TRACK_FOLLOW_CONFIRM_POS_M = 0.016      # Inter-frame consistency tolerance while user is actively sliding the object
TRACK_FOLLOW_CONFIRM_YAW_DEG = 9.0      # Inter-frame yaw consistency tolerance (blocks random cylinder yaw jitter)
TRACK_SEARCH_WIN_PX = 240               # Wide ROI search window (+/-240 px ~= +/-13 cm/frame) without jumping to distant twins
TRACK_HAND_OCCLUSION_GRACE_S = 0.75     # Grace window while user hand briefly enters camera view to move the object
# Upstream e830d8d SAM 2.1 streaming video + 6-DOF closed-loop follow on two-finger grasp approaches (Windows B601-RS adapted)
ONLINE_FOLLOW = os.environ.get("SEMCON_ONLINE_FOLLOW", "0").strip().lower() in ("1", "true", "yes")
ONLINE_FOLLOW_SPEED_MAX = round(0.25 * MOTION_SPEED_SCALE, 3)  # rad/s cap during closed-loop following (2x default -> 0.50 rad/s)
ONLINE_FOLLOW_TTL_S = 0.80              # max observation age before holding for next fresh frame (s)
ONLINE_FOLLOW_DEADLINE_S = 90.0         # total time budget for one closed-loop follow approach (s)
ONLINE_FOLLOW_STREAM_TIMEOUT_S = 2.0    # wait timeout for next camera frame in Stream.next() (s)
ONLINE_FOLLOW_Q_MARGIN_RAD = 0.08       # measured encoder noise margin at mechanical limits (e.g. J2/J3=0 at Q_PHOTO)
ONLINE_FOLLOW_JAW_TOL_M = 0.025         # physical gripper_cheap opening tolerance vs commanded pre-open width (m)
ONLINE_FOLLOW_LAG_RAD = 0.45            # relaxed MIT impedance gravity+damping lag tolerance at 2x speed (rad)
ONLINE_FOLLOW_PRE_TOL_M = 0.018         # pregrasp arrival threshold to transition into final descent (m)
ONLINE_FOLLOW_CLOSE_POS_TOL_M = 0.012   # final TCP position tolerance before stability check & squeeze (m)
ONLINE_FOLLOW_CLOSE_ROT_TOL = 0.25      # final TCP rotation Frobenius tolerance (~10 deg, robust to shiny/round small objects)
ONLINE_FOLLOW_CLOSE_DELTA_M = 0.010     # inter-frame jitter tolerance during close stability check (m)
ONLINE_FOLLOW_CLOSE_SPEED_MPS = 0.09    # windowed surface speed tolerance during close stability check (m/s)
ONLINE_FOLLOW_COL_MM = 5.0              # single-frame un-denoised D435i depth noise collision tolerance (mm)
ONLINE_FOLLOW_MAX_EPS_M = 0.018         # max allowed RigidTracker surface uncertainty before holding (m)
ONLINE_FOLLOW_MAX_RANGE_M = 0.35        # max cumulative object displacement from initial pose during follow (m)
ONLINE_FOLLOW_MAX_STEP_JUMP_M = 0.10    # max single-frame unoccluded jump (m)
ONLINE_FOLLOW_REACQUIRE_JUMP_M = 0.25   # max allowed displacement after recovering from occlusion/tilt (m)
ONLINE_FOLLOW_OCCLUSION_S = 8.0         # hold grace window while object is occluded, tilted, or temporarily unreachable (s)
ONLINE_FOLLOW_TILT_DEG = 75.0           # accept 6-DOF object tilt up to 75 deg without dropping tracking
ONLINE_FOLLOW_WHOLE_SHARE = 0.50        # D435i visible surface match share threshold (robust to tilt & edge glare)
ONLINE_FOLLOW_UNEXPLAINED = 0.28        # D435i unexplained-ray tolerance after re-acquiring a shifted/tilted object
ONLINE_FOLLOW_ALIKE = 0.15              # Specular/glare brightness correlation tolerance on tilted shiny real objects
ONLINE_FOLLOW_FIT_RMS = 0.008           # Surface fit RMS tolerance on single un-denoised D435i frames (m)
ONLINE_FOLLOW_DEPTH_TOL = 0.016         # D435i stereo depth noise scale (m at 1 m)
ONLINE_FOLLOW_NEAR_TOL = 0.010          # ICP inlier distance for real D435i depth noise (m)
ONLINE_FOLLOW_BAD_CONFIRM = 4           # consecutive unmatched frames (only used when void_on_unsure=True)
WRIST_REGRASP_RETRIES = 0     # Clean GitHub default: no ad-hoc color re-segmentation retries; let Brain + Inspector replan cleanly

# ------------------------------------------------------------------ local upper stack paths
ER2_DIR = str(HERE / "upper" / "semcon_er2_v3")
CONSPACE = str(HERE / "upper" / "conspace")
OUT_ROOT = str(HERE / "runs")

DRIVERS = os.environ.get("SEMCON_DRIVERS", "drivers")  # module with Arm, Gripper, Touch, Camera

NEEDED = ("TABLE_Z", "Q_PHOTO", "T_BASE_FRONT", "T_TCP_WRIST", "KP_FINGER")
