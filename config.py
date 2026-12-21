"""Everything that belongs to this robot cell. None = must be filled in; the worker refuses to start and lists what is missing.
There is no tuning of the method here, only measurements, hardware limits, paths and accounts."""
from pathlib import Path

HERE = Path(__file__).resolve().parent

# ------------------------------------------------------------------ to measure
TABLE_Z = None            # height of the table top in the base frame, m
Q_PHOTO = None            # [6] rad: the pose in which pictures are taken, outside the front picture together with a held object.
                          # The hand must point DOWN here, as when it grasps: for a thing in the hand the upper stack reads
                          # "keeps standing as it is now" from this pose. Straight down the reBot reaches no higher than
                          # 0.23 m above its base plane, so turn joint 1 to the side instead of lifting the arm
T_BASE_FRONT = None       # 4x4: D435i colour optical frame (x right, y down, z forward) in the base frame. The prompts tell the
                          # brain that the robot stands at the far side FACING the camera: mount it opposite the robot
T_TCP_WRIST = None        # 4x4: D405 colour optical frame in G (hand-eye calibration)
KP_FINGER = None          # N/m: stiffness per finger set in the gripper driver (the simulator used 1500)

# ------------------------------------------------------------------ to check against the hardware
T_LINK6_TCP = None        # 4x4 of G in link6. None = the USD's value: the motor box sits directly on the flange, TCP 139.5 mm
                          # in front of link6, x of G = y of link6. This mounting was an assumption when the USD was built
Q_LOWER, Q_UPPER = None, None      # [6] rad. None = the limits of the USD
TOOL_BOXES = []           # [((x0, y0, z0), (x1, y1, z1)), ...] in G: the D405 and its bracket, for the collision check

# ------------------------------------------------------------------ hardware limits
JOINT_SPEED_MAX = 0.3     # rad/s. A faster motion is stretched in time, its path stays the same
FINGER_SPEED_MAX = 0.04   # m/s per finger

# ------------------------------------------------------------------ cameras
FRONT = dict(W=1280, H=720, fps=30)      # D435i, as in the running evaluation (d435i_720)
WRIST = dict(W=848, H=480, fps=30)       # D405, the same
N_DEPTH_FRONT, N_DEPTH_WRIST = 5, 3      # depth frames merged into one picture

# ------------------------------------------------------------------ models and accounts (fill in yourself)
GOOGLE_KEY_FILE = ""      # path of a file with the key; needed if a gemini model is used
GOOGLE_PROJECT = ""
DEEPSEEK_KEY_FILE = ""    # needed if a deepseek model is used
BRAIN_MODEL = "gemini-3.8-flash"
INSPECTOR_MODEL = "deepseek-flash"          # both as in the running evaluation (lp_84_ds_insp, pro2_48_ds_insp)

# ------------------------------------------------------------------ TaskGeo
TASKGEO_GPU = True        # taskgeo_gpu.py: the original's method computed on the GPU. False = the original planner
TASKGEO_VOXEL = None      # m. None = all points. 0.0015 thins the cloud first: faster close to the object, but other grasps may win

# ------------------------------------------------------------------ the running code, used unchanged (read only)
ER2_DIR = "/home/xchenkp/semcon_er2_v3"
CONSPACE = "/home/xchenkp/conspace"
OUT_ROOT = str(HERE / "runs")

DRIVERS = "drivers"        # module with Arm, Gripper, Touch, Camera

NEEDED = ("TABLE_Z", "Q_PHOTO", "T_BASE_FRONT", "T_TCP_WRIST", "KP_FINGER")

# Set True once per cell to start the RGB-D loop automatically on every two-finger approach.
ONLINE_FOLLOW = False
