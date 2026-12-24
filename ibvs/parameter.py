import numpy as np

R_BN = np.eye(3)
R_imu = np.diag([
    1.272148604270818**2,
    1.272148604270818**2,
    1.272148604270818**2,
    0.0011478924062028428**2,
    0.0011478924062028428**2,
    0.0011478924062028428**2])

dead_band = 5
lambda_gain = 0.6
mu = 1e-3

Z_DES = 1.5

ROLL_DES_DEG = 0
PITCH_DES_DEG = 0
YAW_DES_DEG = 0

TAG_SIZE = 0.2065
PATCH = 2

# --- Camera Matrix of the corrected images (same as rov_vision left_camera.yaml)
FX = 430.793086
FY = 430.793086
CX = 414.830803
CY = 244.104872

# --- Distortion Coefficients (k1, k2, p1, p2, k3) ---
DIST_COEFFS = [0.0, 0.0, 0.0, 0.0, 0.0]

bline = 0.09638895

# ROV Properties
m = 29.0
Ixx = 0.492558 + 0.16
Iyy = 0.758506 + 0.30
Izz = 0.919455 + 0.30

Dlin = np.diag([4.0, 4.0, 5.0, 0.0, 0.0, 0.8])

Dquad = np.diag([6.0, 6.0, 8.0, 0.4, 1.19, 0.482])

M = np.diag([m, m, m, Ixx, Iyy, Izz])

# --- SUPRI Physical Offsets (IMU as 0,0 to Cam) ---
P_IC_0 = np.array([
    0.19661243,
    0.06773711,
   -0.00951116])

P_IC_1 = np.array([
    0.20081207,
   -0.02848996,
   -0.01319123])

# --- Transformation Matrix ---
# Camera X Right | Y Down  | Z Front
# MavROS X Front | Y Left  | Z Up
# U-ROVs X Front | Y Right | Z Down

'B : Body NED'
'F : FCU IMU FLU'
'C : Camera OpenCV'
'I : Camera IMU FLU'
'N : Nav Frame NED'

# -------------- Transformation FCU_IMU to Camera T_{C<-F} --------------
T_CF_left = np.array([
    [ 0.02514123, -0.99910152, -0.03411855,  0.06240867],
    [-0.08710579,  0.03181017, -0.99569106,  0.00550117],
    [ 0.99588177,  0.02800482, -0.08622778, -0.19851982],
    [ 0.0,         0.0,         0.0,         1.0       ]], dtype=float)

T_CF_right = np.array([
    [ 0.02840296, -0.9990102,  -0.03423279, -0.03461699],
    [-0.08770552,  0.03162389, -0.99564435,  0.00537951],
    [ 0.99574144,  0.03128165, -0.08672049, -0.20020964],
    [ 0.0,         0.0,         0.0,         1.0       ]], dtype=float)


# -------------- Transformation IMU Camera to Camera T_{I<-C} --------------
T_CI_left = np.array([
    [ 0.99992266, -0.00464711, -0.01153608,  0.02432047],
    [ 0.00466818,  0.99998748,  0.00180012, -0.0191817 ],
    [ 0.01152757, -0.00185383,  0.99993184, -0.02754048],
    [ 0.0,         0.0,         0.0,         1.0       ]], dtype=float)

T_CI_right = np.array([
    [ 0.99995414, -0.00482059, -0.00827584, -0.07214334],
    [ 0.00483061,  0.99998762,  0.0011917,  -0.01941351],
    [ 0.00826999, -0.00123162,  0.99996504, -0.02912202],
    [ 0.0,         0.0,         0.0,         1.0       ]], dtype=float)


# -------------- Transformation FLU to NED T_{B<-F} --------------
T_BF = np.eye(4)
T_BF[:3, :3] = np.array([
    [1,  0,  0],
    [0, -1,  0],
    [0,  0, -1]], dtype=float)

R_NE = np.array([
    [0, 1,  0], 
    [1, 0,  0], 
    [0, 0, -1]], dtype=np.float64)


# -------------- Frame Transformation  --------------
T_CB = T_CF_left @ np.linalg.inv(T_BF)
T_BI = T_BF @ np.linalg.inv(T_CF_left) @ T_CI_left

T_CLB = T_CF_left @ np.linalg.inv(T_BF)
T_CRB = T_CF_right @ np.linalg.inv(T_BF)


# --- Velocity Limits ---
MAX_LIN_VEL = 1.0
MAX_ANG_VEL = 0.3

MAX_FORCE = 10
MAX_MOMEN = 10


# --- QGC Port Configuration ---
QGC_IP = "192.168.128.1"
QGC_PORT = 5600

stream_w = 848
stream_h = 480

class Shared_State:
    def __init__(self):
        self.tag_lost = True
        self.ukf_initialized = False
        self.last_distance = None
        self.camera_measurement_valid = False

class IBVS_Geometry:
    def __init__(self, N=4, matrix_3d=True,):
        self.N = N
        self.matrix_3d = matrix_3d

        self.T_bc_0 = self.transform_matrix(T_CLB)
        self.T_bc_1 = self.transform_matrix(T_CRB)
        self.Minv = np.linalg.inv(M)

    # =========================================================
    def compute_damping(self, nu):
        nu = nu.flatten()
        linear = Dlin @ nu
        quadratic = Dquad @ (np.abs(nu) * nu)

        return (linear + quadratic).reshape(-1,1)

    def compute_coriolis(self, nu):
        u,v,w,p,q,r = nu.flatten()
        C = np.array([
            [0,0,0,   0,  m*w, -m*v],
            [0,0,0, -m*w,  0,   m*u],
            [0,0,0, m*v, -m*u,    0],

            [0,   m*w, -m*v,   0,    Izz*r,  -Iyy*q],
            [-m*w, 0,   m*u, -Izz*r,   0,     Ixx*p],
            [m*v, -m*u,  0,   Iyy*q, -Ixx*p,      0]])

        return C @ nu

    def compute_restoring(self):
        return np.zeros((6,1))

    def compute_gamma(self, nu):
        gamma = (self.compute_coriolis(nu) +
                self.compute_damping(nu) +
                self.compute_restoring())

        return np.asarray(gamma, dtype=np.float64).reshape(6)

    # =========================================================
    def compute_alpha(self, L):
        return L @ self.T_bc_0 @ self.Minv
    
    # =========================================================
    def skew(self, p):
        return np.array([
            [0,-p[2],p[1]],
            [p[2],0,-p[0]],
            [-p[1],p[0],0]
        ])

# =========================================================
    def transform_matrix(self, T_bc: np.ndarray) -> np.ndarray:
        R_CB = T_bc[:3, :3]
        P_BC = T_bc[:3, 3]

        S = self.skew(P_BC)
        
        T = np.block([
            [R_CB,           -R_CB @ S],
            [np.zeros((3,3)), R_CB]
        ])

        return T

    # =========================================================
    def interaction_matrix_2d(self, x, y, Z):

        return np.array([
            [-1/Z,  0,  x/Z,   x*y,  -(1 + x*x),  y],
            [0,   -1/Z, y/Z, 1 + y*y,   -x*y,    -x]])

    # =========================================================
    def interaction_matrix_2d_pixel(self, u, v, Z):
            x = (u - CX) / FX
            y = (v - CY) / FY

            return np.array([
                [-FX/Z, 0,      (u - CX)/Z,  (u - CX)*y,     -(FX + FX*x**2),  FX*y],
                [0,     -FY/Z,  (v - CY)/Z,  FY + FY*y**2,   -(v - CY)*x,     -FY*x]])

    # =========================================================
    def interaction_matrix_3d(self, x, y, Z):

        return np.array([
            [-1/Z,  0,  x/Z,   x*y,  -(1 + x*x),  y],
            [0,   -1/Z, y/Z, 1 + y*y,   -x*y,    -x],
            [0,     0, -1/Z,   -y,        x,      0]])
    
    # =========================================================
    def interaction_matrix_3d_pixel(self, u, v, Z):
            x = (u - CX) / FX
            y = (v - CY) / FY

            return np.array([
                [-FX/Z, 0,      (u - CX)/Z,  (u - CX)*y,     -(FX + FX*x**2),  FX*y],
                [0,     -FY/Z,  (v - CY)/Z,  FY + FY*y**2,   -(v - CY)*x,     -FY*x],
                [0,     0,      -1/Z,        -y,             x,                   0]])

    # =========================================================
    def build_interaction_matrix(self, state, depth=None,):
        state = np.asarray(state, dtype=float).flatten()
        rows = []

        if self.matrix_3d:
            for i in range(self.N):
                idx = 3 * i
                x, y, Z = state[idx:idx + 3]
                rows.append(self.interaction_matrix_3d_pixel(x, y, Z))
        else:
            depth = np.asarray(depth, dtype=float).reshape(self.N)
            for i in range(self.N):
                idx = 2 * i
                x, y = state[idx:idx + 2]
                rows.append(self.interaction_matrix_2d_pixel(x, y, depth[i]))

        return np.vstack(rows)

    # =========================================================
    def interaction_matrix_delta_2d(self, x, y, delta):
        return np.array([
            [-delta/bline,       0,          delta * x/bline,    x*y,   -(1 + x*x),  y],
            [       0,     -delta/bline,     delta * y/bline,  1 + y*y,    -x*y,    -x]])

    # =========================================================
    def interaction_matrix_delta_2d_pixel(self, u, v, delta):
            x = (u - CX) / FX
            y = (v - CY) / FY
            Z = bline / delta

            return np.array([
                [-FX/Z, 0,      (u - CX)/Z,  (u - CX)*y,     -(FX + FX*x**2),  FX*y],
                [0,     -FY/Z,  (v - CY)/Z,  FY + FY*y**2,   -(v - CY)*x,     -FY*x]])   
    
    # =========================================================
    def interaction_matrix_delta_3d(self, x, y, delta):
        return np.array([
            [-delta/bline,       0,          delta * x/bline,    x*y,   -(1 + x*x),  y],
            [     0,       -delta/bline,     delta * y/bline,  1 + y*y,    -x*y,    -x],
            [     0,             0,          -delta / bline,     -y,         x,      0]])

    # =========================================================
    def interaction_matrix_delta_3d_pixel(self, u, v, delta):
            x = (u - CX) / FX
            y = (v - CY) / FY
            Z = bline / delta

            return np.array([
                [-FX/Z, 0,      (u - CX)/Z,  (u - CX)*y,     -(FX + FX*x**2),  FX*y],
                [0,     -FY/Z,  (v - CY)/Z,  FY + FY*y**2,   -(v - CY)*x,     -FY*x],
                [0,     0,      -1/Z,        -y,             x,                   0]])

    # =========================================================
    def build_interaction_matrix_delta(self, state, deltas=None):
        state = np.asarray(state, dtype=float).flatten()
        rows = []

        if self.matrix_3d:
            for i in range(self.N):
                idx = 3 * i
                x, y, deltas = state[idx:idx + 3]
                rows.append(self.interaction_matrix_delta_3d_pixel(x, y, deltas))
        else:
            deltas = np.asarray(deltas, dtype=float).reshape(self.N)
            for i in range(self.N):
                idx = 2 * i
                x, y = state[idx:idx + 2]
                rows.append(self.interaction_matrix_delta_2d_pixel(x, y, deltas[i]))

        return np.vstack(rows)

    # =========================================================
    def interaction_matrix_2d_dot(self, x, y, Z, x_dot, y_dot, Z_dot):
        Z2 = Z * Z

        return np.array([
            [Z_dot / Z2,     0.0,    x_dot / Z - x * Z_dot / Z2, x_dot * y + x * y_dot,     -2.0 * x * x_dot,      y_dot],
            [    0.0,    Z_dot / Z2, y_dot / Z - y * Z_dot / Z2, 2.0 * y * y_dot,       -(x_dot * y + x * y_dot), -x_dot]])

    # =========================================================
    def interaction_matrix_2d_dot_pixel(self, u, v, Z, u_dot, v_dot, Z_dot):
        Z2 = Z * Z   

        x = (u - CX) / FX
        y = (v - CY) / FY
        x_dot = u_dot / FX
        y_dot = v_dot / FY

        return np.array([
            [FX * (Z_dot / Z2), 0.0,               FX * (x_dot / Z - x * Z_dot / Z2), FX * (x_dot * y + x * y_dot), FX * (-2.0 * x * x_dot),        FX * y_dot],
            [0.0,               FY * (Z_dot / Z2), FY * (y_dot / Z - y * Z_dot / Z2), FY * (2.0 * y * y_dot),       FY * -(x_dot * y + x * y_dot), FY * -x_dot]])
    
    # =========================================================
    def interaction_matrix_3d_dot(self, x, y, Z, x_dot, y_dot, Z_dot):
        Z2 = Z * Z

        return np.array([
            [Z_dot / Z2,     0.0,    x_dot / Z - x * Z_dot / Z2, x_dot * y + x * y_dot,     -2.0 * x * x_dot,      y_dot],
            [    0.0,    Z_dot / Z2, y_dot / Z - y * Z_dot / Z2, 2.0 * y * y_dot,       -(x_dot * y + x * y_dot), -x_dot],
            [    0.0,        0.0,            Z_dot / Z2,              -y_dot,                    x_dot,              0.0]])

    # =========================================================
    def interaction_matrix_3d_dot_pixel(self, u, v, Z, u_dot, v_dot, Z_dot):
        Z2 = Z * Z   

        x = (u - CX) / FX
        y = (v - CY) / FY
        x_dot = u_dot / FX
        y_dot = v_dot / FY

        return np.array([
            [FX * (Z_dot / Z2), 0.0,               FX * (x_dot / Z - x * Z_dot / Z2), FX * (x_dot * y + x * y_dot), FX * (-2.0 * x * x_dot),       FX * y_dot],
            [0.0,               FY * (Z_dot / Z2), FY * (y_dot / Z - y * Z_dot / Z2), FY * (2.0 * y * y_dot),       FY * -(x_dot * y + x * y_dot), FY * -x_dot],
            [0.0,               0.0,               Z_dot / Z2,                        -y_dot,                       x_dot,                         0.0       ]])


        
    # =========================================================
    def interaction_matrix_delta_2d_dot(self, x, y, delta, x_dot, y_dot, delta_dot):
        b = bline

        return np.array([
            [-delta_dot / b,     0.0,        (delta_dot * x + delta * x_dot) / b, x_dot * y + x * y_dot,     -2.0 * x * x_dot,      y_dot],
            [      0.0,      -delta_dot / b, (delta_dot * y + delta * y_dot) / b,    2.0 * y * y_dot,    -(x_dot * y + x * y_dot), -x_dot]])

    # =========================================================
    def interaction_matrix_delta_2d_dot_pixel(self, u, v, delta, u_dot, v_dot, delta_dot):
        b = bline
        
        x = (u - CX) / FX
        y = (v - CY) / FY
        x_dot = u_dot / FX
        y_dot = v_dot / FY

        return np.array([
            [FX * (-delta_dot / b), 0.0,                   FX * ((delta_dot * x + delta * x_dot) / b), FX * (x_dot * y + x * y_dot), FX * (-2.0 * x * x_dot),       FX * y_dot ],
            [0.0,                   FY * (-delta_dot / b), FY * ((delta_dot * y + delta * y_dot) / b), FY * (2.0 * y * y_dot),       FY * -(x_dot * y + x * y_dot), FY * -x_dot]])
    
    # =========================================================
    def interaction_matrix_delta_3d_dot(self, x, y, delta, x_dot, y_dot, delta_dot):
        b = bline

        return np.array([
            [-delta_dot / b,     0.0,        (delta_dot * x + delta * x_dot) / b, x_dot * y + x * y_dot,     -2.0 * x * x_dot,      y_dot],
            [      0.0,      -delta_dot / b, (delta_dot * y + delta * y_dot) / b,    2.0 * y * y_dot,    -(x_dot * y + x * y_dot), -x_dot],
            [      0.0,          0.0,                -delta_dot / b,                     y_dot,                   x_dot,              0.0]])

    # =========================================================
    def interaction_matrix_delta_3d_dot_pixel(self, u, v, delta, u_dot, v_dot, delta_dot):
        b = bline
        
        x = (u - CX) / FX
        y = (v - CY) / FY
        x_dot = u_dot / FX
        y_dot = v_dot / FY

        return np.array([
            [FX * (-delta_dot / b), 0.0,                   FX * ((delta_dot * x + delta * x_dot) / b), FX * (x_dot * y + x * y_dot), FX * (-2.0 * x * x_dot),       FX * y_dot ],
            [0.0,                   FY * (-delta_dot / b), FY * ((delta_dot * y + delta * y_dot) / b), FY * (2.0 * y * y_dot),       FY * -(x_dot * y + x * y_dot), FY * -x_dot],
            [0.0,                   0.0,                   -delta_dot / b,                             y_dot,                        x_dot,                         0.0        ]])
