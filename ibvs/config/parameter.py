import numpy as np

# ================= CONTROL PARAMETERS =================
class control:
    Z_DES = 1.5
    DEAD_BAND = 5
    MU = 1e-3

    ROLL_DES_DEG = 0
    PITCH_DES_DEG = 0
    YAW_DES_DEG = 0

    MAX_LIN_VEL = 1.0
    MAX_ANG_VEL = 0.3

    MAX_FORCE = 30
    MAX_MOMENT = 30

# ================= IMU PARAMETERS =================
class imu_param:
    R_IMU_FCU = np.diag([
        0.08995449047568972**2 * 100,     0.08995449047568972**2 * 100,     0.08995449047568972**2 * 100,
        (8.116825044985731e-05)**2 * 100, (8.116825044985731e-05)**2 * 100, (8.116825044985731e-05)**2 * 100])
    
    R_IMU_CAM = np.diag([
        0.015734928187827825**2, 0.015734928187827825**2, 0.015734928187827825**2,
        0.003471248742761046**2, 0.003471248742761046**2, 0.003471248742761046**2])

    SIGMA_Q_FCU = 8.116825044985731e-05 * np.sqrt(1.0 / 0.2) * 0.2


# ================= ROV PARAMETERS =================
class rov:
    MASS = 29.0

    IXX = 0.492558 + 0.16
    IYY = 0.758506 + 0.30
    IZZ = 0.919455 + 0.30

    DLIN = np.diag([4.0, 4.0, 5.0, 0.0, 0.0, 0.8])
    DQUAD = np.diag([6.0, 6.0, 8.0, 0.4, 1.19, 0.482])

    M = np.diag([MASS, MASS, MASS, IXX, IYY, IZZ])


# ================= CAMERA PARAMETERS =================
class camera:
    TAG_SIZE = 0.2065
    PATCH = 2

    SIGMA_U_PX = float(0.334788)
    SIGMA_V_PX = float(0.363501)
    SIGMA_Z = float(0.01)

    FX = 422.639
    FY = 424.172
    CX = 426.330
    CY = 240.828

    DIST_COEFFS = [-0.0131761, 0.000339851, -0.00139667,
                   0.00330581, 0.0 ]

    BLINE = 0.0963889490758516

# ================= TRANSFORMATIONS =================
class tf_frame:
    # --- Transformation Matrix ---
    # Camera X Right | Y Down  | Z Front
    # MavROS X Front | Y Left  | Z Up
    # U-ROVs X Front | Y Right | Z Down

    'B : Body NED'
    'F : FCU IMU FLU'
    'C : Camera OpenCV'
    'I : Camera IMU FLU'
    'N : Nav Frame NED'

    T_CF_LEFT = np.array([
        [0.02514123, -0.99910152, -0.03411855, 0.06240867],
        [-0.08710579, 0.03181017, -0.99569106, 0.00550117],
        [0.99588177, 0.02800482, -0.08622778, -0.19851982],
        [0.0, 0.0, 0.0, 1.0]], dtype=float)

    T_CF_RIGHT = np.array([
        [0.02840296, -0.9990102, -0.03423279, -0.03461699],
        [-0.08770552, 0.03162389, -0.99564435, 0.00537951],
        [0.99574144, 0.03128165, -0.08672049, -0.20020964],
        [0.0, 0.0, 0.0, 1.0]], dtype=float)

    T_CI_LEFT = np.array([
        [0.99992266, -0.00464711, -0.01153608,  0.02432047],
        [0.00466818,  0.99998748,  0.00180012, -0.0191817],
        [0.01152757, -0.00185383,  0.99993184, -0.02754048],
        [0.0, 0.0, 0.0, 1.0]], dtype=float)

    T_CI_RIGHT = np.array([
        [0.99995414, -0.00482059, -0.00827584, -0.07214334],
        [0.00483061,  0.99998762,  0.0011917,  -0.01941351],
        [0.00826999, -0.00123162,  0.99996504, -0.02912202],
        [0.0, 0.0, 0.0, 1.0]], dtype=float)

    T_BF = np.eye(4)
    T_BF[:3, :3] = np.array([
        [1, 0, 0],
        [0, -1, 0],
        [0, 0, -1]], dtype=float)

    R_NE = np.array([
        [0, 1, 0],
        [1, 0, 0],
        [0, 0, -1]], dtype=np.float64)

    T_CB = T_CF_LEFT @ np.linalg.inv(T_BF)
    T_BI = T_BF @ np.linalg.inv(T_CF_LEFT) @ T_CI_LEFT

    T_CLB = T_CF_LEFT @ np.linalg.inv(T_BF)
    T_CRB = T_CF_RIGHT @ np.linalg.inv(T_BF)


# ================= COMMUNICATION PARAMETERS =================
class com:
    QGC_IP = "192.168.128.1"
    QGC_PORT = 5600

    STREAM_W = 848
    STREAM_H = 480

class Shared_State:
    def __init__(self):
        self.tag_lost = True
        self.ukf_initialized = False
        self.last_distance = None
        self.camera_measurement_valid = False

class IBVS_Build:
    def __init__(self, N=4, matrix_3d=True,):
        self.N = N
        self.matrix_3d = matrix_3d

        self.T_bc_0 = self.transform_matrix(tf_frame.T_CLB)
        self.T_bc_1 = self.transform_matrix(tf_frame.T_CRB)
        self.Minv = np.linalg.inv(rov.M)
        self.FX, self.FY = camera.FX, camera.FY
        self.CX, self.CY = camera.CX, camera.CY

    # =========================================================
    def compute_damping(self, nu):
        nu = nu.flatten()
        linear = rov.DLIN @ nu
        quadratic = rov.DQUAD @ (np.abs(nu) * nu)

        return (linear + quadratic).reshape(-1,1)

    def compute_coriolis(self, nu):
        u,v,w,p,q,r = nu.flatten()
        C = np.array([
            [0,0,0,   0,  rov.MASS*w, -rov.MASS*v],
            [0,0,0, -rov.MASS*w,  0,   rov.MASS*u],
            [0,0,0, rov.MASS*v, -rov.MASS*u,    0],

            [0,   rov.MASS*w, -rov.MASS*v,   0,    rov.IZZ*r,  -rov.IYY*q],
            [-rov.MASS*w, 0,   rov.MASS*u, -rov.IZZ*r,   0,     rov.IXX*p],
            [rov.MASS*v, -rov.MASS*u,  0,   rov.IYY*q, -rov.IXX*p,      0]])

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
            x = (u - self.CX) / self.FX
            y = (v - self.CY) / self.FY

            return np.array([
                [-self.FX/Z, 0,      (u - self.CX)/Z,  (u - self.CX)*y,     -(self.FX + self.FX*x**2),  self.FX*y],
                [0,     -self.FY/Z,  (v - self.CY)/Z,  self.FY + self.FY*y**2,   -(v - self.CY)*x,     -self.FY*x]])

    # =========================================================
    def interaction_matrix_3d(self, x, y, Z):

        return np.array([
            [-1/Z,  0,  x/Z,   x*y,  -(1 + x*x),  y],
            [0,   -1/Z, y/Z, 1 + y*y,   -x*y,    -x],
            [0,     0, -1/Z,   -y,        x,      0]])
    
    # =========================================================
    def interaction_matrix_3d_pixel(self, u, v, Z):
            x = (u - self.CX) / self.FX
            y = (v - self.CY) / self.FY

            return np.array([
                [-self.FX/Z, 0,      (u - self.CX)/Z,  (u - self.CX)*y,     -(self.FX + self.FX*x**2),  self.FX*y],
                [0,     -self.FY/Z,  (v - self.CY)/Z,  self.FY + self.FY*y**2,   -(v - self.CY)*x,     -self.FY*x],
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
    def interaction_matrix_2d_dot(self, x, y, Z, x_dot, y_dot, Z_dot):
        Z2 = Z * Z

        return np.array([
            [Z_dot / Z2,     0.0,    x_dot / Z - x * Z_dot / Z2, x_dot * y + x * y_dot,     -2.0 * x * x_dot,      y_dot],
            [    0.0,    Z_dot / Z2, y_dot / Z - y * Z_dot / Z2, 2.0 * y * y_dot,       -(x_dot * y + x * y_dot), -x_dot]])

    # =========================================================
    def interaction_matrix_2d_dot_pixel(self, u, v, Z, u_dot, v_dot, Z_dot):
        Z2 = Z * Z   

        x = (u - self.CX) / self.FX
        y = (v - self.CY) / self.FY
        x_dot = u_dot / self.FX
        y_dot = v_dot / self.FY

        return np.array([
            [self.FX * (Z_dot / Z2), 0.0,               self.FX * (x_dot / Z - x * Z_dot / Z2), self.FX * (x_dot * y + x * y_dot), self.FX * (-2.0 * x * x_dot),        self.FX * y_dot],
            [0.0,               self.FY * (Z_dot / Z2), self.FY * (y_dot / Z - y * Z_dot / Z2), self.FY * (2.0 * y * y_dot),       self.FY * -(x_dot * y + x * y_dot), self.FY * -x_dot]])
    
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

        x = (u - self.CX) / self.FX
        y = (v - self.CY) / self.FY
        x_dot = u_dot / self.FX
        y_dot = v_dot / self.FY

        return np.array([
            [self.FX * (Z_dot / Z2), 0.0,               self.FX * (x_dot / Z - x * Z_dot / Z2), self.FX * (x_dot * y + x * y_dot), self.FX * (-2.0 * x * x_dot),       self.FX * y_dot],
            [0.0,               self.FY * (Z_dot / Z2), self.FY * (y_dot / Z - y * Z_dot / Z2), self.FY * (2.0 * y * y_dot),       self.FY * -(x_dot * y + x * y_dot), self.FY * -x_dot],
            [0.0,               0.0,               Z_dot / Z2,                        -y_dot,                       x_dot,                         0.0       ]])

class Quaternion_Util:
    @staticmethod
    def _normalize_quaternion(q):
        q = np.asarray(q, dtype=np.float64).reshape(4)
        n = np.linalg.norm(q)
        if not np.isfinite(n) or n < 1e-12:
            return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        return q / n

    @staticmethod
    def _quat_multiply(q1, q2):
        x1, y1, z1, w1 = np.asarray(q1, dtype=np.float64).reshape(4)
        x2, y2, z2, w2 = np.asarray(q2, dtype=np.float64).reshape(4)

        return np.array([
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2,
            w1*w2 - x1*x2 - y1*y2 - z1*z2
        ], dtype=np.float64)

    @staticmethod
    def _quat_conjugate(q):
        q = np.asarray(q, dtype=np.float64).reshape(4)
        return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)

    @classmethod
    def _quat_inverse(cls, q):
        q = cls._normalize_quaternion(q)
        return cls._quat_conjugate(q)

    @staticmethod
    def _quat_from_rotvec(rotvec):
        rotvec = np.asarray(rotvec, dtype=np.float64).reshape(3)
        theta = np.linalg.norm(rotvec)

        if theta < 1e-12:
            # First-order approximation is enough for a very small increment.
            q = np.array([
                0.5 * rotvec[0],
                0.5 * rotvec[1],
                0.5 * rotvec[2],
                1.0], dtype=np.float64)
            return q / np.linalg.norm(q)

        axis = rotvec / theta
        half = 0.5 * theta
        s = np.sin(half)

        return np.array([
            axis[0] * s,
            axis[1] * s,
            axis[2] * s,
            np.cos(half)], dtype=np.float64)

    @staticmethod
    def _quat_to_rotmat(q):
        x, y, z, w = Quaternion_Util._normalize_quaternion(q)

        return np.array([
            [1.0 - 2.0*(y*y + z*z), 2.0*(x*y - z*w),       2.0*(x*z + y*w)],
            [2.0*(x*y + z*w),       1.0 - 2.0*(x*x + z*z), 2.0*(y*z - x*w)],
            [2.0*(x*z - y*w),       2.0*(y*z + x*w),       1.0 - 2.0*(x*x + y*y)]], dtype=np.float64)

    @classmethod
    def _quat_to_rotvec(cls, q):
        q = cls._normalize_quaternion(q)
        if q[3] < 0.0:
            q = -q

        v = q[:3]
        v_norm = np.linalg.norm(v)

        if v_norm < 1e-12:
            return 2.0 * v

        angle = 2.0 * np.arctan2(v_norm, np.clip(q[3], -1.0, 1.0))
        return v * (angle / v_norm)

    @classmethod
    def _quat_error_rotvec(cls, q_ref, q_meas):
        q_ref = cls._normalize_quaternion(q_ref)
        q_meas = cls._normalize_quaternion(q_meas)
        q_err = cls._quat_multiply(cls._quat_inverse(q_ref), q_meas)
        return cls._quat_to_rotvec(q_err)

    @classmethod
    def _align_quaternion_sign(cls, q, q_ref):
        q = cls._normalize_quaternion(q)
        q_ref = cls._normalize_quaternion(q_ref)
        return -q if np.dot(q, q_ref) < 0.0 else q

    @classmethod
    def _propagate_quaternion(cls, q, omega_B, dt):
        q = cls._normalize_quaternion(q)
        dq = cls._quat_from_rotvec(np.asarray(omega_B, dtype=np.float64).reshape(3) * float(dt))
        q_next = cls._quat_multiply(q, dq)
        return cls._normalize_quaternion(q_next)

    @staticmethod
    def _rotmat_to_quat(R):
        R = np.asarray(R, dtype=np.float64).reshape(3, 3)
        if not np.isfinite(R).all():
            raise ValueError("Invalid rotation matrix.")

        trace = np.trace(R)
        if trace > 0.0:
            s = 2.0 * np.sqrt(trace + 1.0)
            w = 0.25 * s
            x = (R[2, 1] - R[1, 2]) / s
            y = (R[0, 2] - R[2, 0]) / s
            z = (R[1, 0] - R[0, 1]) / s

        elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = 2.0 * np.sqrt(max(1.0 + R[0, 0] - R[1, 1] - R[2, 2], 0.0))
            x = 0.25 * s
            y = (R[0, 1] + R[1, 0]) / s
            z = (R[0, 2] + R[2, 0]) / s
            w = (R[2, 1] - R[1, 2]) / s

        elif R[1, 1] > R[2, 2]:
            s = 2.0 * np.sqrt(max(1.0 + R[1, 1] - R[0, 0] - R[2, 2], 0.0))
            x = (R[0, 1] + R[1, 0]) / s
            y = 0.25 * s
            z = (R[1, 2] + R[2, 1]) / s
            w = (R[0, 2] - R[2, 0]) / s

        else:
            s = 2.0 * np.sqrt(max(1.0 + R[2, 2] - R[0, 0] - R[1, 1], 0.0))
            x = (R[0, 2] + R[2, 0]) / s
            y = (R[1, 2] + R[2, 1]) / s
            z = 0.25 * s
            w = (R[1, 0] - R[0, 1]) / s

        q = np.array([x, y, z, w], dtype=np.float64)

        return Quaternion_Util._normalize_quaternion(q)