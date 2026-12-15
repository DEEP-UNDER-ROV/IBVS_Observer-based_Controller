import numpy as np
from .parameter import *

class PI_Control:
    def __init__(self, use_dls=True):
        self.control_dls = use_dls

        # Tau PID Surge - Sway - Heave - Roll - Pitch - Yaw
        self.Kp    = np.diag([5.0, 1.0, 3.0, 5.0, 5.0, 5.0])
        self.Kd    = np.diag([0.5, 0.1, 0.3, 2.0, 0.5, 0.5])
        self.Kp_xy = np.diag([0.5, 0.1, -0.3, 2.0])
        self.Kd_xy = np.diag([0.5, 0.1, -0.3, 2.0])
        self.Kp_z  = np.diag([0.5, 0.1])
        self.Kd_z  = np.diag([0.5, 0.1])

    # =========================================================
    def reset(self):
        pass

    # =========================================================
    def compute_control_tau__xy(self, alpha, gamma, e_pixel, e_dot_hat, l_dot):
        idx_xy = [0, 1, 3, 4]
        idx_z  = [2, 5]
        
        alpha_xy = alpha[:, idx_xy]
        alpha_z  = alpha[:, idx_z]

        A = alpha.T @ alpha + mu**2 * np.eye(6)
        
        # CORRECT MATRIX SLICING (Square Matrices)
        A_xy = A[np.ix_(idx_xy, idx_xy)] # 4x4 matrix
        A_z  = A[np.ix_(idx_z, idx_z)]   # 2x2 matrix
        
        # Extract corresponding rows from the vectors
        l_dot_xy = l_dot[idx_xy] # Assuming l_dot is 6x1
        l_dot_z  = l_dot[idx_z]

        gams = alpha @ gamma
        gams_xy = gams[idx_xy]
        gams_z  = gams[idx_z]

        # Solve the decoupled systems
        tau_xy = -self.Kp_xy @ np.linalg.solve(A_xy, alpha_xy.T @ e_pixel).reshape(4) - self.Kd_xy @ np.linalg.solve(A_xy, alpha_xy.T @ e_dot_hat).reshape(4) - np.linalg.solve(A_xy, alpha_xy.T @ l_dot_xy).reshape(4) + np.linalg.solve(A_xy, alpha_xy.T @ gams_xy).reshape(4)
        tau_z  = - self.Kp_z @ np.linalg.solve(A_z, alpha_z.T @ e_pixel).reshape(2) - self.Kd_z @ np.linalg.solve(A_z, alpha_z.T @ e_dot_hat).reshape(2) - np.linalg.solve(A_z, alpha_z.T @ l_dot_z).reshape(2) + np.linalg.solve(A_z, alpha_z.T @ gams_z).reshape(2)

        # Recombine into the full 6-DOF tau vector
        tau = np.zeros(6)
        tau[idx_xy] = tau_xy
        tau[idx_z]  = tau_z
        return tau.reshape(6)

    # =========================================================
    def compute(self, alpha, gamma, e_pixel, e_dot_hat, l_dot_hat):
        gams = alpha @ gamma
        if self.control_dls:
            A = alpha.T @ alpha + mu**2 * np.eye(6)
            tau_P = - self.Kp @ np.linalg.solve(A, alpha.T @ e_pixel).reshape(6)
            tau_D = - self.Kd @ np.linalg.solve(A, alpha.T @ e_dot_hat).reshape(6)
            tau_L = - np.linalg.solve(A, alpha.T @ l_dot_hat).reshape(6)
            tau_G = np.linalg.solve(A, alpha.T @ gams).reshape(6)
        else:
            A_pinv = np.linalg.pinv(alpha)
            tau_P = (- self.Kp @ A_pinv @ e_pixel).reshape(6)
            tau_D = (- self.Kd @ A_pinv @ e_dot_hat).reshape(6)
            tau_L = (- A_pinv @ l_dot_hat).reshape(6)
            tau_G = (A_pinv @ gams).reshape(6)

        tau = tau_P + tau_D + tau_L + tau_G

        if np.max(np.abs(e_pixel)) < dead_band:
            tau[:] = 0

        return tau
    
class SMC_Control:
    def __init__(self, N=4, matrix_3d=True):
        self.nf = (3 if matrix_3d else 2) * N
        self.Minv = np.linalg.inv(M)

        # pixels -> normalized units, so u, v and depth are comparable
        base = [1.0 / FX, 1.0 / FY] + ([1.0] if matrix_3d else [])
        self.w = np.tile(base, N)

        # starting guesses, tune in the pool (scalars or arrays of size nf)
        self.lam     = 0.5    # Lambda [1/s]
        self.K1      = 0.30
        self.K2      = 0.15
        self.eps     = 0.005  # boundary layer on sigma
        self.eps_d   = 0.005  # boundary layer on sigma_dot
        self.int_max = 0.3    # clamp on Lambda * int(e)

        self.saturated = False   # set by IBVS_Controller after limiting
        self.reset()

    def reset(self):
        self.e_int = np.zeros(self.nf)
        self.saturated = False


    def compute(self, alpha, gamma, e_pixel, e_dot_hat, l_dot_hat, dt):
        alpha = np.asarray(alpha, dtype=float)
        gamma = np.asarray(gamma, dtype=float).reshape(6)

        e = np.asarray(e_pixel, dtype=float).reshape(-1)
        e_dot = np.asarray(e_dot_hat, dtype=float).reshape(-1)
        l_dot = np.asarray(l_dot_hat, dtype=float).reshape(-1)
        nf = alpha.shape[0]

        if alpha.shape != (nf, 6):
            raise ValueError(f"Invalid alpha dimensions: {alpha.shape}")

        if not (e.size == e_dot.size == l_dot.size == nf):
            raise ValueError(
                f"Feature dimension mismatch: "
                f"e={e.size}, e_dot={e_dot.size}, "
                f"l_dot={l_dot.size}, alpha={alpha.shape}"
            )

        gams = alpha @ gamma
        sigma = e + self.lam * self.e_int
        sigma_dot = e_dot + self.lam * e
        u_tw = - self.K1 * np.clip(sigma / self.eps, -1.0, 1.0) - self.K2 * np.clip(sigma_dot / self.eps_d, -1.0, 1.0)

        A = alpha.T @ alpha + mu**2 * np.eye(6)
        tau = np.linalg.solve(A, alpha.T @ (u_tw - l_dot - self.lam * e_dot + gams)).reshape(6)

        if not self.saturated:
            self.e_int = np.clip(self.e_int + e * dt, - self.int_max / self.lam, self.int_max / self.lam)

        return tau

    # def compute(self, alpha, gamma, e_pixel, e_dot_hat, l_dot_hat, dt):
    #     gams = alpha @ gamma
    #     sigma = e_pixel + self.lam * self.e_int
    #     sigma_dot = e_dot_hat + self.lam * e_pixel

    #     u_tw = -self.K1 * np.clip(sigma / self.eps, -1, 1) -self.K2 * np.clip(sigma_dot / self.eps_d, -1, 1)

    #     A = alpha.T @ alpha + mu**2 * np.eye(6)
    #     tau = A @ (u_tw - l_dot_hat - self.lam * e_dot_hat + gams)

    #     # Anti-windup
    #     if not self.saturated:
    #         self.e_int = np.clip(self.e_int + e_pixel * dt, -self.int_max / self.lam, self.int_max / self.lam)

    #     return tau

class IBVS_Controller:
    def __init__(self, shared, N=4, matrix_3d=True, use_dls=False, use_smc=False):
        self.matrix_3d = matrix_3d
        self.use_smc = use_smc
        self.N = N
        self.shared = shared

        self.geometry = IBVS_Geometry(N=self.N, matrix_3d=self.matrix_3d,)

        self.pi = PI_Control(use_dls)
        self.smc = SMC_Control(N, matrix_3d)

        self.L_hat = None
        self.L_dot = None

    # =========================================================
    def reset(self):
        self.L_hat = None
        self.L_dot = None
        self.pi.reset()
        self.smc.reset()

    # =========================================================
    def update_L_hat(self, feature_hat, last_distance=None, tag_lost=False):
        if last_distance is None:
            self.L_hat = None
            return

        if tag_lost and self.L_hat is not None:
            return self.L_hat

        feature_hat = np.asarray(feature_hat, dtype=float).flatten()

        if self.matrix_3d:
            self.L_hat = self.geometry.build_interaction_matrix(feature_hat)
        else:
            self.L_hat = self.geometry.build_interaction_matrix(feature_hat, last_distance)

        return self.L_hat

    # =========================================================
    def compute_Ldot_analytical(self, feature_hat, nu_B_hat, last_distance=None,):
        if self.L_hat is None or nu_B_hat is None:
            self.L_dot = None
            return None

        if last_distance is None:
            self.L_dot = None
            return None

        feature_hat = np.asarray(feature_hat, dtype=float).flatten()
        nu_B_hat = np.asarray(nu_B_hat, dtype=float).reshape(6)
        camera_nu = self.geometry.T_bc_0 @ nu_B_hat.reshape(6, 1)
        feature_dot = self.L_hat @ camera_nu
        Ldot_rows = []

        if self.matrix_3d:
            for i in range(self.N):
                idx = 3 * i
                x, y, Z = feature_hat[idx:idx + 3]
                x_dot = feature_dot[idx, 0]
                y_dot = feature_dot[idx + 1, 0]
                Z_dot = feature_dot[idx + 2, 0]
                Ldot_rows.append(self.geometry.interaction_matrix_3d_dot_pixel(x, y, Z, x_dot, y_dot, Z_dot))

        else:
            last_distance = np.asarray(last_distance, dtype=float).reshape(self.N)
            for i in range(self.N):
                idx = 2 * i
                x, y = feature_hat[idx:idx + 2]
                Z = last_distance[i]
                x_dot = feature_dot[idx, 0]
                y_dot = feature_dot[idx + 1, 0]

                L3 = self.geometry.interaction_matrix_3d(x, y, Z)
                Z_dot = float(L3[2, :] @ camera_nu.flatten())

                Ldot_rows.append(self.geometry.interaction_matrix_2d_dot_pixel(x, y, Z, x_dot, y_dot, Z_dot))

        self.L_dot = np.vstack(Ldot_rows)
        return self.L_dot

    # =========================================================
    def compute_control(self, feature_hat, last_distance, nu_B_hat, e_pixel, dt, tag_lost=False,):
        nu_B_hat = np.asarray(nu_B_hat, dtype=float).reshape(6, 1)
        e_pixel = np.asarray(e_pixel, dtype=float).reshape(-1, 1)

        if tag_lost:
            self.smc.reset()

        self.update_L_hat(feature_hat, last_distance, tag_lost)
        self.compute_Ldot_analytical(feature_hat, nu_B_hat, last_distance)

        if self.L_hat is None or self.L_dot is None:
            return np.zeros(6), [1500] * 18

        T_bc = self.geometry.T_bc_0
        gamma = self.geometry.compute_gamma(nu_B_hat)
        alpha = self.geometry.compute_alpha(self.L_hat)
        e_dot_hat = self.L_hat @ T_bc @ nu_B_hat
        l_dot_hat = self.L_dot @ T_bc @ nu_B_hat

        if self.use_smc:
            tau = self.smc.compute(alpha, gamma, e_pixel, e_dot_hat, l_dot_hat, dt)
        else:
            tau = self.pi.compute(alpha, gamma, e_pixel, e_dot_hat, l_dot_hat)

        if not np.isfinite(tau).all():
            self.smc.reset()
            return np.zeros(6), [1500] * 18

        raw = tau.copy()
        self.limit_force(tau)
        self.smc.saturated = not np.allclose(tau, raw)

        return tau.reshape(6), self.compute_force_pwm(tau)

    # =========================================================
    def limit_force(self, tau):
        force = np.linalg.norm(tau[:3])
        if force > MAX_FORCE:
            tau[:3] *= MAX_FORCE / force

        moment = np.linalg.norm(tau[3:])
        if moment > MAX_MOMEN:
            tau[3:] *= MAX_MOMEN / moment

    # =========================================================
    def force_to_pwm(self, F, bias=0):
        return int(np.clip(1500 + F * 15 + bias, 1100, 1900))

    # =========================================================
    def compute_force_pwm(self, tau, heave_bias=20):
        tau = np.asarray(tau, dtype=float).reshape(6)
        pwm = [1500] * 18
        pwm[4] = self.force_to_pwm(tau[0])
        pwm[5] = self.force_to_pwm(tau[1])
        pwm[2] = self.force_to_pwm(-tau[2], heave_bias)
        pwm[1] = self.force_to_pwm(tau[3])
        pwm[0] = self.force_to_pwm(-tau[4])
        pwm[3] = self.force_to_pwm(tau[5])
        return pwm