import numpy as np
from .parameter import *

class IBVS_Controller:
    def __init__(self, shared, N=4, matrix_3d=True, use_dls=False, matrix_delta=False,):
        self.matrix_3d = matrix_3d
        self.matrix_delta = matrix_delta
        self.control_dls = use_dls
        self.N = N
        self.shared = shared

        self.geometry = IBVS_Geometry(N=self.N, matrix_3d=self.matrix_3d,)

        self.Minv = np.linalg.inv(M)

                # Camera PID Sway - Heave - Surge - Pitch - Yaw - Roll

                  # Tau PID Surge - Sway - Heave - Roll - Pitch - Yaw
        # Gains stay positive; actuator direction lives in axis_sign
        self.Kp = np.diag([5.0, 1.0, 3.0, 5.0, 5.0, 5.0])
        self.Kd = np.diag([0.5, 0.1, 0.3, 2.0, 0.5, 0.5])
        self.Ki = np.diag([0.1, 0.1, 0.1, 0.1, 0.1, 0.1])

        # +1 when a PWM above neutral moves the ROV along the +NED body axis
        self.axis_sign = np.array([1, 1, -1, 1, 1, 1], dtype=float)
        self.pwm_per_newton = 15.0
        self.pwm_neutral = 1500
        self.pwm_min = 1100
        self.pwm_max = 1900
        self.heave_bias = 20

        self.kz = 0.5
        self.kw = 0.5

        self.L_prev = None
        self.L_hat = None
        self.L_dot = None
        self.e_integral = None

    # =========================================================
    @property
    def feature_dim(self):
        return 3 * self.N if self.matrix_3d else 2 * self.N

    # =========================================================
    def reset(self):
        self.L_prev = None
        self.L_hat = None
        self.L_dot = None
        self.e_integral = None
       
    # =========================================================
    def update_L_hat(self, feature_hat, last_distance=None, tag_lost=False):
        if last_distance is None:
            self.L_hat = None
            return
        
        if tag_lost and self.L_hat is not None:
            return self.L_hat
        
        feature_hat = np.asarray(feature_hat, dtype=float).flatten()

        if self.matrix_3d and self.matrix_delta:
            self.L_hat = self.geometry.build_interaction_matrix_delta(feature_hat)

        elif self.matrix_3d and not self.matrix_delta:
            self.L_hat = self.geometry.build_interaction_matrix(feature_hat)

        elif not self.matrix_3d and self.matrix_delta:
            self.L_hat = self.geometry.build_interaction_matrix_delta(feature_hat, last_distance)

        elif not self.matrix_3d and not self.matrix_delta:
            self.L_hat = self.geometry.build_interaction_matrix(feature_hat, last_distance)

        return self.L_hat
       
    # =========================================================
    def compute_Ldot(self, dt):
        if self.L_hat is None:
            self.L_dot = None
            return None

        if dt <= 1e-6:
            self.L_dot = np.zeros_like(self.L_hat)
            return self.L_dot

        if self.L_prev is None:
            self.L_prev = self.L_hat.copy()
            self.L_dot = np.zeros_like(self.L_hat)
            return self.L_dot

        self.L_dot = (self.L_hat - self.L_prev) / dt
        self.L_prev = self.L_hat.copy()
        return self.L_dot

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

        if self.matrix_3d and self.matrix_delta:
            for i in range(self.N):
                idx = 3 * i
                x, y, delta = feature_hat[idx:idx + 3]
                x_dot = feature_dot[idx, 0]
                y_dot = feature_dot[idx + 1, 0]
                delta_dot = feature_dot[idx + 2, 0]
                Ldot_rows.append(self.geometry.interaction_matrix_delta_3d_dot_pixel(x, y, delta, x_dot, y_dot, delta_dot))

        elif self.matrix_3d and not self.matrix_delta:
            for i in range(self.N):
                idx = 3 * i
                x, y, Z = feature_hat[idx:idx + 3]
                x_dot = feature_dot[idx, 0]
                y_dot = feature_dot[idx + 1, 0]
                Z_dot = feature_dot[idx + 2, 0]
                Ldot_rows.append(self.geometry.interaction_matrix_3d_dot_pixel(x, y, Z, x_dot, y_dot, Z_dot))

        elif not self.matrix_3d and self.matrix_delta:
            last_distance = np.asarray(last_distance, dtype=float).reshape(self.N)
            for i in range(self.N):
                idx = 2 * i
                x, y = feature_hat[idx:idx + 2]
                delta = last_distance[i]
                x_dot = feature_dot[idx, 0]
                y_dot = feature_dot[idx + 1, 0]

                L3 = self.geometry.interaction_matrix_delta_3d(x, y, delta)
                delta_dot = float(L3[2, :] @ camera_nu.flatten())

                Ldot_rows.append(self.geometry.interaction_matrix_delta_2d_dot_pixel(x, y, delta, x_dot, y_dot, delta_dot))

        elif not self.matrix_3d and not self.matrix_delta:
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
    def compute_control_tau(self, feature_hat, last_distance, nu_B_hat, distance, e_norm, e_pixel, dt, tag_lost=False,):
        _ = distance
        nu_B_hat = np.asarray(nu_B_hat, dtype=float).reshape(6, 1)
        e_norm = np.asarray(e_norm, dtype=float).reshape(-1, 1)
        e_pixel = np.asarray(e_pixel, dtype=float).reshape(-1, 1)

        L = self.update_L_hat(feature_hat, last_distance, tag_lost)
        L_dot = self.compute_Ldot(dt)

        if self.L_hat is None or self.L_dot is None or nu_B_hat is None:
            return np.zeros(6)

        alpha = self.geometry.compute_alpha(self.L_hat)
        gamma = self.geometry.compute_gamma(nu_B_hat)
        nu_C_hat = self.geometry.T_bc_0 @ nu_B_hat
        e_dot_hat = L @ nu_C_hat
        l_dot = self.L_dot @ nu_B_hat
        gams = alpha @ gamma

        if self.control_dls:
            A = L.T @ L + mu**2 * np.eye(6)
            L_pinv = np.linalg.solve(A, L.T)
            v_P = - self.Kp @ L_pinv @ e_pixel
            v_D = - self.Kd @ L_pinv @ e_dot_hat
            v_dt = - L_pinv @ L_dot @ nu_C_hat
        else:
            A = np.linalg.pinv(alpha)
            tau_P = -self.Kp @ A @ e_norm
            tau_D = -self.Kd @ A @ e_dot_hat
            tau_L = -A @ l_dot
            tau_gamma = A @ alpha @ gamma

        Vc = v_P + v_D + v_dt

        return Vc.reshape(6)

    # =========================================================
    def compute_control_tau_classic(self, feature_hat, last_distance, nu_B_hat, distance, e_norm, e_pixel, dt, tag_lost=False,):
        _ = distance
        nu_B_hat = np.asarray(nu_B_hat, dtype=float).reshape(6, 1)
        e_norm = np.asarray(e_norm, dtype=float).reshape(-1, 1)
        e_pixel = np.asarray(e_pixel, dtype=float).reshape(-1, 1)

        self.update_L_hat(feature_hat, last_distance, tag_lost)
        self.compute_Ldot_analytical(feature_hat, nu_B_hat, last_distance)

        if self.L_hat is None or self.L_dot is None or nu_B_hat is None:
            return np.zeros(6)

        alpha = self.geometry.compute_alpha(self.L_hat)
        gamma = self.geometry.compute_gamma(nu_B_hat)
        e_dot_hat = self.L_hat @ self.geometry.T_bc_0 @ nu_B_hat
        l_dot = self.L_dot @ self.geometry.T_bc_0 @ nu_B_hat
        gams = alpha @ gamma

        if self.control_dls:
            A = alpha.T @ alpha + mu**2 * np.eye(6)
            tau_P = - self.Kp @ np.linalg.solve(A, alpha.T @ e_pixel).reshape(6)
            tau_D = - self.Kd @ np.linalg.solve(A, alpha.T @ e_dot_hat).reshape(6)
            tau_L = - np.linalg.solve(A, alpha.T @ l_dot).reshape(6)
            tau_G = np.linalg.solve(A, alpha.T @ gams).reshape(6)
        else:
            A_pinv = np.linalg.pinv(alpha)
            tau_P = (- self.Kp @ A_pinv @ e_pixel).reshape(6)
            tau_D = (- self.Kd @ A_pinv @ e_dot_hat).reshape(6)
            tau_L = (- A_pinv @ l_dot).reshape(6)
            tau_G = (A_pinv @ gams).reshape(6)

        tau = tau_P + tau_D + tau_L + tau_G

        if np.max(np.abs(e_pixel)) < dead_band:
            tau[:] = 0

        self.limit_force(tau)

        return tau.reshape(6), tau_P, tau_D, tau_L, tau_G

    # =========================================================
    def compute_control_tau_L_analytical(self, feature_hat, last_distance, nu_B_hat, distance, e_norm, e_pixel, dt, tag_lost=False,):
        _ = distance
        nu_B_hat = np.asarray(nu_B_hat, dtype=float).reshape(6, 1)
        e_norm = np.asarray(e_norm, dtype=float).reshape(-1, 1)
        e_pixel = np.asarray(e_pixel, dtype=float).reshape(-1, 1)

        self.update_L_hat(feature_hat, last_distance, tag_lost)
        self.compute_Ldot_analytical(feature_hat, nu_B_hat, last_distance)

        if self.L_hat is None or self.L_dot is None:
            return np.zeros(6)

        alpha = self.geometry.compute_alpha(self.L_hat)
        gamma = self.geometry.compute_gamma(nu_B_hat)

        A = alpha.T @ alpha + mu**2 * np.eye(6)

        e_dot_hat = self.L_hat @ self.geometry.T_bc_0 @ nu_B_hat
        l_dot = self.L_dot @ self.geometry.T_bc_0 @ nu_B_hat
        gams = alpha @ gamma

        tau_P = - self.Kp @ np.linalg.solve(A, alpha.T @ e_pixel).reshape(6)
        tau_D = - self.Kd @ np.linalg.solve(A, alpha.T @ e_dot_hat).reshape(6)
        tau_L = - np.linalg.solve(A, alpha.T @ l_dot).reshape(6)
        tau_gamma = np.linalg.solve(A, alpha.T @ gams).reshape(6)

        tau = tau_P + tau_D + tau_L + tau_gamma

        if np.max(np.abs(e_pixel)) < dead_band:
            tau[:] = 0

        self.limit_force(tau)

        return tau.reshape(6)
    
    # =========================================================
    def compute_control_ibvs1(self, L, distance, e_norm, e_pixel, dt):
        _ = distance
        L = np.asarray(L, dtype=float)
        e_norm = np.asarray(e_norm, dtype=float).reshape(-1, 1)
        e_pixel = np.asarray(e_pixel, dtype=float).reshape(-1, 1)

        A = L.T @ L + mu**2 * np.eye(6)

        if self.e_integral is None:
            self.e_integral = np.zeros_like(e_pixel)

        self.e_integral += e_norm * dt

        vp = np.linalg.solve(A, L.T @ e_pixel).flatten()
        vi = np.linalg.solve(A, L.T @ self.e_integral).flatten()
        Vc = -lambda_gain * (self.Kp @ vp + self.Ki @ vi)

        if np.max(np.abs(e_pixel)) < dead_band:
            Vc[:] = 0

        self.limit_velocity(Vc)

        return Vc.reshape(6)

    # =========================================================
    def compute_control_tau__xy(self, feature_hat, last_distance, nu_B_hat, distance, 
                                e_norm, e_pixel, dt, tag_lost=False,):
        
        nu_B_hat = np.asarray(nu_B_hat, dtype=float).reshape(6, 1)
        e_norm = np.asarray(e_norm, dtype=float).reshape(-1, 1)
        e_pixel = np.asarray(e_pixel, dtype=float).reshape(-1, 1)

        self.update_L_hat(feature_hat, last_distance, tag_lost)

        alpha = self.geometry.compute_alpha(self.L_hat)
        idx_xy = [0, 1, 3, 4]
        idx_z  = [2, 5]
        
        alpha_xy = alpha[:, idx_xy]
        alpha_z  = alpha[:, idx_z]

        A = alpha.T @ alpha + mu**2 * np.eye(6)
        
        # CORRECT MATRIX SLICING (Square Matrices)
        A_xy = A[np.ix_(idx_xy, idx_xy)] # 4x4 matrix
        A_z  = A[np.ix_(idx_z, idx_z)]   # 2x2 matrix

        gamma = self.geometry.compute_gamma(nu_B_hat)
        e_dot_hat = self.L_hat @ self.geometry.T_bc_0 @ nu_B_hat
        l_dot = self.L_dot @ self.geometry.T_bc_0 @ nu_B_hat
        
        # Extract corresponding rows from the vectors
        l_dot_xy = l_dot[idx_xy] # Assuming l_dot is 6x1
        l_dot_z  = l_dot[idx_z]

        gams = alpha @ gamma
        gams_xy = gams[idx_xy]
        gams_z  = gams[idx_z]

        # Solve the decoupled systems
        tau_xy = -self.Kp_xy @ np.linalg.solve(A_xy, alpha_xy.T @ e_norm).reshape(4) \
                 -self.Kd_xy @ np.linalg.solve(A_xy, alpha_xy.T @ e_dot_hat).reshape(4) \
                 -np.linalg.solve(A_xy, alpha_xy.T @ l_dot_xy).reshape(4) \
                 +np.linalg.solve(A_xy, alpha_xy.T @ gams_xy).reshape(4)

        tau_z  = -self.Kp_z @ np.linalg.solve(A_z, alpha_z.T @ e_norm).reshape(2) \
                 -self.Kd_z @ np.linalg.solve(A_z, alpha_z.T @ e_dot_hat).reshape(2) \
                 -np.linalg.solve(A_z, alpha_z.T @ l_dot_z).reshape(2) \
                 +np.linalg.solve(A_z, alpha_z.T @ gams_z).reshape(2)

        # Recombine into the full 6-DOF tau vector
        tau = np.zeros(6)
        tau[idx_xy] = tau_xy
        tau[idx_z]  = tau_z

        self.limit_force(tau)

        return tau.reshape(6)

    # =========================================================
    def compute_control_ibvs3(self, L, distance, e_norm, pixel_norm):
        _ = distance

    # =========================================================
    def compute_control_ibvs4(self, L, distance, e_norm, pixel_norm):
        _ = distance

    # =========================================================
    def limit_velocity(self, Vc):
        Vc = np.asarray(Vc)
        vnorm = np.linalg.norm(Vc[:3])
        if vnorm > MAX_LIN_VEL:
            Vc[:3] *= MAX_LIN_VEL / vnorm

        wnorm = np.linalg.norm(Vc[3:])
        if wnorm > MAX_ANG_VEL:
            Vc[3:] *= MAX_ANG_VEL / wnorm

    # =========================================================
    def limit_force(self, tau):
        force = np.linalg.norm(tau[:3])
        if force > MAX_FORCE:
            tau[:3] *= MAX_FORCE / force

        moment = np.linalg.norm(tau[3:])
        if moment > MAX_MOMEN:
            tau[3:] *= MAX_MOMEN / moment

    # =========================================================
    def set_gains(self, kp, kd, ki):
        if min(kp) < 0 or min(kd) < 0 or min(ki) < 0:
            raise ValueError("Gains must be positive, put actuator direction in rc.axis_sign")
        self.Kp = np.diag(np.asarray(kp, dtype=float))
        self.Kd = np.diag(np.asarray(kd, dtype=float))
        self.Ki = np.diag(np.asarray(ki, dtype=float))

    # =========================================================
    def set_rc_mapping(self, axis_sign, pwm_per_newton, pwm_neutral, pwm_min, pwm_max, heave_bias):
        axis_sign = np.asarray(axis_sign, dtype=float).reshape(6)
        if not np.all(np.abs(axis_sign) == 1):
            raise ValueError("rc.axis_sign entries must be +1 or -1")
        self.axis_sign = axis_sign
        self.pwm_per_newton = float(pwm_per_newton)
        self.pwm_neutral = int(pwm_neutral)
        self.pwm_min = int(pwm_min)
        self.pwm_max = int(pwm_max)
        self.heave_bias = int(heave_bias)

    # =========================================================
    def force_to_pwm(self, F, sign=1.0, bias=0):
        pwm = self.pwm_neutral + sign * F * self.pwm_per_newton + bias
        return int(np.clip(pwm, self.pwm_min, self.pwm_max))

    # =========================================================
    def compute_force_pwm(self, tau):
        tau = np.asarray(tau, dtype=float).reshape(6)
        s = self.axis_sign
        pwm = [self.pwm_neutral] * 18
        pwm[4] = self.force_to_pwm(tau[0], s[0])
        pwm[5] = self.force_to_pwm(tau[1], s[1])
        pwm[2] = self.force_to_pwm(tau[2], s[2], self.heave_bias)
        pwm[1] = self.force_to_pwm(tau[3], s[3])
        pwm[0] = self.force_to_pwm(tau[4], s[4])
        pwm[3] = self.force_to_pwm(tau[5], s[5])
        return pwm

    # =========================================================
    def compute_vel_pwm(self, Vb, Wb, heave_bias=0):
        Vb = np.asarray(Vb, dtype=float).reshape(3)
        Wb = np.asarray(Wb, dtype=float).reshape(3)

        pwm = [1500] * 18
        pwm[4] = int(np.clip(1500 + 400 * Vb[0], 1100, 1900))
        pwm[5] = int(np.clip(1500 + 400 * Vb[1], 1100, 1900))
        pwm[2] = int(np.clip(1500 + 400 * Vb[2] + heave_bias, 1100, 1900))
        pwm[1] = int(np.clip(1500 + 400 * Wb[0], 1100, 1900))
        pwm[0] = int(np.clip(1500 + 400 * Wb[1], 1100, 1900))
        pwm[3] = int(np.clip(1500 + 400 * Wb[2], 1100, 1900))
        return pwm
