import numpy as np


# вхідні дані користувача:
# S_in  = (1, 0, 0, 1)
# S_out = (1, -0.137, 0.107, -0.985)

# вектор Стокса на вході контролера поляризації
S_in = np.array([1.0, 0.0, 0.0, 1.0])

# цільовий вектор Стокса на виході контролера поляризації
S_out_target = np.array([1.0, -0.137, 0.107, -0.985])


def deg(value_rad):
    """Переведення радіан у градуси."""
    return np.degrees(value_rad)


def muller_qwp(theta_deg):
    """Матриця Мюллера для чвертьхвильової пластинки lambda/4."""
    theta = np.radians(theta_deg)
    cos2 = np.cos(2 * theta)
    sin2 = np.sin(2 * theta)

    return np.array([
        [1, 0, 0, 0],
        [0, cos2 ** 2, cos2 * sin2, -sin2],
        [0, cos2 * sin2, sin2 ** 2, cos2],
        [0, sin2, -cos2, 0]
    ])


def muller_hwp(theta_deg):
    """Матриця Мюллера для напівхвильової пластинки lambda/2."""
    theta = np.radians(theta_deg)
    cos4 = np.cos(4 * theta)
    sin4 = np.sin(4 * theta)

    return np.array([
        [1, 0, 0, 0],
        [0, cos4, sin4, 0],
        [0, sin4, -cos4, 0],
        [0, 0, 0, -1]
    ])


# для вхідного стану S_in = (1, 0, 0, 1) світло має праву/ліву кругову поляризацію,
# у такому випадку азимут theta_in формально не визначений, оскільки S1 = 0 і S2 = 0,
# для розрахунку можна прийняти довільний азимут, нехай theta_in = 0 градусів.
theta_in = 0.0

# азимут вихідного стану поляризації:
# theta_out = 1/2 * atan2(S2, S1)
theta_out = 0.5 * deg(np.arctan2(S_out_target[2], S_out_target[1]))

# кути еліптичності:
# epsilon = 1/2 * arcsin(S3 / S0)
epsilon_in = 0.5 * deg(np.arcsin(S_in[3] / S_in[0]))
epsilon_out = 0.5 * deg(np.arcsin(S_out_target[3] / S_out_target[0]))

# кути елементів контролера поляризації
alpha1 = theta_in
alpha3 = theta_out

theta_out_1 = theta_in + epsilon_in
theta_out_2 = alpha3 - epsilon_out
alpha2 = (theta_out_1 + theta_out_2) / 2

# розрахунок результуючої матриці контролера:
# контролер має структуру QWP(alpha1) -> HWP(alpha2) -> QWP(alpha3)
M1 = muller_qwp(alpha1)
M2 = muller_hwp(alpha2)
M3 = muller_qwp(alpha3)
M_controller = M3 @ M2 @ M1

# обчислення вихідного стану за знайденими кутами
S_out_calc = M_controller @ S_in

# оцінка похибки між розрахованим і заданим вихідним станом
error = S_out_calc - S_out_target
max_error = np.max(np.abs(error))

print('--- Розрахунок поляризаційного контролера ---')
print('Вхідний стан S_in: ', S_in)
print('Заданий вихідний стан S_out:', S_out_target)
print()
print(f'theta_in = {theta_in:.2f}°')
print(f'theta_out = {theta_out:.2f}°')
print(f'epsilon_in = {epsilon_in:.2f}°')
print(f'epsilon_out = {epsilon_out:.2f}°')
print()
print('Розраховані кути елементів контролера:')
print(f'alpha1 = {alpha1:.2f}°')
print(f'alpha2 = {alpha2:.2f}°')
print(f'alpha3 = {alpha3:.2f}°')
print()
print('Розрахований вихідний стан:')
print(np.round(S_out_calc, 3))
print('Похибка:')
print(np.round(error, 6))
print(f'Максимальна абсолютна похибка: {max_error:.6f}')
