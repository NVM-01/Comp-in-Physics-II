
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import os
from scipy.integrate import odeint

matplotlib.rcParams.update({'font.size': 16})

G = 1.0  # gravitational constant (scaled)

def three_body(y, t, m1, m2, m3):
    # unpack variables
    x1, y1, vx1, vy1, \
    x2, y2, vx2, vy2, \
    x3, y3, vx3, vy3 = y

    # distances
    def accel(xi, yi, xj, yj, mj):
        dx = xi - xj
        dy = yi - yj
        r = np.sqrt(dx**2 + dy**2) + 1e-8  # avoid division by zero
        return -G * mj * dx / r**3, -G * mj * dy / r**3

    # accelerations
    ax1, ay1 = accel(x1, y1, x2, y2, m2)
    ax, ay = accel(x1, y1, x3, y3, m3)
    ax1 += ax
    ay1 += ay

    ax2, ay2 = accel(x2, y2, x1, y1, m1)
    ax, ay = accel(x2, y2, x3, y3, m3)
    ax2 += ax
    ay2 += ay

    ax3, ay3 = accel(x3, y3, x1, y1, m1)
    ax, ay = accel(x3, y3, x2, y2, m2)
    ax3 += ax
    ay3 += ay

    return [
        vx1, vy1, ax1, ay1,
        vx2, vy2, ax2, ay2,
        vx3, vy3, ax3, ay3
    ]


### initial conditions ###
m1 = np.random.uniform(1.0, 3.0)
m2 = np.random.uniform(1.0, 3.0)
m3 = np.random.uniform(1.0, 3.0)


y0 = [
     np.random.uniform(-1.0, 1.0), np.random.uniform(-1.0, 1.0),  0.0,  0.5,   # body 1
     np.random.uniform(-1.0, 1.0), np.random.uniform(-1.0, 1.0),  0.0, -0.5,   # body 2
     np.random.uniform(-1.0, 1.0), np.random.uniform(-1.0, 1.0), -0.5,  0.0    # body 3
]

# control center of mass to prevent drifting too far
vx_cm = (m1 * y0[2] + m2 * y0[6] + m3 * y0[10]) / (m1 + m2 + m3)
vy_cm = (m1 * y0[3] + m2 * y0[7] + m3 * y0[11]) / (m1 + m2 + m3)

y0[2] -= vx_cm /4
y0[6] -= vx_cm /4
y0[10] -= vx_cm /4

y0[3] -= vy_cm /4
y0[7] -= vy_cm /4
y0[11] -= vy_cm /4

### time grid ###
t = np.arange(0.0, 30.0, 0.01)

### solve ###
sol = odeint(three_body, y0, t, args=(m1, m2, m3))


### plot trajectories ###
plt.figure(figsize=(6,6))

plt.plot(sol[:,0], sol[:,1], 'r', label='Body 1')
plt.plot(sol[:,4], sol[:,5], 'b', label='Body 2')
plt.plot(sol[:,8], sol[:,9], 'g', label='Body 3')

plt.legend()
plt.xlabel('x')
plt.ylabel('y')
plt.grid()
plt.axis('equal')
plt.title('3-Body Trajectories')

plt.show()

# for i in range(0, len(t), 5):
#
#     plt.figure(figsize=(6,6))
#
#     plt.scatter(sol[i,0], sol[i,1], c='r')
#     plt.scatter(sol[i,4], sol[i,5], c='b')
#     plt.scatter(sol[i,8], sol[i,9], c='g')
#
#     plt.plot(sol[:i,0], sol[:i,1], 'r-', alpha=0.5)
#     plt.plot(sol[:i,4], sol[:i,5], 'b-', alpha=0.5)
#     plt.plot(sol[:i,8], sol[:i,9], 'g-', alpha=0.5)
#
#     plt.xlim(-3,3)
#     plt.ylim(-3,3)
#     plt.grid()
#
#     plt.savefig(f"{i}.png")
#     plt.close()
#
# os.system("rm -f 3body.mp4")
# os.system("ffmpeg -y -framerate 30 -i %d.png -vf scale=432:432 3body.mp4")
# os.system("rm -f *.png")