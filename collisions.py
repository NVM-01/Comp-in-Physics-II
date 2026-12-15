import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import os

matplotlib.rcParams.update({'font.size': 16})
### animation parameters ###

xmin = 0.0
xmax = 10.0
ymin = 0.0
ymax = 10.0
tmin = 0.0
tmax = 60.0
vmin = 0.0
vmax = 1.0
dt = 0.03

### define particle(s) ##############################################################

### (nb - ideally particles should move << 1 radius in dt) ###

npart = 20

px = np.random.uniform(xmin+0.5, xmax-0.5, npart)
py = np.random.uniform(ymin+0.5, ymax-0.5, npart)
vx = np.random.uniform(-2.0, 2.0, npart)
vy = np.random.uniform(-2.0, 2.0, npart)
ax = np.zeros(npart)
ay = np.zeros(npart)
m  = np.ones(npart)
r  = 0.2 * np.ones(npart)
rp = 65 * r  # particle radius in points(?)

colors = ['b', 'k', 'r', 'g']
colors = colors * npart / len(colors)

### create the animation frames ####################################################

iframe = 0

for t in np.arange(tmin, tmax, dt):
    px += vx * dt
    py += vy * dt

    for i in range(npart):
        # right wall
        if px[i] >= xmax and vx[i] > 0:
            vx[i] *= -1
            px[i] = xmax

        # left wall
        if px[i] <= xmin and vx[i] < 0:
            vx[i] *= -1
            px[i] = xmin

        # top wall
        if py[i] >= ymax and vy[i] > 0:
            vy[i] *= -1
            py[i] = ymax

        # bottom wall
        if py[i] <= ymin and vy[i] < 0:
            vy[i] *= -1
            py[i] = ymin

    for i in range(npart):
        for j in range(i+1, npart):
            dx = px[i] - px[j]
            dy = py[i] - py[j]
            dist = np.sqrt(dx**2 + dy**2)

            if dist <= (r[i] + r[j]):
                if dist == 0:
                    continue

                # unit normal
                nx = dx / dist
                ny = dy / dist

                # relative velocity
                dvx = vx[i] - vx[j]
                dvy = vy[i] - vy[j]

                # velocity along normal
                vn = dvx*nx + dvy*ny

                # only collide if approaching
                if vn < 0:

                    impulse = (2 * vn) / (m[i] + m[j])

                    vx[i] -= impulse * m[j] * nx
                    vy[i] -= impulse * m[j] * ny

                    vx[j] += impulse * m[i] * nx
                    vy[j] += impulse * m[i] * ny

                    # --- fix overlap ---
                    overlap = (r[i] + r[j] - dist) / 2
                    px[i] += nx * overlap
                    py[i] += ny * overlap
                    px[j] -= nx * overlap
                    py[j] -= ny * overlap


    ### --- DRAW FRAME ---
    output_filename = '%d.png' % iframe

    fig = plt.figure(figsize=(6,6))
    plt.scatter(px, py, c=colors, s=rp*rp)

    plt.axis([xmin, xmax, ymin, ymax])
    plt.title('Simulation Time = ' + str(round(t,1)))

    plt.tick_params(
        axis='both',
        which='both',
        bottom=False, top=False,
        right=False, left=False,
        labelbottom=False, labelleft=False
    )

    plt.grid()
    plt.savefig(output_filename, format="png")
    plt.close(fig)

    iframe += 1

### stitch together the frames to make a movie ######################################

os.system("rm -f collisions.mp4")
os.system("ffmpeg -y -framerate 30 -i %d.png -vf scale=432:432 collisions.mp4")
os.system("rm -f *.png")