#!/usr/plocal/bin/python3

### outputs a cosine wave ###

import numpy as np

### setup the time domain ###

N      =  1024     # power of 2, for best results   
tmin   = -15.0
tmax   =  15.0
deltat = (tmax-tmin)/float(N)

### parameters for the function ###

T = 1.0   # period of the cosine wave 

### step through domain, print t and f(t) ### 
with open("cosgen.txt", "w") as f:
    for i in range(0,N):
        time = tmin + deltat*i
        cost = np.cos(2.0*np.pi*time)
        print("%16.12f %16.12f" % (time,cost), file=f)

with open("singen.txt", "w") as f:
    for i in range(0,N):
        time = tmin + deltat*i
        cost = np.sin(2.0*np.pi*time)
        print("%16.12f %16.12f" % (time,cost), file=f)

with open("cosphigen.txt", "w") as f:
    for i in range(0,N):
        time = tmin + deltat*i
        cost = np.cos(2.0*np.pi*time + np.pi/4)
        print("%16.12f %16.12f" % (time,cost), file=f)

with open("cosphicosgen.txt", "w") as f:
    for i in range(0,N):
        time = tmin + deltat*i
        cost = np.cos(2.0*np.pi*time + np.pi/6) + np.cos(np.pi*time)
        print("%16.12f %16.12f" % (time,cost), file=f)


