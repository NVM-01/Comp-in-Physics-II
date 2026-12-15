#!/usr/plocal/bin/python3

### outputs a cosine wave ###

import numpy as np

### setup the time domain ###

N      =  1024     # power of 2, for best results
tmin   = -15.0
tmax   =  15.0
deltat = (tmax-tmin)/float(N)
sigma = 1

### parameters for the function ###

T = 1.0   # period of the cosine wave

### step through domain, print t and f(t) ###
with open("gaussgen.txt", "w") as f:
    for i in range(0,N):
        time = tmin + deltat*i
        cost = (1.0/(np.sqrt(2.0*N*np.pi)))*np.exp(-0.5*(time**2))
        print("%16.12f %16.12f" % (time,cost), file=f)