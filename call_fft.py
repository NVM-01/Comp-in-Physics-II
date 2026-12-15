#!/usr/plocal/bin/python3

### reads a file, calls numpy.fft, plots output ###

import numpy as np
import matplotlib.pyplot as plt

### read the data ###

filename = "gaussgen.txt"
data = np.loadtxt(filename,usecols=(0,1))

time   = data[:,0]
funt   = data[:,1]
N      = len(time)
deltat = time[1]-time[0]

### perform the fast fourier transform ###

funf = np.fft.fft(funt)
freq = np.fft.fftfreq(N,deltat)  # must supply N and dt to get correct df! 
funf = np.fft.fftshift(funf)
freq = np.fft.fftshift(freq)

for i in range(0,len(freq)):
    print("%16.12f %16.12f %16.12f" % (freq[i],funf.real[i],funf.imag[i]))

### make plots ###

ymax = 1.1*np.max(np.abs(funt))
ymin = -ymax
xmax = np.max(time)
xmin = np.min(time)

fig = plt.figure(figsize=(6,6.5))

fig.add_subplot(311)
plt.plot(time,funt,c='k',label='time domain')
plt.axis([xmin,xmax+0.1,ymin,ymax])
plt.legend(loc="upper right")
plt.xlabel("time")
plt.ylabel("amplitude")

fig.add_subplot(312)
plt.plot(freq,funf.real,c='k',label='freq domain')
plt.axis([xmin,xmax+0.1,-1.1*np.max(np.abs(funf.real)),1.1*np.max(np.abs(funf.real))])
plt.legend(loc="upper right")
plt.xlabel("freq")
plt.ylabel("amplitude")

fig.add_subplot(313)
plt.plot(freq,funf.imag, c='k',label='freq domain')
plt.axis([xmin,xmax+0.1,-1.1*np.max(np.abs(funf.imag)),1.1*np.max(np.abs(funf.imag))])
plt.legend(loc="upper right")
plt.xlabel("freq")
plt.ylabel("amplitude")

plt.tight_layout()
plt.savefig('gaussfft.png')
plt.show()

#
