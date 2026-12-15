#!/usr/plocal/bin/python3
import numpy as np
import matplotlib.pyplot as plt

df1 = np.loadtxt("signal.dat",usecols=(0,1))
df2 = np.loadtxt("gaussgen.txt",usecols=(0,1))

t1, t2   = df1[:,0], df2[:,0]
funt1, funt2   = df1[:,1], df2[:,1]
N1, N2     = len(t1),len(t2)
Δt1, Δt2 = t1[1]-t1[0], t2[1]-t2[0]

### perform the fast fourier transform ###

funf1 = np.fft.fft(funt1)
freq1 = np.fft.fftfreq(N1,Δt1)  # must supply N and dt to get correct df!
funf2 = np.fft.fft(funt2)
freq2 = np.fft.fftfreq(N2,Δt2)  # must supply N and dt to get correct df!
filtered = funf1 * funf2
funt = np.fft.ifft(filtered)
funt = np.fft.fftshift(funt)

fig = plt.figure(figsize=(12,6))

plt.plot(t1,funt1,'r',label='signal')
plt.plot(t1,funt,'k--',label='filtered')

plt.axis([np.min(t1), np.max(t1)+0.1, 1.1*np.min(np.abs(funt1)), 1.1*np.max(np.abs(funt1))])
plt.legend(loc="upper right")
plt.xlabel("time")
plt.ylabel("amplitude")

plt.tight_layout()
plt.savefig('convolve.png')
plt.show()