import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import time

class PINN(nn.Module):

    def __init__(self):
        super().__init__()
        nhidden = 70

        self.net = nn.Sequential(
            nn.Linear(1, nhidden),
            nn.Tanh(),
            nn.Linear(nhidden, nhidden),
            nn.Tanh(),
            nn.Linear(nhidden, 2)   # outputs: psi(x), E
        )

    def forward(self, x):
        return self.net(x)

# collocation points in space
x_collocation = torch.linspace(-5, 5, 400).view(-1,1).requires_grad_(True)

model = PINN()

learning_rate = 0.0001
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

nepochs = 5050
lossfunc = []

start_cpu_time = time.process_time()

for epoch in range(nepochs):

    optimizer.zero_grad(set_to_none=True)

    out = model(x_collocation)
    psi = out[:,0:1]
    E   = out[:,1:2]

    # first derivative
    dpsi_dx = torch.autograd.grad(psi, x_collocation,
                                  torch.ones_like(psi),
                                  create_graph=True)[0]

    # second derivative
    d2psi_dx2 = torch.autograd.grad(dpsi_dx, x_collocation,
                                    torch.ones_like(dpsi_dx),
                                    create_graph=True)[0]

    # Schrodinger residual
    V = 0.5 * x_collocation**2
    schrodinger = -0.5*d2psi_dx2 + V*psi - E*psi

    loss_physics = torch.mean(schrodinger**2)

    # normalization condition
    loss_norm = (torch.trapz(psi.squeeze()**2, x_collocation.squeeze()) - 1.0)**2

    # boundary condition: psi -> 0 at large |x|
    psi_left  = model(torch.tensor([[-5.0]]) )[0,0]
    psi_right = model(torch.tensor([[ 5.0]]) )[0,0]
    loss_bc = psi_left**2 + psi_right**2

    loss = loss_physics + 10*loss_norm + 10*loss_bc

    lossfunc.append(loss.detach().numpy())

    loss.backward()
    optimizer.step()

end_cpu_time = time.process_time()
print(f"CPU time used: {end_cpu_time - start_cpu_time:.4f} seconds")

plt.figure(figsize=(12,8))

plt.subplot(2,2,1)
plt.semilogy(lossfunc)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training loss")
plt.grid()

x_test = torch.linspace(-5,5,200).view(-1,1)
out = model(x_test).detach().numpy()

psi_pinn = out[:,0]
E_pinn   = np.mean(out[:,1])

x_plot = x_test.numpy().flatten()
psi_exact = np.pi**(-0.25)*np.exp(-x_plot**2/2)

plt.subplot(2,2,2)
plt.plot(x_plot, psi_pinn, label="PINN", color="red")
plt.plot(x_plot, psi_exact, "--", label="Exact", color="blue")
plt.xlabel("x")
plt.ylabel("psi(x)")
plt.legend()
plt.title(f"Ground state, E ≈ {E_pinn:.4f}")

# store ground state for orthogonality
with torch.no_grad():
    psi0 = model(x_collocation)[:,0:1]

model1 = PINN()
optimizer1 = torch.optim.Adam(model1.parameters(), lr=0.01)

lossfunc1 = []

for epoch in range(nepochs):

    optimizer1.zero_grad(set_to_none=True)

    out = model1(x_collocation)
    psi = out[:,0:1]
    E   = out[:,1:2]

    dpsi_dx = torch.autograd.grad(psi, x_collocation,
                                  torch.ones_like(psi),
                                  create_graph=True)[0]

    d2psi_dx2 = torch.autograd.grad(dpsi_dx, x_collocation,
                                    torch.ones_like(dpsi_dx),
                                    create_graph=True)[0]

    V = 0.5 * x_collocation**2
    schrodinger = -0.5*d2psi_dx2 + V*psi - E*psi
    loss_physics = torch.mean(schrodinger**2)

    loss_norm = (torch.trapz(psi.squeeze()**2, x_collocation.squeeze()) - 1.0)**2

    psi_left  = model1(torch.tensor([[-5.0]]) )[0,0]
    psi_right = model1(torch.tensor([[ 5.0]]) )[0,0]
    loss_bc = psi_left**2 + psi_right**2

    # ORTHOGONALITY CONDITION
    ortho = torch.trapz((psi.squeeze()*psi0.squeeze()),
                        x_collocation.squeeze())
    loss_ortho = ortho**2

    loss = loss_physics + 10 * loss_norm + 10 * loss_bc + 10 * loss_ortho
    lossfunc1.append(loss.detach().numpy())

    loss.backward()
    optimizer1.step()

x_test = torch.linspace(-5,5,200).view(-1,1)
out1 = model1(x_test).detach().numpy()

psi1_pinn = out1[:,0]
E1_pinn   = np.mean(out1[:,1])

psi1_exact = np.sqrt(2)*x_plot*np.pi**(-0.25)*np.exp(-x_plot**2/2)

plt.subplot(2,2,3)
plt.plot(x_plot, psi1_pinn, label="PINN excited", color="red")
plt.plot(x_plot, psi1_exact, "--", label="Exact", color="blue")
plt.legend()
plt.xlabel("x")
plt.ylabel("psi1(x)")
plt.title(f"First excited state, E ≈ {E1_pinn:.4f}")

plt.tight_layout()
plt.show()

