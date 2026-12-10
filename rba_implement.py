import time
from dataclasses import dataclass, field

import numpy as np
import scipy.io
import torch
import matplotlib.pyplot as plt
from scipy.stats import qmc
from torch.optim import lr_scheduler

donde = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


@dataclass
class Config:
    data_path: str = './AC.mat'
    seed: int = 2341
    layers: list = field(default_factory=lambda: [2] + [128] * 6 + [1]) #arqui
    borde_puntos: int = 100  # puntos de borde por lado
    coloca_puntos: int = 25600  # puntos de colocacion
    lr: float = 1e-3
    epochs: int = 300000
    lr_step: int = 5000  # cada cuantos epochs baja el lr
    lr_gamma: float = 0.9  # factor de decaimiento de lr
    epoch_imprime: int = 1000  # cada cuanto imprime
    w_ic: float = 1.0  
    w_bc: float = 1.0     


def grad(u, x): #para derivar
    return torch.autograd.grad(
        u, x,
        grad_outputs=torch.ones_like(u),
        create_graph=True, # para u_xx
    )[0]


def numpy_a_pytorch(a, con_grad=False):
    return torch.tensor(a, dtype=torch.float32, 
                        device=donde).requires_grad_(con_grad) #por si se deriva





class NN(torch.nn.Module):
    def __init__(self, layers):
        super().__init__()
        capas = []
        for i in range(len(layers) - 2): 

            lin = torch.nn.Linear(layers[i], layers[i + 1]) #regresion lineal
            torch.nn.init.xavier_normal_(lin.weight)
            capas += [lin, torch.nn.Tanh()]  #capa + tahn
        
        lin = torch.nn.Linear(layers[-2], layers[-1])  
        torch.nn.init.xavier_normal_(lin.weight)
        capas.append(lin)
        self.red = torch.nn.Sequential(*capas) #arma red

    def forward(self, x, t):
        return self.red(torch.cat([x, t], dim=1))



class PDE:
    def residuo(self, model, x, t):
        pass

class AllenCahn(PDE):
    def __init__(self, eps=1e-4, a=5.0): #parametros de la ecuacion
        self.eps, self.a = eps, a

    def residuo(self, model, x, t):
        u = model(x, t)
        u_t = grad(u, t)
        u_x = grad(u, x)
        u_xx = grad(u_x, x)
        return u_t - self.eps * u_xx + self.a * (u ** 3 - u)


# ======================================
class PINN_normal:
    def loss(self, residuo, t):
        return torch.mean(residuo ** 2)

    def update(self, residuo, t):
        pass


class RBA:
    def __init__(self, Num_colocacion, decaimiento=0.999, lr_pesos=0.001):
        self.gamma = decaimiento    
        self.lr = lr_pesos         
        self.peso_punto = torch.zeros(Num_colocacion, 1, device=donde)
      
    def loss(self, residuo, t):
        return torch.mean((self.peso_punto * residuo) ** 2)
        
    def update(self, residuo, t):
        r_abs = torch.abs(residuo)                                
        self.peso_punto = self.gamma * self.peso_punto + self.lr * r_abs / (r_abs.max() + 1e-12)
       

# ======================================


def load_data(cfg):
    mat = scipy.io.loadmat(cfg.data_path)
    solu_exact = np.real(mat['uu'])               
    t0 = mat['tt'].flatten()[:, None]  #saco columnas
    x0 = mat['x'].flatten()[:, None]
    cantidad_x, cantidad_t = len(x0), len(t0)

  
    X, T = np.meshgrid(x0, t0)        # armo puntos
    lista_puntos = np.hstack((X.flatten()[:, None], T.flatten()[:, None]))

    low_b, upper_b = lista_puntos.min(0), lista_puntos.max(0)


    initial_condi = np.hstack((X[0:1, :].T, T[0:1, :].T))
    exact_ic = solu_exact.T[0:1, :].T               

    izq_b = np.hstack((X[:,0:1], T[:,0:1]))
    der_b = np.hstack((X[:,-1:], T[:,-1:]))

    borde_azar = np.random.choice(cantidad_t, cfg.borde_puntos, replace=False)

    x_ic_bc = np.vstack([initial_condi, izq_b[borde_azar], der_b[borde_azar]])


    x_residuo = low_b + (upper_b - low_b) * qmc.LatinHypercube(d=2, seed=cfg.seed).random(cfg.coloca_puntos) 

    data = dict(
        x_u=numpy_a_pytorch(x_ic_bc[:, 0:1]), 
        t_u=numpy_a_pytorch(x_ic_bc[:, 1:2]),
        ic_u=numpy_a_pytorch(exact_ic),
        x_residuo=numpy_a_pytorch(x_residuo[:, 0:1], True), 
        t_residuo=numpy_a_pytorch(x_residuo[:, 1:2], True),
        borde_puntos=cfg.borde_puntos, 
        canti_x=cantidad_x,)
    
    eval_data = dict(
        l_puntos=lista_puntos, 
        exact=solu_exact, 
        canti_x=cantidad_x, 
        canti_t=cantidad_t)
    return data, eval_data



class PINN:
    def __init__(self, cfg, modelo, pde, metodo, data, eval_data):

        self.cfg, self.model, self.pde, self.meto = cfg, modelo, pde, metodo
        self.data, self.eval_data = data, eval_data

        self.opt = torch.optim.Adam(modelo.parameters(), lr=cfg.lr)
        self.sched = lr_scheduler.ExponentialLR(self.opt, gamma=cfg.lr_gamma)
        self.iter = 0

    def compute_loss(self):
        data, config = self.data, self.cfg

        residuo = self.pde.residuo(self.model, data['x_residuo'], data['t_residuo'])

        loss_r = self.meto.loss(residuo, data['t_residuo'])

        pred_u = self.model(data['x_u'], data['t_u'])

        canti_x = data['canti_x']
        N = data['borde_puntos']

        u_ic = pred_u[:canti_x]            
        u_izq = pred_u[canti_x:canti_x + N]     
        u_der = pred_u[canti_x + N:]       

        loss_ic = torch.mean((u_ic - data['ic_u']) ** 2)
        loss_bc = torch.mean((u_izq - u_der) ** 2)

        loss = loss_r + config.w_ic * loss_ic + config.w_bc * loss_bc
        return loss, residuo, (loss_r.item(), loss_ic.item(), loss_bc.item())

    def step(self):
        self.opt.zero_grad()
        loss, residuo, parts = self.compute_loss()
        loss.backward()
        self.opt.step()
        self.meto.update(residuo.detach(), self.data['t_residuo'])
        self.iter += 1
        return loss.item(), parts

    
    def evaluate(self):
        with torch.no_grad():
            self.model.eval()
            eval_data = self.eval_data

            x = numpy_a_pytorch(eval_data['l_puntos'][:, 0:1])
            t = numpy_a_pytorch(eval_data['l_puntos'][:, 1:2])
            u = self.model(x, t).cpu().numpy()
            self.model.train()

            U = u.reshape(eval_data['canti_t'], eval_data['canti_x']).T

            diff = (eval_data['exact'] - U).flatten()

            sol_exac = eval_data['exact'].flatten()

            #error
            l2 = np.linalg.norm(diff) / np.linalg.norm(sol_exac)
            linf = np.linalg.norm(diff, np.inf) / np.linalg.norm(sol_exac, np.inf)

            return U, l2, linf

    def train(self):
        self.model.train()

        for epoch in range(self.cfg.epochs):
            start = time.time()
            loss, (lres, lic, lbc) = self.step()
            final = time.time() - start

            if self.iter % self.cfg.epoch_imprime == 0:
                matriz, l2, linf = self.evaluate()
                print(f'Iter {self.iter}, Loss: {loss:.3e} (l_residuo: {lres:.2e}, l_ic: {lic:.2e}, l_bc: {lbc:.2e}), Rel_L2: {l2:.3e}, L_inf: {linf:.3e}, tiempo_ite: {final:.1e}')

            if (epoch + 1) % self.cfg.lr_step == 0:
                self.sched.step()



if __name__ == '__main__':
    cfg = Config()
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    data, eval_data = load_data(cfg)
    model = NN(cfg.layers).to(donde)

    pde = AllenCahn()
    metodo = RBA(cfg.coloca_puntos) 

    pinn = PINN(cfg, model, pde, metodo, data, eval_data)
    pinn.train()

    pred_u, l2, _ = pinn.evaluate()
    print('L2:', l2)

    plt.figure()
    plt.title('Abs Error u')
    plt.xlabel('t')
    plt.ylabel('x')
    plt.imshow(np.abs(eval_data['exact'] - pred_u), aspect='auto', cmap='rainbow')
    plt.colorbar()
    plt.show()