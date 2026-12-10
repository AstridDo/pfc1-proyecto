import time
from dataclasses import dataclass, field

import numpy as np
import scipy.io
import torch
import matplotlib.pyplot as plt
from torch.optim import lr_scheduler

donde = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


@dataclass
class Config:
    data_path: str = './AC.mat'
    seed: int = 1234
    M_fourier: int = 10  # cantidad de cos y sen
    periodo_x: float = 2.0  # periodo en x (-1 a 1)
    layers: list = field(default_factory=lambda: [2 * 10 + 2] + [128] * 4 + [1])  # arqui
    cantidad_t_malla: int = 100  # malla de colocacion en t
    cantidad_x_malla: int = 256  # malla de colocacion en x
    lr: float = 1e-3
    epochs: int = 300000
    lr_step: int = 5000  # decaimiento suave: gamma ** (1/lr_step) por iteracion
    lr_gamma: float = 0.9
    epoch_imprime: int = 1000
    w_ic: float = 100.0
    epsilon: float = 100.0  # parametro causal


def grad(u, x):  # para derivar
    return torch.autograd.grad(
        u, x,
        grad_outputs=torch.ones_like(u),
        create_graph=True,  # para u_xx
    )[0]


def numpy_a_pytorch(a, con_grad=False):
    return torch.tensor(a, dtype=torch.float32,
                        device=donde).requires_grad_(con_grad)  # por si se deriva


class NN(torch.nn.Module):
    def __init__(self, layers, M_fourier, periodo_x):
        super().__init__()
        self.M_fourier, self.periodo_x = M_fourier, periodo_x
        capas = []
        for i in range(len(layers) - 2):
            lin = torch.nn.Linear(layers[i], layers[i + 1])
            torch.nn.init.xavier_normal_(lin.weight)
            torch.nn.init.zeros_(lin.bias)
            capas += [lin, torch.nn.Tanh()]  # capa + tanh

        lin = torch.nn.Linear(layers[-2], layers[-1])
        torch.nn.init.xavier_normal_(lin.weight)
        torch.nn.init.zeros_(lin.bias)
        capas.append(lin)
        self.red = torch.nn.Sequential(*capas)  # arma red

    def codifica(self, x, t):  # fourier en x 
        w = 2.0 * np.pi / self.periodo_x
        k = torch.arange(1, self.M_fourier + 1, dtype=x.dtype, device=x.device)[None, :]
        arg = k * w * x
        return torch.cat([t, torch.ones_like(x), torch.cos(arg), torch.sin(arg)], dim=1)

    def forward(self, x, t):
        return self.red(self.codifica(x, t))


class PDE:
    def residuo(self, model, x, t):
        pass

class AllenCahn(PDE):
    def __init__(self, eps=1e-4, a=5.0):  # parametros de la ecuacion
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


class Causal:
    def __init__(self, cantidad_t, epsilon):
        self.cantidad_t = cantidad_t
        self.epsilon = epsilon
        self.peso_tiempo = torch.ones(cantidad_t, device=donde)  # un peso por tiempo
        self.M = torch.triu(torch.ones(cantidad_t, cantidad_t, device=donde), diagonal=1).T

    def loss(self, residuo, t):
        loss_por_tiempo = torch.mean(residuo.reshape(self.cantidad_t, -1) ** 2, dim=1)  # un loss por tiempo
        return torch.mean(self.peso_tiempo * loss_por_tiempo)

    def update(self, residuo, t):
        loss_por_tiempo = torch.mean(residuo.reshape(self.cantidad_t, -1) ** 2, dim=1)
        self.peso_tiempo = torch.exp(-self.epsilon * (self.M @ loss_por_tiempo))


# ======================================



def load_data(cfg):
    mat = scipy.io.loadmat(cfg.data_path)
    solu_exact = np.real(mat['uu'])
    t0 = mat['tt'].flatten()[:, None]  # saco columnas
    x0 = mat['x'].flatten()[:, None]
    cantidad_x, cantidad_t = len(x0), len(t0)

    # malla uniforme de colocacion (t en filas, x en columnas)
    t_malla = np.linspace(t0.min(), t0.max(), cfg.cantidad_t_malla)
    x_malla = np.linspace(x0.min(), x0.max(), cfg.cantidad_x_malla)
    T, X = np.meshgrid(t_malla, x_malla, indexing='ij')

    # puntos de evaluacion
    X_eval, T_eval = np.meshgrid(x0.flatten(), t0.flatten(), indexing='ij')
    lista_puntos = np.hstack((X_eval.flatten()[:, None], T_eval.flatten()[:, None]))

    data = dict(
        x_u=numpy_a_pytorch(x0),  # condicion inicial
        t_u=numpy_a_pytorch(np.zeros_like(x0)),
        ic_u=numpy_a_pytorch(solu_exact[:, 0:1]),
        x_residuo=numpy_a_pytorch(X.flatten()[:, None], True),
        t_residuo=numpy_a_pytorch(T.flatten()[:, None], True),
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
        self.sched = lr_scheduler.ExponentialLR(self.opt, gamma=cfg.lr_gamma ** (1.0 / cfg.lr_step))
        self.iter = 0

    def compute_loss(self):
        data, config = self.data, self.cfg

        residuo = self.pde.residuo(self.model, data['x_residuo'], data['t_residuo'])

        loss_r = self.meto.loss(residuo, data['t_residuo'])

        pred_u = self.model(data['x_u'], data['t_u'])
        loss_ic = torch.mean((pred_u - data['ic_u']) ** 2)

        loss = loss_r + config.w_ic * loss_ic
        loss_r_plano = torch.mean(residuo ** 2)  # residuo sin pesos, para comparar
        return loss, residuo, (loss_r_plano.item(), loss_ic.item())

    def step(self):
        self.opt.zero_grad()
        loss, residuo, parts = self.compute_loss()
        loss.backward()
        self.opt.step()
        self.sched.step()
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

            U = u.reshape(eval_data['canti_x'], eval_data['canti_t'])

            diff = (eval_data['exact'] - U).flatten()

            sol_exac = eval_data['exact'].flatten()

            # error
            l2 = np.linalg.norm(diff) / np.linalg.norm(sol_exac)
            linf = np.linalg.norm(diff, np.inf) / np.linalg.norm(sol_exac, np.inf)

            return U, l2, linf

    def train(self):
        self.model.train()

        for epoch in range(self.cfg.epochs):
            start = time.time()
            loss, (lres, lic) = self.step()
            final = time.time() - start

            if self.iter % self.cfg.epoch_imprime == 0:
                matriz, l2, linf = self.evaluate()
                print(f'Iter {self.iter}, Loss: {loss:.3e} (l_residuo: {lres:.2e}, l_ic: {lic:.2e}), Rel_L2: {l2:.3e}, L_inf: {linf:.3e}, tiempo_ite: {final:.1e}')


if __name__ == '__main__':
    cfg = Config()
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    data, eval_data = load_data(cfg)
    model = NN(cfg.layers, cfg.M_fourier, cfg.periodo_x).to(donde)

    pde = AllenCahn()
    metodo = Causal(cfg.cantidad_t_malla, cfg.epsilon)
    # metodo = PINN_normal()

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