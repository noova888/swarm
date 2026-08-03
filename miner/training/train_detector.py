#!/usr/bin/env python3
"""Entrena un detector de pad (depth+state -> visibilidad + posición) y exporta a TorchScript
con el MISMO contrato que el model.pt del campeón:
    forward(depth, state, cam_pos, cam_tgt, fov, M) -> (out[1,11], M)
    out = [visibility, pad_world(3), cov(3), vel(3), 0]
El CNN regresa la posición del pad en FRAME CÁMARA (invariante a traslación); el forward la
convierte a mundo usando cam_pos+cam_tgt. cov fijo, vel=0 (degradación menor en plataformas móviles).

Uso: python train_detector.py --data 'miner/training/data/*.npz' --epochs 20 --out agent/model.pt
"""
from __future__ import annotations
import argparse, glob, numpy as np, torch, torch.nn as nn

class DepthStateNet(nn.Module):
    """CNN sobre depth (1x128x128) + MLP sobre state -> vis_logit(1) + pad_rel_cam(3)."""
    def __init__(self, state_dim=141):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, 5, 2, 2), nn.ReLU(),   # 64
            nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),  # 32
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),  # 16
            nn.Conv2d(64, 64, 3, 2, 1), nn.ReLU(),  # 8
            nn.AdaptiveAvgPool2d(4), nn.Flatten(),  # 64*16
        )
        self.smlp = nn.Sequential(nn.Linear(state_dim, 64), nn.ReLU())
        self.head = nn.Sequential(
            nn.Linear(64*16 + 64, 128), nn.ReLU(),
            nn.Linear(128, 4))  # [vis_logit, x, y, z]
    def forward(self, depth_chw, state):
        f = self.cnn(depth_chw)
        s = self.smlp(state)
        o = self.head(torch.cat([f, s], dim=1))
        return o[:, 0:1], o[:, 1:4]  # vis_logit, pad_rel_cam

class Detector(nn.Module):
    """Wrapper con el contrato del campeón. Convierte pad_rel_cam -> mundo y empaqueta 11-dim."""
    def __init__(self, net):
        super().__init__()
        self.net = net
    def forward(self, depth, state, cam_pos, cam_tgt, fov, M=None):
        d = torch.reshape(depth, [-1, 1, 128, 128])
        s = torch.reshape(state, [-1, 141])
        vis_logit, rel = self.net(d, s)
        vis = torch.sigmoid(vis_logit)
        # base de cámara desde cam_pos, cam_tgt (componentes explícitas, sin torch.cross)
        fwd = cam_tgt - cam_pos
        fwd = fwd / (torch.norm(fwd, dim=1, keepdim=True) + 1e-9)
        fx = fwd[:, 0:1]; fy = fwd[:, 1:2]; fz = fwd[:, 2:3]
        # right = fwd x [0,0,1] = [fy, -fx, 0]
        rx = fy; ry = -fx; rz = torch.zeros_like(fx)
        rn = torch.sqrt(rx*rx + ry*ry + rz*rz) + 1e-9
        rx = rx/rn; ry = ry/rn; rz = rz/rn
        # up = right x fwd
        ux = ry*fz - rz*fy; uy = rz*fx - rx*fz; uz = rx*fy - ry*fx
        un = torch.sqrt(ux*ux + uy*uy + uz*uz) + 1e-9
        ux = ux/un; uy = uy/un; uz = uz/un
        right = torch.cat([rx, ry, rz], dim=1)
        up = torch.cat([ux, uy, uz], dim=1)
        # rel = [xc(right), yc(up), zc(forward)] -> mundo
        pad_world = cam_pos + right * rel[:, 0:1] + up * rel[:, 1:2] + fwd * rel[:, 2:3]
        B = depth.shape[0]
        cov = torch.full((B, 3), 0.5)
        vel = torch.zeros((B, 3))
        zero = torch.zeros((B, 1))
        out = torch.cat([vis, pad_world, cov, vel, zero], dim=1)  # [B,11]
        Mret = torch.zeros(6, 31)
        return out, Mret

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="miner/training/data/*.npz")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="agent/model.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    files = sorted(glob.glob(a.data))
    assert files, f"sin datos en {a.data}"
    D, S, R, V = [], [], [], []
    for f in files:
        z = np.load(f)
        D.append(z["depth"]); S.append(z["state"]); R.append(z["pad_rel_cam"]); V.append(z["visible"])
    D = np.concatenate(D).transpose(0, 3, 1, 2)  # [N,1,128,128] float16 (RAM-eficiente)
    S = np.concatenate(S).astype(np.float32); R = np.concatenate(R).astype(np.float32)
    V = np.concatenate(V).astype(np.float32)
    print(f"dataset: {len(D)} frames, vis_rate={V.mean():.3f}, device={a.device}")
    N = len(D); idx = np.random.permutation(N); ntr = int(0.9 * N)
    tr, va = idx[:ntr], idx[ntr:]
    dev = torch.device(a.device)
    net = DepthStateNet(S.shape[1]).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    # pos_weight para desbalance de clases (pad visible ~6.6% -> peso ~14)
    pos = float(V[tr].sum()); neg = float(len(tr) - pos)
    pw = min(neg / max(pos, 1.0), 25.0)
    print(f"pos_weight={pw:.1f} (pos={int(pos)} neg={int(neg)})")
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=dev))
    def batches(ix):
        for i in range(0, len(ix), a.bs):
            b = ix[i:i+a.bs]
            yield (torch.from_numpy(D[b]).float().to(dev), torch.from_numpy(S[b]).to(dev),
                   torch.from_numpy(R[b]).to(dev), torch.from_numpy(V[b]).to(dev))
    for ep in range(a.epochs):
        net.train(); tl = 0; nb = 0
        for d, s, r, v in batches(np.random.permutation(tr)):
            vl, rel = net(d, s)
            loss_v = bce(vl[:, 0], v)
            mask = v > 0.5
            if mask.any():
                rr = r[mask]
                # ponderar por cercanía: errores cerca del pad pesan mucho más (clave para aterrizar)
                dist = torch.norm(rr, dim=1, keepdim=True)
                w = 1.0 / (dist + 1.0)
                loss_p = (w * (rel[mask] - rr) ** 2).mean()
            else:
                loss_p = torch.tensor(0.0, device=dev)
            loss = loss_v + 1.0 * loss_p   # peso alto + ponderado por cercanía
            opt.zero_grad(); loss.backward(); opt.step()
            tl += float(loss); nb += 1
        # val
        net.eval();
        with torch.no_grad():
            va = va[:4000]
            vd, vs, vr, vv = (torch.from_numpy(D[va]).float().to(dev), torch.from_numpy(S[va]).to(dev),
                              torch.from_numpy(R[va]).to(dev), torch.from_numpy(V[va]).to(dev))
            vl, rel = net(vd, vs)
            acc = float(((torch.sigmoid(vl[:,0])>0.5).float()==vv).float().mean())
            m = vv>0.5
            perr = float(torch.norm(rel[m]-vr[m],dim=1).mean()) if m.any() else -1
        print(f"ep{ep+1}/{a.epochs} loss={tl/max(nb,1):.3f} val_vis_acc={acc:.3f} val_pos_err={perr:.2f}m")
    # exportar SOLO la red (CNN+MLP -> vis_logit, pad_rel_cam). La conversión a mundo
    # la hace el agente en numpy. Esto evita el bug de save del wrapper en torch 2.10.
    net.eval().to("cpu")
    ts = torch.jit.script(net)
    torch.jit.save(ts, a.out)
    print(f"GUARDADO net TorchScript -> {a.out}")
    vl, rel = ts(torch.rand(1, 1, 128, 128), torch.zeros(1, 141))
    print("smoke net:", tuple(vl.shape), tuple(rel.shape))

if __name__ == "__main__":
    main()
