import torch, strategies as S
from strategies import HeightGP, serpentine
lo,hi=(0.68,-0.02),(0.92,0.22)
torch.manual_seed(0)
centers=[(0.72+0.16*torch.rand(1).item(), 0.02+0.16*torch.rand(1).item()) for _ in range(12)]
def run(name, budget=36):
    res=[]
    for cx,cy in centers:
        h=lambda x,y: 0.08 if abs(x-cx)<=0.04 and abs(y-cy)<=0.04 else 0.0
        gp=HeightGP(lo,hi); truth=((gp.cells[:,0]-cx).abs()<=0.04)&((gp.cells[:,1]-cy).abs()<=0.04)
        plan=serpentine((0.70,0.0),(0.90,0.20),0.04); here=(0.68,0.1); curve=[]; dist=0
        for k in range(budget):
            p=plan[k] if name=='serpentine' else gp.next_poke(here)[0]
            dist+=((p[0]-here[0])**2+(p[1]-here[1])**2)**.5
            gp.add(p[0],p[1],h(*p)); here=p; curve.append(gp.iou(truth))
        res.append((curve,dist))
    c=torch.tensor([r[0] for r in res]).mean(0); d=sum(r[1] for r in res)/len(res)
    return c,d
for ls,th in [(0.025,0.02),(0.02,0.04),(0.015,0.04),(0.012,0.04)]:
    S.LENGTH_SCALE,S.OBJ_HEIGHT=ls,th
    for name in ['serpentine','greedy']:
        c,d=run(name)
        print(f'ls={ls} th={th} {name:10s} IoU@12={c[11]:.2f} @20={c[19]:.2f} @28={c[27]:.2f} @36={c[35]:.2f} travel={d:.2f} m')
