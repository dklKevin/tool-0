import os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); REPO=os.path.abspath(os.path.join(HERE,'..','..'))
sys.path.insert(0,HERE)
import sys, numpy as np; from sdfkit import *; import human3 as Hm; from PIL import Image, ImageDraw
V=lambda *a: np.array(a,float)
def plate_region(p):
    a=d_box(p,(0,1.165,0.06),(0.135,0.135,0.12),0.012)                       # front plate outline
    notch=-(np.abs(p[:,0])*0.9+(p[:,1]-1.30)) ; return np.maximum(a, -notch-0.02)  # V at the collar
def rim(p):   # a raised border: the plate outline, thickened
    a=np.abs(d_box(p,(0,1.165,0.06),(0.135,0.135,0.12),0.012))-0.007; return a
skin=Hm.scene.groups['skin']
plate=Group('plate',[Prim('fn',(lambda p: np.maximum(rim(p), skin.eval(p,False,Hm.scene)[0]-0.030),),k=0.0015,col=(0.80,0.66,0.30)),
                     *[Prim('sphere',((x,y,0.0),0.0),k=0) for x,y in ()]],(0.60,0.63,0.68),shell=('skin',0.022,plate_region))
rivets=Group('rivets',[Prim('sphere',((sx*0.105,y,z),0.007),k=0) for sx in (-1,1) for y,z in ((1.26,0.118),(1.17,0.128),(1.08,0.118))],(0.85,0.72,0.35))
ridge=Group('ridge',[Prim('fn',(lambda p: np.maximum(np.abs(p[:,0])-0.006+np.maximum(p[:,2]*0,0), np.maximum(skin.eval(p,False,Hm.scene)[0]-0.031, np.maximum(1.05-p[:,1],p[:,1]-1.27))),),k=0)],(0.60,0.63,0.68))
gs=[Hm.scene.groups[n] for n in Hm.scene.order if n not in('strap',)]+[plate,rivets,ridge]
scene=Scene(gs)
for h in (0.004,0.002):
    v,f,vol=mesh(scene,(-0.26,0.98,-0.16),(0.26,1.42,0.2),h); print('h',h,'tris',len(f))
    im=render_scene(scene,v,f,[(20,6),(60,6)],W=560,H=520); Image.fromarray((im*255).astype('u1')).save(f'hard_{int(h*1000)}mm.png')
