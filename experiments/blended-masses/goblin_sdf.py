import os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); REPO=os.path.abspath(os.path.join(HERE,'..','..'))
sys.path.insert(0,HERE)
import sys, time, numpy as np
from sdfkit import *
from PIL import Image
V=lambda *a: np.array(a,float)
SKIN=(0.47,0.63,0.30); WARM=(0.58,0.58,0.30); DARKSKIN=(0.33,0.47,0.22)
shoulder=V(0.15,0.755,-0.01); elbow=V(0.30,0.61,-0.01); wrist=V(0.45,0.47,0.02)
d=(wrist-elbow); d/=np.linalg.norm(d); Rh=rot_from(d,(0,1,0)); w=Rh[:,1]; n=Rh[:,2]
hip=V(0.085,0.44,0.0); knee=V(0.09,0.25,0.02); ankle=V(0.09,0.07,0.0)
EYE=V(0.065,0.975,0.098); ER=0.04
def lid_upper(p):
    q=np.column_stack([np.abs(p[:,0]),p[:,1],p[:,2]])
    d1=np.linalg.norm(q-EYE,axis=1)-(ER+0.0045); d2=(EYE[1]+0.013)-q[:,1]-0.30*(q[:,0]-EYE[0]); return np.maximum(d1,d2)
def lid_lower(p):
    q=np.column_stack([np.abs(p[:,0]),p[:,1],p[:,2]])
    d1=np.linalg.norm(q-EYE,axis=1)-(ER+0.004); d2=q[:,1]-(EYE[1]-0.024); return np.maximum(d1,d2)
MOUTH=[(-0.085,0.906,0.110),(-0.05,0.886,0.131),(0,0.879,0.139),(0.05,0.886,0.131),(0.085,0.906,0.110)]
fingers=[]
for off,sp in ((-0.03,-0.30),(0.0,0.0),(0.03,0.30)):
    b=wrist+d*0.082+w*off; t=b+(d*np.cos(sp)+w*np.sin(sp))*0.078-n*0.012
    fingers.append(Prim('cone',(b,t,0.017,0.013),k=0.012,mirror=True))
tb=wrist+d*0.03+w*0.036; tt=tb+(d*0.55+w*0.85)/np.linalg.norm(d*0.55+w*0.85)*0.062
skin=[
 Prim('ell',((0,0.43,0),(0.135,0.085,0.105)),k=0),
 Prim('ell',((0,0.555,0.012),(0.158,0.145,0.135)),k=0.06),
 Prim('ell',((0,0.70,-0.005),(0.15,0.10,0.105)),k=0.06),
 Prim('cone',((0,0.74,-0.005),(0,0.87,0.0),0.058,0.05),k=0.03),
 Prim('sphere',(shoulder,0.058),k=0.04,mirror=True),
 Prim('cone',(shoulder,elbow,0.048,0.038),k=0.03,mirror=True),
 Prim('cone',(elbow,V(0.36,0.555,0.0),0.038,0.046),k=0.02,mirror=True),
 Prim('cone',(V(0.36,0.555,0.0),wrist,0.046,0.028),k=0.02,mirror=True),
 Prim('ell',(wrist+d*0.045,(0.05,0.042,0.02),Rh),k=0.015,mirror=True),
 *fingers,
 Prim('cone',(tb,tt,0.018,0.013),k=0.012,mirror=True),
 Prim('cone',(hip,knee,0.088,0.058),k=0.04,mirror=True),
 Prim('cone',(knee,ankle,0.056,0.04),k=0.03,mirror=True),
 Prim('sphere',((0.09,0.19,-0.012),0.055),k=0.03,mirror=True),
 # head
 Prim('ell',((0,0.99,-0.005),(0.15,0.13,0.145)),k=0.03),
 Prim('ell',((0,0.905,0.035),(0.12,0.075,0.11)),k=0.05),
 Prim('sphere',((0.08,0.925,0.07),0.05),k=0.04,mirror=True,col=WARM),
 Prim('sphere',((0,0.862,0.095),0.035),k=0.03),
 Prim('cone',((0.025,1.018,0.122),(0.105,1.012,0.085),0.02,0.016),k=0.025,mirror=True),
 Prim('cone',((0,0.985,0.13),(0,0.935,0.195),0.016,0.03),k=0.02,col=WARM),
 Prim('sphere',((0.024,0.928,0.17),0.018),k=0.012,mirror=True,col=WARM),
 Prim('ell',((0.225,1.035,-0.03),(0.12,0.052,0.014),rot_from((0.8,0.35,-0.25))),k=0.025,mirror=True,col=WARM),
 Prim('ell',((0.235,1.04,-0.02),(0.09,0.03,0.012),rot_from((0.8,0.35,-0.25))),k=0.01,mirror=True,op='sub',col=DARKSKIN),
 Prim('sphere',((0.065,0.975,0.112),0.042),k=0.02,mirror=True,op='sub',col=DARKSKIN),
 Prim('fn',(lid_upper,),k=0.006),
 Prim('fn',(lid_lower,),k=0.006),
 Prim('chain',(MOUTH,0.008),k=0.006,op='sub'),
]
def paint_skin(p,c):
    dm=d_chain(p,MOUTH,0.0); m=np.clip((0.0088-dm)/0.002,0,1)[:,None]; c=c*(1-m)+np.array((0.25,0.07,0.08),F)*m
    q=np.column_stack([np.abs(p[:,0]),p[:,1],p[:,2]]).astype(F)
    db=d_cone(q,(0.022,1.036,0.118),(0.105,1.03,0.08),0.0,0.0); m=np.clip((0.011-db)/0.003,0,1)[:,None]*(q[:,2:3]>0.05); c=c*(1-m)+np.array((0.16,0.20,0.10),F)*m
    return c
def paint_eye(p,c):
    q=np.column_stack([np.abs(p[:,0]),p[:,1],p[:,2]]); v=q-EYE; g=np.array([0.10,-0.02,1.0]); g/=np.linalg.norm(g)
    along=v@g; rho=np.linalg.norm(v-np.outer(along,g),axis=1); front=along>0
    iris=np.clip((0.022-rho)/0.0015,0,1)*front; ring=np.clip((rho-0.017)/0.004,0,1)
    icol=np.array((0.93,0.66,0.10))*(1-0.45*ring[:,None]); c=c*(1-iris[:,None])+icol*iris[:,None]
    pup=np.clip((0.0095-rho)/0.0012,0,1)*front; c=c*(1-pup[:,None])+np.array((0.03,0.03,0.04))*pup[:,None]
    hl=np.linalg.norm(p-(np.column_stack([np.sign(p[:,0])*EYE[0]-0.009,np.full(len(p),EYE[1]+0.011),np.full(len(p),EYE[2]+ER)])),axis=1)
    h=np.clip((0.0075-hl)/0.0012,0,1)[:,None]; c=c*(1-h)+h
    return c.astype(F)
torso_box=lambda p: d_box(p,(0,0.655,0),(0.168,0.135,0.3),0.02)
vest_open=Prim('box',((0,0.70,0.14),(0.024,0.12,0.09),0.01),k=0.006,op='sub')
groups=[
 Group('skin',skin,SKIN,paint=paint_skin),
 Group('eyes',[Prim('sphere',(EYE,ER),k=0,mirror=True)],(0.95,0.93,0.82),paint=paint_eye),
 Group('tusk',[Prim('cone',((0.05,0.888,0.123),(0.057,0.932,0.131),0.011,0.003),k=0,mirror=True)],(0.93,0.90,0.78)),
 Group('trousers',[],(0.30,0.26,0.21),shell=('skin',0.008,lambda p: d_box(p,(0,0.31,0),(0.2,0.20,0.3),0.015))),
 Group('vest',[vest_open],(0.50,0.22,0.17),shell=('skin',0.010,torso_box)),
 Group('belt',[Prim('box',((0,0.50,0.155),(0.032,0.03,0.012),0.006),k=0.004,col=(0.95,0.80,0.30))],(0.78,0.62,0.16),shell=('skin',0.015,lambda p: d_box(p,(0,0.50,0),(0.2,0.022,0.3),0.008))),
 Group('boots',[Prim('ell',((0.09,0.04,0.045),(0.062,0.046,0.112)),k=0,mirror=True),Prim('cone',((0.09,0.05,0.0),(0.09,0.135,0.0),0.052,0.06),k=0.02,mirror=True),
               Prim('fn',(lambda p: -p[:,1],),k=0.004,op='and')],(0.29,0.19,0.13)),
 Group('hair',[Prim('cone',((0,1.10,0.04),(0.0,1.195,0.0),0.036,0.008),k=0),Prim('cone',((-0.045,1.10,0.0),(-0.08,1.172,-0.035),0.03,0.006),k=0.02),
              Prim('cone',((0.05,1.098,-0.02),(0.095,1.165,-0.06),0.03,0.006),k=0.02)],(0.15,0.14,0.13)),
]
scene=Scene(groups)
if __name__=='__main__':
    t=time.time(); v,f,vol=mesh(scene,(-0.62,-0.012,-0.24),(0.62,1.22,0.25),0.004); print('grid',vol.shape,'mesh',len(v),len(f),round(time.time()-t,1),'s')
    np.savez('goblin_mesh.npz',v=v,f=f)
    t=time.time(); im=render_scene(scene,v,f,[(25,8),(90,5),(205,8)]); Image.fromarray((im*255).astype('u1')).save('goblin_sdf.png'); print('render',round(time.time()-t,1))
    im=render_scene(scene,v,f,[(18,4),(72,4)],crop=(0.83,1.22)); Image.fromarray((im*255).astype('u1')).save('goblin_sdf_head.png')
