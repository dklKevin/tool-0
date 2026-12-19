import os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); REPO=os.path.abspath(os.path.join(HERE,'..','..'))
sys.path.insert(0,HERE)
import sys, time, numpy as np
from sdfkit import *
from PIL import Image
V=lambda *a: np.array(a,float)
HC=V(0,1.56,0.0)                       # head centre; everything in the head is given relative to it
H=lambda x,y,z: HC+V(x,y,z)
SKIN=(0.94,0.72,0.60); WARM=(0.92,0.60,0.52); SHADE=(0.80,0.56,0.47); LIP=(0.78,0.42,0.40); HAIR=(0.36,0.20,0.11)
EYE=H(0.037,0.006,0.066); ER=0.030; GAZE=V(0,0,1.0)
def absx(p): return np.column_stack([np.abs(p[:,0]),p[:,1],p[:,2]])
def lid_upper(p):
    q=absx(p); d1=np.linalg.norm(q-EYE,axis=1)-(ER+0.0035); d2=(EYE[1]+0.0085)-q[:,1]+0.12*(q[:,0]-EYE[0]); return np.maximum(d1,d2)
def lid_lower(p):
    q=absx(p); d1=np.linalg.norm(q-EYE,axis=1)-(ER+0.003); d2=q[:,1]-(EYE[1]-0.0135)-0.10*(q[:,0]-EYE[0]); return np.maximum(d1,d2)
MOUTH=[H(-0.036,-0.079,0.088),H(-0.018,-0.084,0.101),H(0,-0.085,0.106),H(0.018,-0.084,0.101),H(0.036,-0.079,0.088)]
UPLIP=[H(-0.03,-0.078,0.090),H(0,-0.0775,0.1055),H(0.03,-0.078,0.090)]
LOLIP=[H(-0.025,-0.091,0.090),H(0,-0.0935,0.102),H(0.025,-0.091,0.090)]
shoulder=V(0.19,1.30,-0.005); elbow=V(0.36,1.09,-0.02); fmid=V(0.415,1.02,-0.008); wrist=V(0.50,0.89,0.02)
d=(wrist-elbow); d/=np.linalg.norm(d); Rh=rot_from(d,(0,1,0)); w=Rh[:,1]; n=Rh[:,2]
hip=V(0.09,0.90,0.0); knee=V(0.10,0.50,0.015); ankle=V(0.10,0.10,-0.005)
fingers=[]
for off,sp,L in ((-0.03,-0.16,0.075),(-0.01,-0.05,0.085),(0.011,0.05,0.08),(0.031,0.17,0.065)):
    b=wrist+d*0.095+w*off; m=b+(d*np.cos(sp)+w*np.sin(sp))*L*0.55-n*0.004; t=m+(d*np.cos(sp)+w*np.sin(sp))*L*0.45-n*0.014
    fingers.append(Prim('chain',([b,m,t],[0.0115,0.0105,0.0085]),k=0.008,mirror=True))
tb=wrist+d*0.035-w*0.04; tm=tb+(d*0.6-w*0.8)/np.linalg.norm(d*0.6-w*0.8)*0.04; tt=tm+(d*0.85-w*0.5)/np.linalg.norm(d*0.85-w*0.5)*0.035
skin=[
 # torso
 Prim('ell',((0,1.20,0.0),(0.165,0.15,0.115)),k=0),
 Prim('ell',((0,1.03,0.005),(0.13,0.12,0.10)),k=0.06),
 Prim('ell',((0,0.92,0.0),(0.15,0.10,0.11)),k=0.06),
 Prim('cone',((0,1.32,0.0),(0.17,1.31,-0.005),0.045,0.05),k=0.04,mirror=True),
 Prim('cone',((0,1.34,-0.012),(0,1.47,0.0),0.05,0.045),k=0.035),
 Prim('sphere',(shoulder,0.062),k=0.04,mirror=True),
 Prim('cone',(shoulder,elbow,0.05,0.04),k=0.03,mirror=True),
 Prim('ell',((0.27,1.20,-0.005),(0.07,0.046,0.046),rot_from(elbow-shoulder,(0,0,1))),k=0.03,mirror=True),
 Prim('cone',(elbow,fmid,0.04,0.045),k=0.02,mirror=True),
 Prim('cone',(fmid,wrist,0.045,0.029),k=0.02,mirror=True),
 Prim('ell',(wrist+d*0.05,(0.052,0.043,0.017),Rh),k=0.015,mirror=True),
 *fingers,
 Prim('chain',([tb,tm,tt],[0.014,0.012,0.0095]),k=0.01,mirror=True),
 Prim('cone',(hip,knee,0.092,0.058),k=0.04,mirror=True),
 Prim('cone',(knee,ankle,0.055,0.04),k=0.03,mirror=True),
 Prim('ell',((0.10,0.36,-0.02),(0.05,0.10,0.055)),k=0.03,mirror=True),
 # head
 Prim('ell',(H(0,0.03,-0.015),(0.092,0.105,0.108)),k=0.03),
 Prim('ell',(H(0,-0.045,0.02),(0.078,0.085,0.085)),k=0.04),
 Prim('sphere',(H(0.058,-0.078,-0.005),0.028),k=0.03,mirror=True),
 Prim('ell',(H(0,-0.118,0.058),(0.034,0.024,0.026)),k=0.03),
 Prim('ell',(H(0.058,-0.02,0.06),(0.03,0.022,0.024)),k=0.03,mirror=True,col=WARM),
 Prim('cone',(H(0.012,0.034,0.096),H(0.07,0.03,0.07),0.014,0.012),k=0.02,mirror=True),
 Prim('ell',(H(0.037,0.008,0.089),(0.026,0.019,0.02)),k=0.014,mirror=True,op='sub',col=SHADE),
 Prim('cone',(H(0,0.02,0.097),H(0,-0.034,0.122),0.011,0.013),k=0.015),
 Prim('sphere',(H(0,-0.04,0.126),0.0175),k=0.012,col=WARM),
 Prim('sphere',(H(0.016,-0.046,0.111),0.0115),k=0.008,mirror=True,col=WARM),
 Prim('sphere',(H(0.0085,-0.0565,0.118),0.0048),k=0.004,mirror=True,op='sub',col=(0.45,0.25,0.22)),
 Prim('chain',(UPLIP,0.0075),k=0.01,col=LIP),
 Prim('chain',(LOLIP,0.0085),k=0.01,col=LIP),
 Prim('chain',(MOUTH,0.0032),k=0.003,op='sub',col=(0.35,0.12,0.12)),
 Prim('ell',(H(0.094,-0.004,-0.012),(0.011,0.031,0.02),rot_from((1,0.1,-0.35),(0,1,0))),k=0.008,mirror=True,col=WARM),
 Prim('ell',(H(0.101,-0.002,-0.008),(0.006,0.02,0.012),rot_from((1,0.1,-0.35),(0,1,0))),k=0.005,mirror=True,op='sub',col=SHADE),
 Prim('fn',(lid_upper,),k=0.005),
 Prim('fn',(lid_lower,),k=0.005),
]
def paint_eye(p,c):
    q=absx(p); v=q-EYE; g=GAZE/np.linalg.norm(GAZE); along=v@g; rho=np.linalg.norm(v-np.outer(along,g),axis=1); front=along>0
    iris=np.clip((0.0128-rho)/0.001,0,1)*front; ring=np.clip((rho-0.0095)/0.003,0,1)
    icol=np.array((0.20,0.52,0.60))*(1-0.5*ring[:,None]); c=c*(1-iris[:,None])+icol*iris[:,None]
    pup=np.clip((0.0055-rho)/0.0008,0,1)*front; c=c*(1-pup[:,None])+np.array((0.03,0.03,0.04))*pup[:,None]
    hl=np.linalg.norm(p-np.column_stack([np.sign(p[:,0])*EYE[0]-0.0055,np.full(len(p),EYE[1]+0.006),np.full(len(p),EYE[2]+ER)]),axis=1)
    h=np.clip((0.0045-hl)/0.0008,0,1)[:,None]; c=c*(1-h)+h
    # soft shadow under the upper lid
    s=np.clip((q[:,1]-(EYE[1]+0.002))/0.01,0,1)[:,None]*0.35; c=c*(1-s)
    return c.astype(F)
def hairline(p): return -((p[:,1]-HC[1])-0.8*(p[:,2]-HC[2])-0.004)
hair=[Prim('ell',(H(0,0.035,-0.022),(0.099,0.109,0.116)),k=0),Prim('fn',(hairline,),k=0.008,op='and'),
      Prim('cone',(H(0.0,0.085,0.07),H(0.012,0.145,0.088),0.036,0.013),k=0.02),
      Prim('cone',(H(-0.045,0.08,0.06),H(-0.062,0.128,0.082),0.031,0.011),k=0.02),
      Prim('cone',(H(0.046,0.08,0.06),H(0.07,0.122,0.07),0.031,0.011),k=0.02),
      Prim('cone',(H(0,0.12,0.0),H(0.0,0.15,-0.06),0.046,0.03),k=0.03),
      Prim('cone',(H(0.075,0.045,-0.02),H(0.085,0.0,-0.06),0.028,0.012),k=0.02,mirror=True)]
def tunic_region(p):
    q=absx(p).astype(F); a=d_box(q,(0,1.075,0),(0.19,0.295,0.3),0.02); b=d_cone(q,shoulder,shoulder+(elbow-shoulder)*0.55,0.09,0.075); return np.minimum(a,b)
def strap_region(p):
    nrm=V(0.62,0.78,0.0); nrm/=np.linalg.norm(nrm); s=np.abs((p-V(0,1.13,0))@nrm)-0.022; return np.maximum(s,d_box(p,(0,1.13,0),(0.2,0.26,0.3),0.01))
groups=[
 Group('skin',skin,SKIN),
 Group('eyes',[Prim('sphere',(EYE,ER),k=0,mirror=True)],(0.96,0.95,0.93),paint=paint_eye),
 Group('brows',[Prim('chain',([H(0.012,0.043,0.1005),H(0.04,0.052,0.094),H(0.068,0.046,0.077)],[0.0062,0.0058,0.0035]),k=0,mirror=True)],(0.26,0.14,0.08)),
 Group('hair',hair,HAIR),
 Group('trousers',[],(0.42,0.30,0.20),shell=('skin',0.007,lambda p: d_box(p,(0,0.62,0),(0.22,0.33,0.3),0.015))),
 Group('tunic',[Prim('cone',((0,0.90,0.0),(0,0.78,0.0),0.175,0.205),k=0.03),Prim('fn',(lambda p: -(p[:,1]-0.775),),k=0.004,op='and'),
                Prim('box',((0,1.33,0.1),(0.035,0.06,0.08),0.01,None),k=0.01,op='sub')],(0.30,0.52,0.28),shell=('skin',0.012,tunic_region)),
 Group('belt',[Prim('box',((0,0.925,0.132),(0.034,0.032,0.012),0.006),k=0.004,col=(0.90,0.76,0.32))],(0.45,0.29,0.16),shell=('skin',0.021,lambda p: d_box(p,(0,0.925,0),(0.25,0.026,0.3),0.008))),
 Group('strap',[],(0.40,0.25,0.14),shell=('skin',0.019,strap_region)),
 Group('pauldron',[Prim('ell',((0.205,1.325,-0.005),(0.095,0.07,0.095)),k=0),Prim('ell',((0.205,1.315,-0.005),(0.083,0.058,0.083)),k=0.003,op='sub'),
                   Prim('fn',(lambda p: -(p[:,1]-1.30)-0.35*(p[:,0]-0.2),),k=0.003,op='and'),
                   Prim('fn',(lambda p: np.abs(np.linalg.norm((p-np.array([0.205,1.325,-0.005],F))/np.array([0.095,0.07,0.095],F),axis=1)-1.0)*0.07-0.004 + np.maximum(np.abs(-(p[:,1]-1.30)-0.35*(p[:,0]-0.2)+0.006)-0.006,0),),k=0.002)],(0.62,0.65,0.70)),
 Group('boots',[Prim('ell',((0.10,0.047,0.05),(0.056,0.05,0.125)),k=0,mirror=True),Prim('cone',((0.10,0.07,0.0),(0.10,0.30,0.0),0.05,0.064),k=0.025,mirror=True),
               Prim('cone',((0.10,0.285,0.0),(0.10,0.315,0.0),0.072,0.072),k=0.006,mirror=True),Prim('fn',(lambda p: -p[:,1],),k=0.004,op='and')],(0.33,0.21,0.13)),
]
scene=Scene(groups)
if __name__=='__main__':
    t=time.time(); v,f,vol=mesh(scene,(-0.66,-0.012,-0.22),(0.66,1.74,0.24),0.004); print('grid',vol.shape,'mesh',len(v),len(f),round(time.time()-t,1),'s')
    np.savez('pass1_full.npz',v=v,f=f)
    Image.fromarray((render_scene(scene,v,f,[(25,8),(90,5),(205,8)],W=520,H=820)*255).astype('u1')).save('pass1_full.png')
    Image.fromarray((render_scene(scene,v,f,[(0,2),(35,4),(88,2)],W=560,H=640,crop=(1.40,1.73))*255).astype('u1')).save('pass1_head.png')
