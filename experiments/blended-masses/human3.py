import os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); REPO=os.path.abspath(os.path.join(HERE,'..','..'))
sys.path.insert(0,HERE)
import sys, time, numpy as np
from sdfkit import *
from PIL import Image
V=lambda *a: np.array(a,float)
HC=V(0,1.56,0.0); XF=((0,1.43,0.0),1.16)      # the head is modelled at life size, then scaled up from the neck
H=lambda x,y,z: HC+V(x,y,z)
SKIN=(0.93,0.71,0.59); WARM=(0.92,0.65,0.55); SHADE=(0.80,0.56,0.47); LIP=(0.80,0.50,0.46); HAIR=(0.36,0.20,0.11)
EYE=H(0.036,0.004,0.064); ER=0.0315; GAZE=V(0,0,1.0)
def absx(p): return np.column_stack([np.abs(p[:,0]),p[:,1],p[:,2]])
def lid_upper(p):
    q=absx(p); d1=np.linalg.norm(q-EYE,axis=1)-(ER+0.0032); d2=(EYE[1]+0.0105)-q[:,1]+0.10*(q[:,0]-EYE[0]); return np.maximum(d1,d2)
def lid_lower(p):
    q=absx(p); d1=np.linalg.norm(q-EYE,axis=1)-(ER+0.0028); d2=q[:,1]-(EYE[1]-0.0145)-0.12*(q[:,0]-EYE[0]); return np.maximum(d1,d2)
MOUTH=[H(-0.029,-0.0775,0.089),H(-0.015,-0.0815,0.099),H(0,-0.0825,0.1025),H(0.015,-0.0815,0.099),H(0.029,-0.0775,0.089)]
UPLIP=[H(-0.022,-0.0775,0.089),H(0,-0.0765,0.1005),H(0.022,-0.0775,0.089)]
LOLIP=[H(-0.019,-0.0875,0.089),H(0,-0.0895,0.098),H(0.019,-0.0875,0.089)]
hp=dict(xf=XF)
head=[
 Prim('ell',(H(0,0.03,-0.015),(0.098,0.102,0.108)),k=0.03,**hp),
 Prim('ell',(H(0,-0.04,0.02),(0.073,0.08,0.085)),k=0.04,**hp),
 Prim('cone',(H(0.02,-0.108,0.058),H(0.058,-0.072,0.0),0.019,0.021),k=0.03,mirror=True,**hp),
  Prim('ell',(H(0,-0.108,0.067),(0.031,0.023,0.025)),k=0.03,**hp),
 Prim('ell',(H(0.056,-0.022,0.058),(0.026,0.02,0.022)),k=0.03,mirror=True,col=WARM,**hp),
 Prim('cone',(H(0.012,0.034,0.095),H(0.07,0.03,0.07),0.014,0.012),k=0.02,mirror=True,**hp),
 Prim('ell',(H(0.0365,0.006,0.088),(0.0275,0.0205,0.02)),k=0.014,mirror=True,op='sub',col=SHADE,**hp),
 Prim('cone',(H(0,0.02,0.096),H(0,-0.032,0.118),0.0105,0.012),k=0.015,**hp),
 Prim('sphere',(H(0,-0.037,0.121),0.0145),k=0.012,col=WARM,**hp),
 Prim('sphere',(H(0.0135,-0.043,0.109),0.0095),k=0.008,mirror=True,col=WARM,**hp),
 Prim('sphere',(H(0.0075,-0.052,0.114),0.004),k=0.004,mirror=True,op='sub',col=(0.55,0.33,0.28),**hp),
 Prim('chain',(UPLIP,0.0055),k=0.009,col=LIP,**hp),
 Prim('chain',(LOLIP,0.0065),k=0.009,col=LIP,**hp),
 Prim('chain',(MOUTH,0.0026),k=0.003,op='sub',col=(0.40,0.16,0.15),**hp),
 Prim('ell',(H(0.098,-0.004,-0.012),(0.011,0.03,0.019),rot_from((1,0.1,-0.35),(0,1,0))),k=0.008,mirror=True,col=WARM,**hp),
 Prim('ell',(H(0.105,-0.002,-0.008),(0.006,0.019,0.011),rot_from((1,0.1,-0.35),(0,1,0))),k=0.005,mirror=True,op='sub',col=SHADE,**hp),
 Prim('fn',(lid_upper,),k=0.005,**hp),
 Prim('fn',(lid_lower,),k=0.005,**hp),
]
def paint_eye(p,c):
    q=absx(p); v=q-EYE; g=GAZE/np.linalg.norm(GAZE); along=v@g; rho=np.linalg.norm(v-np.outer(along,g),axis=1); front=along>0
    iris=np.clip((0.0135-rho)/0.001,0,1)*front; ring=np.clip((rho-0.010)/0.003,0,1)
    icol=np.array((0.20,0.52,0.60))*(1-0.5*ring[:,None]); c=c*(1-iris[:,None])+icol*iris[:,None]
    pup=np.clip((0.0058-rho)/0.0008,0,1)*front; c=c*(1-pup[:,None])+np.array((0.03,0.03,0.04))*pup[:,None]
    hl=np.linalg.norm(p-np.column_stack([np.sign(p[:,0])*EYE[0]-0.0058,np.full(len(p),EYE[1]+0.0065),np.full(len(p),EYE[2]+ER)]),axis=1)
    h=np.clip((0.0045-hl)/0.0008,0,1)[:,None]; c=c*(1-h)+h
    s=np.clip((q[:,1]-(EYE[1]+0.003))/0.01,0,1)[:,None]*0.35; c=c*(1-s)
    return c.astype(F)
def hairline(p): return -((p[:,1]-HC[1])-0.75*(p[:,2]-HC[2])-0.02)
hair=[Prim('ell',(H(0,0.03,-0.018),(0.1005,0.1045,0.1105)),k=0),Prim('fn',(hairline,),k=0.008,op='and'),
      # a fringe swept to one side, in three thick locks
      Prim('chain',([H(0.065,0.085,0.04),H(0.03,0.098,0.08),H(-0.025,0.082,0.097)],[0.021,0.023,0.01]),k=0.008),
      Prim('chain',([H(0.083,0.065,0.01),H(0.068,0.078,0.06),H(0.04,0.066,0.092)],[0.019,0.02,0.009]),k=0.008),
      Prim('chain',([H(0.01,0.105,0.035),H(-0.04,0.098,0.07),H(-0.07,0.068,0.078)],[0.021,0.022,0.01]),k=0.008),
      Prim('chain',([H(-0.03,0.108,0.0),H(-0.07,0.092,0.04),H(-0.088,0.058,0.05)],[0.02,0.02,0.01]),k=0.008),
      Prim('cone',(H(0,0.098,-0.02),H(0.0,0.09,-0.07),0.03,0.03),k=0.02),
      Prim('cone',(H(0.09,0.03,-0.03),H(0.093,-0.012,-0.05),0.024,0.012),k=0.02,mirror=True)]
shoulder=V(0.19,1.30,-0.005); elbow=V(0.36,1.09,-0.02); fmid=V(0.415,1.02,-0.008); wrist=V(0.50,0.89,0.02)
d=(wrist-elbow); d/=np.linalg.norm(d); Rh=rot_from(d,(0,1,0)); w=Rh[:,1]; n=Rh[:,2]
hip=V(0.09,0.90,0.0); knee=V(0.10,0.50,0.015); ankle=V(0.10,0.10,-0.005)
fingers=[]
for off,sp,L in ((-0.03,-0.16,0.075),(-0.01,-0.05,0.085),(0.011,0.05,0.08),(0.031,0.17,0.065)):
    b=wrist+d*0.095+w*off; m=b+(d*np.cos(sp)+w*np.sin(sp))*L*0.55-n*0.004; t=m+(d*np.cos(sp)+w*np.sin(sp))*L*0.45-n*0.014
    fingers.append(Prim('chain',([b,m,t],[0.0115,0.0105,0.0085]),k=0.008,mirror=True))
tb=wrist+d*0.035-w*0.04; tm=tb+(d*0.6-w*0.8)/np.linalg.norm(d*0.6-w*0.8)*0.04; tt=tm+(d*0.85-w*0.5)/np.linalg.norm(d*0.85-w*0.5)*0.035
body=[
 Prim('ell',((0,1.20,0.0),(0.165,0.15,0.115)),k=0),
 Prim('ell',((0,1.03,0.005),(0.13,0.12,0.10)),k=0.06),
 Prim('ell',((0,0.92,0.0),(0.15,0.10,0.11)),k=0.06),
 Prim('cone',((0,1.32,0.0),(0.17,1.31,-0.005),0.045,0.05),k=0.04,mirror=True),
 Prim('cone',((0,1.34,-0.012),(0,1.47,0.0),0.05,0.046),k=0.035),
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
]
def tunic_region(p):
    q=absx(p).astype(F); a=d_box(q,(0,1.075,0),(0.19,0.295,0.3),0.02); b=d_cone(q,shoulder,shoulder+(elbow-shoulder)*0.55,0.09,0.075); return np.minimum(a,b)
def strap_region(p):
    nrm=V(0.62,0.78,0.0); nrm/=np.linalg.norm(nrm); s=np.abs((p-V(0,1.13,0))@nrm)-0.022; return np.maximum(s,d_box(p,(0,1.13,0),(0.2,0.26,0.3),0.01))
PC=np.array([0.205,1.325,-0.005],F); PR=np.array([0.095,0.07,0.095],F)
groups=[
 Group('skin',body+head,SKIN),
 Group('eyes',[Prim('sphere',(EYE,ER),k=0,mirror=True)],(0.96,0.95,0.93),paint=paint_eye,xf=XF),
 Group('brows',[Prim('chain',([H(0.012,0.042,0.0995),H(0.04,0.051,0.093),H(0.068,0.045,0.076)],[0.0068,0.0064,0.0038]),k=0,mirror=True)],(0.24,0.13,0.07),xf=XF),
 Group('hair',hair,HAIR,xf=XF),
 Group('trousers',[],(0.42,0.30,0.20),shell=('skin',0.007,lambda p: d_box(p,(0,0.62,0),(0.22,0.33,0.3),0.015))),
 Group('tunic',[Prim('cone',((0,0.90,0.0),(0,0.78,0.0),0.175,0.205),k=0.03),Prim('fn',(lambda p: -(p[:,1]-0.775),),k=0.004,op='and'),
                Prim('box',((0,1.33,0.1),(0.035,0.06,0.08),0.01,None),k=0.01,op='sub')],(0.30,0.52,0.28),shell=('skin',0.012,tunic_region)),
 Group('belt',[Prim('box',((0,0.925,0.132),(0.034,0.032,0.012),0.006),k=0.004,col=(0.90,0.76,0.32))],(0.45,0.29,0.16),shell=('skin',0.021,lambda p: d_box(p,(0,0.925,0),(0.25,0.026,0.3),0.008))),
 Group('strap',[],(0.40,0.25,0.14),shell=('skin',0.019,strap_region)),
 Group('pauldron',[Prim('ell',(PC,PR),k=0),Prim('ell',((0.205,1.315,-0.005),(0.083,0.058,0.083)),k=0.003,op='sub'),
                   Prim('fn',(lambda p: -(p[:,1]-1.30)-0.35*(p[:,0]-0.2),),k=0.003,op='and')],(0.62,0.65,0.70)),
 Group('boots',[Prim('ell',((0.10,0.047,0.05),(0.056,0.05,0.125)),k=0,mirror=True),Prim('cone',((0.10,0.07,0.0),(0.10,0.30,0.0),0.05,0.064),k=0.025,mirror=True),
               Prim('cone',((0.10,0.285,0.0),(0.10,0.315,0.0),0.072,0.072),k=0.006,mirror=True),Prim('fn',(lambda p: -p[:,1],),k=0.004,op='and')],(0.33,0.21,0.13)),
]
scene=Scene(groups)
if __name__=='__main__':
    tag=sys.argv[1] if len(sys.argv)>1 else 'h3'
    t=time.time(); v,f,vol=mesh(scene,(-0.17,1.36,-0.17),(0.17,1.80,0.17),0.002); print('head grid',vol.shape,'mesh',len(v),len(f),round(time.time()-t,1),'s')
    np.savez(f'{tag}_head.npz',v=v,f=f)
    Image.fromarray((render_scene(scene,v,f,[(0,2),(35,4),(88,2)],W=560,H=640,crop=(1.42,1.80))*255).astype('u1')).save(f'{tag}_head.png')
    if 'full' in sys.argv:
        v,f,vol=mesh(scene,(-0.66,-0.012,-0.22),(0.66,1.80,0.24),0.004); np.savez(f'{tag}_full.npz',v=v,f=f); print('full',len(v),len(f))
        Image.fromarray((render_scene(scene,v,f,[(25,8),(90,5),(205,8)],W=520,H=820)*255).astype('u1')).save(f'{tag}_full.png')
