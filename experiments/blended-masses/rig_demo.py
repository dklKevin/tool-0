import os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); REPO=os.path.abspath(os.path.join(HERE,'..','..'))
sys.path.insert(0,HERE)
import sys, time, numpy as np, math
from sdfkit import *
import human3 as Hm
from PIL import Image, ImageDraw
scene=Hm.scene; d=np.load('h3_full.npz'); v0,f0=d['v'],d['f']
t=time.time(); v,f=decimate(v0,f0,30000); print('decimated',len(f0),'->',len(f),'tris',len(v),'verts',round(time.time()-t,1),'s')
# --- bones: name -> (joint position, parent)
B={'pelvis':((0,0.92,0),None),'spine':((0,1.0,0),'pelvis'),'chest':((0,1.12,0),'spine'),'neck':((0,1.36,-0.01),'chest'),'head':((0,1.46,0),'neck')}
for s,sg in (('l',1),('r',-1)):
    m=lambda p: (sg*p[0],p[1],p[2])
    B[f'upperarm_{s}']=(m(Hm.shoulder),'chest'); B[f'forearm_{s}']=(m(Hm.elbow),f'upperarm_{s}'); B[f'hand_{s}']=(m(Hm.wrist),f'forearm_{s}')
    B[f'thigh_{s}']=(m(Hm.hip),'pelvis'); B[f'shin_{s}']=(m(Hm.knee),f'thigh_{s}'); B[f'foot_{s}']=(m(Hm.ankle),f'shin_{s}')
names=list(B); idx={n:i for i,n in enumerate(names)}
# --- each body mass names the bone it sits on (sided ones pick left or right by which side the point is on)
body_tags=['chest','spine','pelvis','chest','neck','upperarm','upperarm','upperarm','forearm','forearm','hand','hand','hand','hand','hand','hand','thigh','shin','shin']
assert len(body_tags)==len(Hm.body)
tagged=[(p,t) for p,t in zip(Hm.body,body_tags)]+[(p,'head') for p in Hm.head if p.op=='add']
boot_tags=['foot','shin','shin']
def weights(p,grp):
    W=np.zeros((len(p),len(names)),np.float32); side=np.where(p[:,0]>=0,0,1)
    def add(tag,s):
        if tag in idx: W[:,idx[tag]]+=s
        else:
            W[side==0,idx[tag+'_l']]+=s[side==0]; W[side==1,idx[tag+'_r']]+=s[side==1]
    gname=np.array(scene.order)[grp]
    tau=0.022
    dl=[pr.dist(p) for pr,_ in tagged]; dmin=np.min(dl,axis=0)
    for (pr,tag),dd in zip(tagged,dl): add(tag,np.exp(-(dd-dmin)/tau))
    Wb=np.zeros_like(W); 
    for pr,tag in zip(scene.groups['boots'].prims[:3],boot_tags):
        s=np.exp(-np.maximum(pr.dist(p),0)/0.03)
        for sd,sn in ((0,'_l'),(1,'_r')): Wb[side==sd,idx[tag+sn]]+=s[side==sd]
    isb=gname=='boots'; W[isb]=Wb[isb]
    for g,bn in (('eyes','head'),('brows','head'),('hair','head'),('pauldron','upperarm_l')):
        k=gname==g; W[k]=0; W[k,idx[bn]]=1
    # keep the four largest, as glTF does
    order=np.argsort(-W,axis=1)[:,4:]; np.put_along_axis(W,order,0,axis=1)
    return W/W.sum(axis=1,keepdims=True)
_,_,grp=scene.eval(v); W=weights(v.astype(np.float32),grp)
print('weights: max influences',int((W>0).sum(axis=1).max()),' verts with >1 influence',f'{(100*((W>0).sum(axis=1)>1).mean()):.0f}%')
def rot(axis,deg):
    a=np.asarray(axis,float); a/=np.linalg.norm(a); c,s=math.cos(math.radians(deg)),math.sin(math.radians(deg)); x,y,z=a
    return np.array([[c+x*x*(1-c),x*y*(1-c)-z*s,x*z*(1-c)+y*s],[y*x*(1-c)+z*s,c+y*y*(1-c),y*z*(1-c)-x*s],[z*x*(1-c)-y*s,z*y*(1-c)+x*s,c+z*z*(1-c)]])
def pose(local):
    M={}
    def world(n):
        if n in M: return M[n]
        j,par=B[n]; j=np.asarray(j,float); R=local.get(n,np.eye(3)); T=np.eye(4); T[:3,:3]=R; T[:3,3]=j-R@j
        M[n]=T if par is None else world(par)@T; return M[n]
    Ms=np.stack([world(n) for n in names]); vh=np.column_stack([v,np.ones(len(v))])
    return np.einsum('vb,bij,vj->vi',W,Ms,vh)[:,:3]
def vnormals(vv):
    fn=np.cross(vv[f[:,1]]-vv[f[:,0]],vv[f[:,2]]-vv[f[:,0]]); n=np.zeros_like(vv)
    for k in range(3): np.add.at(n,f[:,k],fn)
    return n/np.maximum(np.linalg.norm(n,axis=1),1e-12)[:,None]
def render_posed(vp,views,W_=520,H_=820,rest_normals=False,crop=None):
    n=vnormals(vp); imgs=[]
    for az,el in views:
        right,up,fwd=camera(az,el); frame=None
        if crop is not None:
            k=(vp[:,1]>=crop[0])&(vp[:,1]<=crop[1]); xs=vp[k]@right; ys=vp[k]@up; frame=(xs.min(),xs.max(),ys.min(),ys.max())
        zb,tid,b0,b1,_=gbuffer(vp,f,az,el,W_,H_,frame); hit=tid>=0; t=f[tid[hit]]; w0=b0[hit][:,None]; w1=b1[hit][:,None]; w2=1-w0-w1
        itp=lambda a: a[t[:,0]]*w0+a[t[:,1]]*w1+a[t[:,2]]*w2
        rest=itp(v).astype(np.float32)                      # where this pixel sits on the rest pose: colour is baked from there
        for _ in range(2):
            dd=scene.dist(rest); nn=scene.normal(rest); rest=rest-nn*dd[:,None]
        _,col,_=scene.eval(rest,True)
        if rest_normals: nrm=scene.normal(rest).astype(float)   # only valid for the rest pose: what a baked normal map gives
        else: nrm=itp(n); nrm/=np.maximum(np.linalg.norm(nrm,axis=1),1e-9)[:,None]
        out=shade(itp(vp),nrm,s2l(col.astype(float)),right,up,fwd,None); im=np.tile(BG,(H_,W_,1)); im[hit]=l2s(out); imgs.append(im)
    return np.clip(np.hstack(imgs),0,1)
def save(a,name,labels=()):
    im=Image.fromarray((a*255).astype('u1')); dr=ImageDraw.Draw(im)
    for x,t in labels: dr.text((x,8),t,fill=(255,255,255))
    im.save(name)
rest=pose({})
a=render_posed(rest,[(25,8)]); b=render_posed(rest,[(25,8)],rest_normals=True)
a2=render_posed(rest,[(20,3)],W_=560,H_=820,crop=(1.42,1.80)); b2=render_posed(rest,[(20,3)],W_=560,H_=820,crop=(1.42,1.80),rest_normals=True)
save(np.hstack([a,a2,b,b2]),'budget_30k.png',[(10,'30,000 triangles, plain vertex normals'),(1090,'30,000 triangles + baked normal and colour maps')])
P={'upperarm_l':rot((0,0,1),55)@rot((1,0,0),-25),'forearm_l':rot((0,1,0),-95),'upperarm_r':rot((0,0,1),-38),'forearm_r':rot((0,0,1),-35),
   'thigh_l':rot((1,0,0),-55),'shin_l':rot((1,0,0),75),'thigh_r':rot((1,0,0),12),'head':rot((0,1,0),28)@rot((1,0,0),-6),'chest':rot((0,1,0),10),'spine':rot((0,1,0),6)}
vp=pose(P); save(render_posed(vp,[(25,8),(100,6),(200,8)]),'posed.png',[(10,'Posed with ordinary linear blend skinning; weights came from the masses, no painting')])
save(render_posed(vp,[(60,5)],W_=700,H_=620,crop=(0.95,1.62)),'posed_arm.png')
np.savez('h3_rig.npz',v=v,f=f,W=W)
