import os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); REPO=os.path.abspath(os.path.join(HERE,'..','..'))
sys.path.insert(0,HERE)
import sys, numpy as np, types
from sdfkit import *
from PIL import Image, ImageDraw
src=open(os.path.join(HERE,'human3.py')).read().split("if __name__=='__main__':")[0]
def build(edits):
    s=src
    for a,b in edits:
        assert a in s, a; s=s.replace(a,b)
    m=types.ModuleType('variant'); m.__file__=os.path.join(HERE,'human3.py'); exec(compile(s,'variant','exec'),m.__dict__); return m.scene
base=build([])
d=np.load('h3_head.npz'); v0,f0=d['v'],d['f']; v,f=decimate(v0,f0,24000); print('head mesh',len(f),'triangles')
_,_,grp=base.eval(v); skin=grp==base.order.index('skin'); brow=grp==base.order.index('brows')
def morph(scene_new,groups=('skin','brows'),iters=6):
    """A morph target: slide each rest vertex onto the edited shape's surface (same mesh, new positions)."""
    out=v.copy()
    for g in groups:
        k=grp==base.order.index(g); p=out[k].astype(np.float32); G=scene_new.groups[g]
        for _ in range(iters):
            dd,_=G.eval(p,False,scene_new); n=np.empty_like(p); e=0.001
            for a in range(3):
                o=np.zeros(3,np.float32); o[a]=e; n[:,a]=G.eval(p+o,False,scene_new)[0]-G.eval(p-o,False,scene_new)[0]
            n/=np.maximum(np.linalg.norm(n,axis=1),1e-9)[:,None]; p=p-n*np.clip(dd,-0.004,0.004)[:,None]
        out[k]=p
    return out
def vnormals(vv):
    fn=np.cross(vv[f[:,1]]-vv[f[:,0]],vv[f[:,2]]-vv[f[:,0]]); n=np.zeros_like(vv)
    for k in range(3): np.add.at(n,f[:,k],fn)
    return n/np.maximum(np.linalg.norm(n,axis=1),1e-12)[:,None]
def render(vp,az=12,el=3,W=480,H=560):
    n=vnormals(vp); right,up,fwd=camera(az,el); k=(v[:,1]>=1.44); xs=v[k]@right; ys=v[k]@up; frame=(xs.min(),xs.max(),ys.min(),ys.max())
    zb,tid,b0,b1,_=gbuffer(vp,f,az,el,W,H,frame); hit=tid>=0; t=f[tid[hit]]; w0=b0[hit][:,None]; w1=b1[hit][:,None]; w2=1-w0-w1
    itp=lambda a: a[t[:,0]]*w0+a[t[:,1]]*w1+a[t[:,2]]*w2
    rest=itp(v).astype(np.float32)
    for _ in range(2):
        dd=base.dist(rest); nn=base.normal(rest); rest=rest-nn*dd[:,None]
    _,col,_=base.eval(rest,True); nrm=itp(n); nrm/=np.maximum(np.linalg.norm(nrm,axis=1),1e-9)[:,None]
    out=shade(itp(vp),nrm,s2l(col.astype(float)),right,up,fwd,None); im=np.tile(BG,(H,W,1)); im[hit]=l2s(out); return np.clip(im,0,1)
variants={
 'neutral':[],
 'blink':[("d2=(EYE[1]+0.0105)-q[:,1]+0.10*(q[:,0]-EYE[0])","d2=(EYE[1]-0.0125)-q[:,1]+0.10*(q[:,0]-EYE[0])")],
 'smile':[("MOUTH=[H(-0.029,-0.0775,0.089),H(-0.015,-0.0815,0.099),H(0,-0.0825,0.1025),H(0.015,-0.0815,0.099),H(0.029,-0.0775,0.089)]","MOUTH=[H(-0.036,-0.069,0.083),H(-0.018,-0.0805,0.098),H(0,-0.084,0.1025),H(0.018,-0.0805,0.098),H(0.036,-0.069,0.083)]"),
          ("UPLIP=[H(-0.022,-0.0775,0.089),H(0,-0.0765,0.1005),H(0.022,-0.0775,0.089)]","UPLIP=[H(-0.029,-0.070,0.085),H(0,-0.0775,0.1005),H(0.029,-0.070,0.085)]"),
          ("LOLIP=[H(-0.019,-0.0875,0.089),H(0,-0.0895,0.098),H(0.019,-0.0875,0.089)]","LOLIP=[H(-0.026,-0.080,0.086),H(0,-0.0905,0.098),H(0.026,-0.080,0.086)]"),
          ("Prim('ell',(H(0.056,-0.022,0.058),(0.026,0.02,0.022)),k=0.03,mirror=True,col=WARM,**hp),","Prim('ell',(H(0.057,-0.017,0.062),(0.028,0.022,0.024)),k=0.03,mirror=True,col=WARM,**hp),"),
          ("d2=q[:,1]-(EYE[1]-0.0145)-0.12*(q[:,0]-EYE[0])","d2=q[:,1]-(EYE[1]-0.0105)-0.12*(q[:,0]-EYE[0])")],
 'angry':[("[H(0.012,0.042,0.0995),H(0.04,0.051,0.093),H(0.068,0.045,0.076)]","[H(0.010,0.031,0.1005),H(0.04,0.047,0.094),H(0.068,0.050,0.077)]"),
          ("Prim('cone',(H(0.012,0.034,0.095),H(0.07,0.03,0.07),0.014,0.012),k=0.02,mirror=True,**hp),","Prim('cone',(H(0.010,0.027,0.097),H(0.07,0.033,0.07),0.015,0.012),k=0.02,mirror=True,**hp),"),
          ("d2=(EYE[1]+0.0105)-q[:,1]+0.10*(q[:,0]-EYE[0])","d2=(EYE[1]+0.0045)-q[:,1]-0.22*(q[:,0]-EYE[0])"),
          ("MOUTH=[H(-0.029,-0.0775,0.089),","MOUTH=[H(-0.029,-0.0835,0.088),"),("H(0.015,-0.0815,0.099),H(0.029,-0.0775,0.089)]","H(0.015,-0.0815,0.099),H(0.029,-0.0835,0.088)]")],
}
tiles=[]; 
for name,ed in variants.items():
    vp=v if not ed else morph(build(ed)); mv=np.linalg.norm(vp-v,axis=1)
    print(f'{name:8} vertices moved >0.5 mm: {(mv>0.0005).sum():5}  largest move {mv.max()*1000:.1f} mm')
    tiles.append(render(vp))
im=Image.fromarray((np.hstack(tiles)*255).astype('u1')); dr=ImageDraw.Draw(im)
for i,nm in enumerate(variants): dr.text((i*480+10,8),nm.upper()+('' if nm=='neutral' else '  (morph target: same mesh, moved vertices)'),fill=(255,255,255))
im.save('expressions.png')
