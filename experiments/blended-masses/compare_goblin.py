import os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); REPO=os.path.abspath(os.path.join(HERE,'..','..'))
sys.path.insert(0,HERE)
import sys, numpy as np; import sdfkit; from sdfkit import *; from glbview import *; from PIL import Image, ImageDraw
import goblin_sdf as G
d=np.load('goblin_mesh.npz'); v,f=d['v'],d['f']
# same light for both, and no ambient occlusion on either, so only the shapes differ
def render_field_noao(scene,v,f,views,W=560,H=700,crop=None):
    imgs=[]
    for az,el in views:
        right,up,fwd=camera(az,el); frame=None
        if crop is not None:
            k=(v[:,1]>=crop[0])&(v[:,1]<=crop[1]); xs=v[k]@right; ys=v[k]@up; frame=(xs.min(),xs.max(),ys.min(),ys.max())
        zb,tid,b0,b1,_=gbuffer(v,f,az,el,W,H,frame); hit=tid>=0; t=f[tid[hit]]; w0=b0[hit][:,None]; w1=b1[hit][:,None]; w2=1-w0-w1
        pos=(v[t[:,0]]*w0+v[t[:,1]]*w1+v[t[:,2]]*w2).astype(F)
        for _ in range(2):
            dd=scene.dist(pos); n=scene.normal(pos); pos=pos-n*dd[:,None]
        _,col,_=scene.eval(pos,True); n=scene.normal(pos)
        out=shade(pos.astype(float),n.astype(float),s2l(col.astype(float)),right,up,fwd,None); im=np.tile(BG,(H,W,1)); im[hit]=l2s(out); imgs.append(im)
    return np.clip(np.hstack(imgs),0,1)
m=glb_mesh(sys.argv[1] if len(sys.argv)>1 else os.path.join(HERE,'goblin_tool0.glb'))
a=render_glb(m,[(25,8)]); a2=render_glb(m,[(18,4)],crop=(0.83,1.15))
b=render_field_noao(G.scene,v,f,[(25,8)]); b2=render_field_noao(G.scene,v,f,[(18,4)],crop=(0.83,1.22))
row=np.hstack([a,a2,b,b2]); im=Image.fromarray((row*255).astype('u1')); dr=ImageDraw.Draw(im)
dr.text((10,8),'CURRENT TOOL (latest build): my first attempt, written without seeing it',fill=(255,255,255)); dr.text((1130,8),'TEST: same goblin from blended masses, also a first attempt written without seeing it. Same light.',fill=(255,255,255))
im.save('compare_goblin.png'); print(im.size)
