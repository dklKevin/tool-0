import os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); REPO=os.path.abspath(os.path.join(HERE,'..','..'))
sys.path.insert(0,HERE)
import sys, numpy as np; from sdfkit import *; from glbview import *; from PIL import Image, ImageDraw
import human3 as Hm
def field_noao(scene,v,f,views,W,H,crop=None):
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
m=glb_mesh(os.path.join(REPO,'examples','adventurer.glb'))
a=render_glb(m,[(25,8)],W=460,H=760); a2=render_glb(m,[(15,3)],W=560,H=760,crop=(1.50,1.77))
d=np.load('h3_full.npz'); b=field_noao(Hm.scene,d['v'],d['f'],[(25,8)],460,760)
d2=np.load('h3_head.npz'); b2=field_noao(Hm.scene,d2['v'],d2['f'],[(15,3)],560,760,crop=(1.44,1.80))
im=Image.fromarray((np.hstack([a,a2,b,b2])*255).astype('u1')); dr=ImageDraw.Draw(im)
dr.text((10,8),'CURRENT TOOL: examples/adventurer.glb as committed',fill=(255,255,255)); dr.text((1030,8),'TEST: same kind of character from blended masses, third pass. Same light, no ambient occlusion on either.',fill=(255,255,255))
im.save('compare_human.png'); print(im.size)
