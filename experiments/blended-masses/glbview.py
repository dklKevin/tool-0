import os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); REPO=os.path.abspath(os.path.join(HERE,'..','..'))
sys.path.insert(0,HERE)
import sys, json, struct, io, numpy as np
from sdfkit import *
from PIL import Image
CT={5120:'i1',5121:'u1',5122:'i2',5123:'u2',5125:'u4',5126:'f4'}; NC={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}
def load(p):
    b=open(p,'rb').read(); off=12; ch=[]
    while off<len(b):
        ln,ty=struct.unpack_from('<II',b,off); ch.append(b[off+8:off+8+ln]); off+=8+ln
    return json.loads(ch[0]), ch[1]
def acc(j,bn,i):
    a=j['accessors'][i]; bv=j['bufferViews'][a['bufferView']]; o=bv.get('byteOffset',0)+a.get('byteOffset',0); n=a['count']*NC[a['type']]
    x=np.frombuffer(bn,dtype='<'+CT[a['componentType']],count=n,offset=o).reshape(a['count'],-1).astype('f8')
    if a.get('normalized'): x=x/{5121:255.0,5123:65535.0}[a['componentType']]
    return x
def glb_mesh(path):
    j,bn=load(path); texs={}
    def tex(i):
        if i not in texs:
            im=j['images'][j['textures'][i]['source']]; bv=j['bufferViews'][im['bufferView']]
            texs[i]=s2l(np.asarray(Image.open(io.BytesIO(bn[bv.get('byteOffset',0):bv.get('byteOffset',0)+bv['byteLength']])).convert('RGB')).astype('f8')/255)
        return texs[i]
    P=[];N=[];T=[];C=[];UV=[];TT=[];base=0
    for pr in j['meshes'][0]['primitives']:
        at=pr['attributes']; p=acc(j,bn,at['POSITION']); n=acc(j,bn,at['NORMAL']); t=acc(j,bn,pr['indices']).reshape(-1,3).astype('i8')+base
        mat=j['materials'][pr['material']]; pm=mat['pbrMetallicRoughness']; c=np.tile(np.array(pm.get('baseColorFactor',[1,1,1,1])[:3]),(len(p),1))
        if 'COLOR_0' in at: c=c*acc(j,bn,at['COLOR_0'])[:,:3]
        uv=acc(j,bn,at['TEXCOORD_0']) if 'TEXCOORD_0' in at else np.zeros((len(p),2)); ti=pm['baseColorTexture']['index'] if 'baseColorTexture' in pm else -1
        P.append(p);N.append(n);T.append(t);C.append(c);UV.append(uv);TT.append(np.full(len(t),ti)); base+=len(p)
    return dict(v=np.vstack(P),n=np.vstack(N),f=np.vstack(T),c=np.vstack(C),uv=np.vstack(UV),tt=np.concatenate(TT),tex=tex)
def render_glb(m,views,W=560,H=700,crop=None,zoom=1.0):
    v=m['v']; f=m['f']; imgs=[]
    for az,el in views:
        right,up,fwd=camera(az,el); frame=None
        if crop is not None:
            k=(v[:,1]>=crop[0])&(v[:,1]<=crop[1]); xs=v[k]@right; ys=v[k]@up; frame=(xs.min(),xs.max(),ys.min(),ys.max())
        zb,tid,b0,b1,_=gbuffer(v,f,az,el,W,H,frame,zoom); hit=tid>=0; ti=tid[hit]; t=f[ti]; w0=b0[hit][:,None]; w1=b1[hit][:,None]; w2=1-w0-w1
        itp=lambda a: a[t[:,0]]*w0+a[t[:,1]]*w1+a[t[:,2]]*w2
        pos=itp(v); n=itp(m['n']); n/=np.maximum(np.linalg.norm(n,axis=1),1e-9)[:,None]; col=itp(m['c']); uv=itp(m['uv']); tt=m['tt'][ti]
        for k in np.unique(tt):
            if k<0: continue
            tx=m['tex'](int(k)); s=tt==k; u=np.clip((uv[s,0]%1.0)*tx.shape[1],0,tx.shape[1]-1).astype(int); vv=np.clip((uv[s,1]%1.0)*tx.shape[0],0,tx.shape[0]-1).astype(int); col[s]=col[s]*tx[vv,u]
        out=shade(pos,n,col,right,up,fwd,m.get('ao')); im=np.tile(BG,(H,W,1)); im[hit]=l2s(out); imgs.append(im)
    return np.clip(np.hstack(imgs),0,1)
if __name__=='__main__':
    m=glb_mesh(sys.argv[1]); views=[tuple(map(float,a.split(','))) for a in sys.argv[3:]]
    Image.fromarray((render_glb(m,views)*255).astype('u1')).save(sys.argv[2])
