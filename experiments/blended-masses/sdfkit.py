"""Small experiment kit: characters as smooth-blended implicit masses.
Field -> grid -> marching cubes -> (decimate) -> rasterize -> per-pixel colour and normal from the field."""
import numpy as np, math
from numba import njit, prange
F=np.float32

def rot_from(u, hint=(0,0,1)):
    u=np.asarray(u,float); u/=np.linalg.norm(u)
    w=np.cross(u,np.asarray(hint,float)); 
    if np.linalg.norm(w)<1e-6: w=np.cross(u,[1,0,0])
    w/=np.linalg.norm(w); n=np.cross(w,u)
    return np.stack([u,w,n],axis=1)  # columns: local x=u, y=w, z=n

def d_sphere(p,c,r): return np.linalg.norm(p-np.asarray(c,F),axis=1)-F(r)
def d_ellipsoid(p,c,r,R=None):
    q=p-np.asarray(c,F)
    if R is not None: q=q@np.asarray(R,F)
    r=np.asarray(r,F); k0=np.linalg.norm(q/r,axis=1); k1=np.linalg.norm(q/(r*r),axis=1)
    return np.where(k1>1e-9, k0*(k0-1)/np.maximum(k1,1e-9), -r.min()).astype(F)
def d_box(p,c,b,rr=0.0,R=None):
    q=p-np.asarray(c,F)
    if R is not None: q=q@np.asarray(R,F)
    q=np.abs(q)-(np.asarray(b,F)-F(rr))
    return (np.linalg.norm(np.maximum(q,0),axis=1)+np.minimum(q.max(axis=1),0)-F(rr)).astype(F)
def d_cone(p,a,b,r1,r2):
    a=np.asarray(a,F); b=np.asarray(b,F); ba=b-a; l2=float(ba@ba); rr=r1-r2; a2=l2-rr*rr; il2=1.0/l2
    pa=p-a; y=pa@ba; z=y-l2; x2=((pa*l2-np.outer(y,ba))**2).sum(axis=1); y2=y*y*l2; z2=z*z*l2
    k=np.sign(rr)*rr*rr*x2
    d=np.where(np.sign(z)*a2*z2>k, np.sqrt(x2+z2)*il2-r2, np.where(np.sign(y)*a2*y2<k, np.sqrt(x2+y2)*il2-r1, (np.sqrt(x2*a2*il2)+y*rr)*il2-r1))
    return d.astype(F)
def d_chain(p,pts,r):
    d=None
    for i in range(len(pts)-1):
        rr=r if np.isscalar(r) else None
        e=d_cone(p,pts[i],pts[i+1],(r if rr is not None else r[i]),(r if rr is not None else r[i+1]))
        d=e if d is None else np.minimum(d,e)
    return d

def smin(a,b,k):
    if k<=0: 
        return np.minimum(a,b), (b<a).astype(F)
    h=np.maximum(k-np.abs(a-b),0)/k; m=h*h*0.5
    return np.minimum(a,b)-h*h*k*0.25, np.where(a<b,m,1-m).astype(F)   # second: share of b
def smax(a,b,k):
    d,m=smin(-a,-b,k); return -d,m

class Prim:
    def __init__(s,kind,args,col=None,k=0.02,mirror=False,op='add',xf=None):
        s.kind=kind; s.args=args; s.col=None if col is None else np.asarray(col,F); s.k=k; s.mirror=mirror; s.op=op; s.xf=xf
    def dist(s,p):
        if s.xf is not None:
            o,sc=s.xf; o=np.asarray(o,F); return s._dist(((p-o)/F(sc)+o).astype(F))*F(sc)
        return s._dist(p)
    def _dist(s,p):
        if s.mirror: p=p*np.array([1,1,1],F); p=np.column_stack([np.abs(p[:,0]),p[:,1],p[:,2]]).astype(F)
        k=s.kind
        if k=='sphere': return d_sphere(p,*s.args)
        if k=='ell': return d_ellipsoid(p,*s.args)
        if k=='box': return d_box(p,*s.args)
        if k=='cone': return d_cone(p,*s.args)
        if k=='chain': return d_chain(p,*s.args)
        if k=='fn': return s.args[0](p).astype(F)
        raise ValueError(k)
    def bounds(s):
        k=s.kind
        if k=='sphere': c,r=s.args; lo=np.array(c)-r; hi=np.array(c)+r
        elif k=='ell': c,r=s.args[0],max(s.args[1]); lo=np.array(c)-r; hi=np.array(c)+r
        elif k=='box': c,b=s.args[0],float(np.linalg.norm(s.args[1])); lo=np.array(c)-b; hi=np.array(c)+b
        elif k=='cone': a,b,r1,r2=s.args; r=max(r1,r2); lo=np.minimum(a,b)-r; hi=np.maximum(a,b)+r
        elif k=='chain': pts=np.array(s.args[0]); r=np.max(s.args[1]); lo=pts.min(axis=0)-r; hi=pts.max(axis=0)+r
        else: return None
        lo=np.array(lo,float); hi=np.array(hi,float)
        if s.mirror: 
            m=max(abs(lo[0]),abs(hi[0])); lo[0]=-m; hi[0]=m
        return lo,hi

class Group:
    """Prims smooth-blended together. op 'add' unions, 'sub' carves. Colour blends with shape."""
    def __init__(s,name,prims,col,paint=None,shell=None,xf=None): s.name=name; s.prims=prims; s.col=np.asarray(col,F); s.paint=paint; s.shell=shell; s.xf=xf
    def eval(s,p,color=False,scene=None):
        if s.xf is not None:
            o,sc=s.xf; o=np.asarray(o,F); d,c=s._eval(((p-o)/F(sc)+o).astype(F),color,scene); return d*F(sc),c
        return s._eval(p,color,scene)
    def _eval(s,p,color=False,scene=None):
        d=np.full(len(p),1e3,F); c=np.tile(s.col,(len(p),1)) if color else None
        if s.shell is not None:
            host,off,region=s.shell; dh,_=scene.groups[host].eval(p,False,scene)
            d,_=smax(dh-F(off), region(p).astype(F), 0.004)
        for pr in s.prims:
            e=pr.dist(p)
            if pr.op=='add':
                d,m=smin(d,e,pr.k)
                if color and pr.col is not None: c=c*(1-m[:,None])+pr.col*m[:,None]
            elif pr.op=='sub':
                d,m=smax(d,-e,pr.k)
                if color and pr.col is not None: c=c*(1-m[:,None])+pr.col*m[:,None]
            elif pr.op=='and':
                d,m=smax(d,e,pr.k)
        if color and s.paint is not None: c=s.paint(p,c)
        return d,c

class Scene:
    def __init__(s,groups): s.groups={g.name:g for g in groups}; s.order=[g.name for g in groups]
    def eval(s,p,color=False):
        p=np.asarray(p,F); D=None; C=None
        for n in s.order:
            d,c=s.groups[n].eval(p,color,s)
            if D is None: D=d; C=c; G=np.zeros(len(p),np.int32)
            else:
                take=d<D
                if color: C=np.where(take[:,None],c,C)
                G=np.where(take,s.order.index(n),G); D=np.minimum(D,d)
        return D,C,G
    def dist(s,p,chunk=2_000_000):
        p=np.asarray(p,F); out=np.empty(len(p),F)
        for i in range(0,len(p),chunk): out[i:i+chunk]=s.eval(p[i:i+chunk])[0]
        return out
    def normal(s,p,e=0.0015):
        p=np.asarray(p,F); n=np.empty((len(p),3),F)
        for a in range(3):
            o=np.zeros(3,F); o[a]=e; n[:,a]=s.dist(p+o)-s.dist(p-o)
        return n/np.maximum(np.linalg.norm(n,axis=1),1e-9)[:,None]

def mesh(scene,lo,hi,h):
    from skimage.measure import marching_cubes
    xs=np.arange(lo[0],hi[0]+h,h,dtype=F); ys=np.arange(lo[1],hi[1]+h,h,dtype=F); zs=np.arange(lo[2],hi[2]+h,h,dtype=F)
    vol=np.empty((len(xs),len(ys),len(zs)),F)
    X,Z=np.meshgrid(xs,zs,indexing='ij')
    for j,y in enumerate(ys):
        p=np.column_stack([X.ravel(),np.full(X.size,y,F),Z.ravel()]); vol[:,j,:]=scene.dist(p).reshape(X.shape)
    v,f,_,_=marching_cubes(vol,0.0,spacing=(h,h,h)); v=v+np.asarray(lo,F)
    return v.astype(F),f.astype(np.int64),vol

def decimate(v,f,target):
    import pyfqmr
    s=pyfqmr.Simplify(); s.setMesh(v.astype(np.float64),f.astype(np.int32)); s.simplify_mesh(target_count=target,aggressiveness=5,preserve_border=True,verbose=False)
    v2,f2,_=s.getMesh(); return v2.astype(F),f2.astype(np.int64)

@njit(cache=True)
def raster(sx,sy,z,T,W,H):
    zb=np.full((H,W),-1e9); tid=np.full((H,W),-1,np.int64); b0=np.zeros((H,W)); b1=np.zeros((H,W))
    for k in range(T.shape[0]):
        i0,i1,i2=T[k,0],T[k,1],T[k,2]
        ax,ay,bx,by,cx,cy=sx[i0],sy[i0],sx[i1],sy[i1],sx[i2],sy[i2]
        x0=max(int(min(ax,bx,cx)),0); x1=min(int(max(ax,bx,cx))+1,W-1); y0=max(int(min(ay,by,cy)),0); y1=min(int(max(ay,by,cy))+1,H-1)
        den=(by-cy)*(ax-cx)+(cx-bx)*(ay-cy)
        if abs(den)<1e-14: continue
        for y in range(y0,y1+1):
            for x in range(x0,x1+1):
                px=x+0.5; py=y+0.5
                w0=((by-cy)*(px-cx)+(cx-bx)*(py-cy))/den; w1=((cy-ay)*(px-cx)+(ax-cx)*(py-cy))/den; w2=1-w0-w1
                if w0<-1e-7 or w1<-1e-7 or w2<-1e-7: continue
                zz=w0*z[i0]+w1*z[i1]+w2*z[i2]
                if zz>zb[y,x]: zb[y,x]=zz; tid[y,x]=k; b0[y,x]=w0; b1[y,x]=w1
    return zb,tid,b0,b1

def s2l(c): return np.where(c<=0.04045,c/12.92,((c+0.055)/1.055)**2.4)
def l2s(c): c=np.clip(c,0,None); return np.where(c<=0.0031308,12.92*c,1.055*np.power(c,1/2.4)-0.055)

def camera(az,el):
    a=math.radians(az); e=math.radians(el)
    fwd=np.array([math.sin(a)*math.cos(e),math.sin(e),math.cos(a)*math.cos(e)]); right=np.cross([0,1,0],fwd); right/=np.linalg.norm(right); up=np.cross(fwd,right)
    return right,up,fwd

def shade(pos,nrm,col,right,up,fwd,ao=None):
    """One lighting model for every picture in the experiment (linear colour in, sRGB out)."""
    key=right*0.45+up*0.65+fwd*0.62; key/=np.linalg.norm(key); fill=-right*0.7+up*0.2+fwd*0.5; fill/=np.linalg.norm(fill)
    nl=np.clip(nrm@key,0,1); nf=np.clip(nrm@fill,0,1); sky=0.5+0.5*nrm[:,1]
    rim=np.clip(1-np.abs(nrm@fwd),0,1)**3*np.clip(nrm@up*0.5+0.6,0,1)
    hv=key+fwd; hv/=np.linalg.norm(hv); spec=np.clip(nrm@hv,0,1)**40
    L=0.95*nl+0.22*nf+0.20*sky+0.05
    if ao is not None: L=L*ao
    out=col*L[:,None]+0.10*rim[:,None]+0.10*spec[:,None]
    return out

def gbuffer(v,f,az,el,W,H,frame=None,zoom=1.0):
    right,up,fwd=camera(az,el); x=v@right; y=v@up; z=v@fwd
    if frame is None: frame=(x.min(),x.max(),y.min(),y.max())
    x0,x1,y0,y1=frame; s=0.92*zoom*min(W/(x1-x0),H/(y1-y0))
    sx=(x-(x0+x1)/2)*s+W/2; sy=H/2-(y-(y0+y1)/2)*s
    zb,tid,b0,b1=raster(sx.astype(np.float64),sy.astype(np.float64),z.astype(np.float64),f,W,H)
    return zb,tid,b0,b1,(right,up,fwd)

BG=np.array([0.20,0.215,0.25])
def render_scene(scene,v,f,views,W=560,H=700,crop=None,zoom=1.0):
    imgs=[]
    vv=v
    for az,el in views:
        frame=None
        right,up,fwd=camera(az,el)
        if crop is not None:
            m=(v[:,1]>=crop[0])&(v[:,1]<=crop[1]); xs=v[m]@right; ys=v[m]@up; frame=(xs.min(),xs.max(),ys.min(),ys.max())
        zb,tid,b0,b1,_=gbuffer(v,f,az,el,W,H,frame,zoom)
        hit=tid>=0; t=f[tid[hit]]; w0=b0[hit][:,None]; w1=b1[hit][:,None]; w2=1-w0-w1
        pos=(v[t[:,0]]*w0+v[t[:,1]]*w1+v[t[:,2]]*w2).astype(F)
        # pull the point onto the field's surface, then colour and normal come from the field (as baked maps would)
        for _ in range(2):
            d=scene.dist(pos); n=scene.normal(pos); pos=pos-n*d[:,None]
        _,col,_=scene.eval(pos,True); n=scene.normal(pos)
        # ambient occlusion from the field
        ao=np.ones(len(pos))
        for dist_ in (0.01,0.025,0.05):
            ao-= np.clip(dist_-scene.dist(pos+n*F(dist_)),0,1)/dist_*0.22
        ao=np.clip(ao,0.25,1)
        out=shade(pos.astype(float),n.astype(float),s2l(col.astype(float)),right,up,fwd,ao)
        im=np.tile(BG,(H,W,1)); im[hit]=l2s(out); imgs.append(im)
    return np.clip(np.hstack(imgs),0,1)
