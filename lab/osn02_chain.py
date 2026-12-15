import os,json,hashlib
from pathlib import Path
import numpy as np
from lab import osn01_native_static as x

def chain(p,d,j):
    return p+d@j

def frozen(src,vals):
    for k in src.names:
        c=src.coords[k]
        if not c.getLocked(src.state):
            c.setValue(src.state,vals[k],False)
            c.setSpeedValue(src.state,0.)
    src.model.realizePosition(src.state)
    actual=x.finite([src.coords[k].getValue(src.state) for k in src.names],(39,))
    if x.maxabs(actual-np.array([vals[k] for k in src.names]))>1e-9:
        raise ValueError("FROZEN_REALIZATION")
    l=x.finite([m.getLength(src.state) for m in src.muscles],(80,))
    if np.any(l<=0):raise ValueError("LENGTH")
    eq=src.state.getQErr()
    e=max((abs(float(eq.get(i))) for i in range(eq.size())),default=0.)
    if not np.isfinite(e):raise ValueError("QERR")
    return l,e

def run():
    import opensim
    if "4.6" not in str(opensim.GetVersion()):raise ValueError("VERSION")
    path=Path(os.environ["PUBLIC_OPEN_MODEL_SOURCE_ROOT"])/"Models"/"Rajagopal"/(x.MODEL+".osim")
    raw=path.read_bytes()
    if len(raw)!=x.SIZE or hashlib.sha1(("blob "+str(len(raw))+"\0").encode()+raw).hexdigest()!=x.BLOB:raise ValueError("IDENTITY")
    src=x.Source(path)
    deps=[d for d,_,_ in src.couplers]
    if not deps:raise ValueError("NO_DEPENDENTS")
    maxerr={k:0. for k in ("api_c","api_p","chain_c","frozen_qerr")}
    counts={k:0 for k in ("api_c","api_p","chain_c")}
    convergence=1.
    for pose in x.REGRESSION+x.FRESH:
        base=dict(zip(x.KEYS,pose))
        _,c,c10,api,_=src.geometry(base)
        vals=src.assign(base)
        results=[]
        for h in (1e-6,1e-5):
            def lengths(v):
                l,e=frozen(src,v)
                maxerr["frozen_qerr"]=max(maxerr["frozen_qerr"],e)
                return l
            def partial(k):
                coord=src.coords[k]
                return x.signed_arm(lengths,vals,k,float(coord.getRangeMin()),float(coord.getRangeMax()),h)[0]
            p=np.stack([partial(k) for k in x.KEYS],axis=-1)
            d=np.stack([partial(k) for k in deps],axis=-1)
            j=[]
            for k in x.KEYS:
                terms,_=x.stencil(base[k],*src.ranges[k],h)
                v=[]
                for off,coef in terms:
                    q=dict(base);q[k]+=off*h
                    z=src.assign(q)
                    v.append(coef*np.array([z[a] for a in deps]))
                j.append(sum(v)/(2*h))
            r=chain(p,d,np.stack(j,axis=-1))
            results.append((p,r))
        p,r=results[0];p10,r10=results[1]
        convergence=min(convergence,*[float(np.mean(np.abs(a-b)<=1e-6)) for a,b in ((p,p10),(r,r10),(c,c10))])
        for k,a,b in (("api_c",api,c),("api_p",api,p),("chain_c",r,c)):
            delta=np.abs(a-b)
            maxerr[k]=max(maxerr[k],float(delta.max()))
            counts[k]+=int(np.count_nonzero(delta>1e-4))
    replay=abs(maxerr["api_c"]*1000-16.8097392718)<=.001 and counts["api_c"]==74
    out=dict(max_mm={k:v*1000 for k,v in maxerr.items() if k!="frozen_qerr"},frozen_qerr=maxerr["frozen_qerr"],counts=counts,convergence=convergence,replay=replay,chain_pass=counts["chain_c"]==0 and convergence>=.99,independent_virtual_work="unavailable_not_implemented",dynamic_go=False)
    print("OSN02_AGGREGATE",json.dumps(out,allow_nan=False))
if __name__=="__main__":
    try:run()
    except Exception as e:
        print("OSN02_FINAL",type(e).__name__)
        raise SystemExit(1)
