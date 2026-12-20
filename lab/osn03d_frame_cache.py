"""Frame/cache diagnostic only; no force projection or dynamics."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from lab import osn01_native_static as x
from lab import osn03_virtual_work as b

LIMIT=1e-4

def scan(src, pose):
    src.assign(pose)
    out={}
    for i,m in enumerate(src.muscles):
        current=m.getGeometryPath().getCurrentPath(src.state)
        rows=[]
        for j in range(current.getSize()):
            p=current.get(j)
            f=p.getParentFrame()
            base=f.findBaseFrame()
            loc=b.v3(p.getLocation(src.state))
            world=b.v3(p.getLocationInGround(src.state))
            t,r=b.transform(f,src.state)
            tb,rb=b.transform(base,src.state)
            parent=t+r@loc
            # Base interpretation of the same raw station, not a converted station.
            rawbase=tb+rb@loc
            vals=np.stack([world-parent,world-rawbase,world,parent])
            if not np.all(np.isfinite(vals)):
                raise ValueError("NONFINITE")
            rows.append(((p.getConcreteClassName(),p.getName(),f.getAbsolutePathString()),vals))
        out[i]=rows
    return out

def summarize(fresh,forward,reverse):
    result={}
    topology=0
    for a,z,y in zip(fresh,forward,reverse):
        for i,rows in a.items():
            others=[z[i],y[i]]
            if any([k for k,v in rows]!=[k for k,v in rr] for rr in others):
                topology+=1
                continue
            for j,(key,v) in enumerate(rows):
                group="wrap" if key[0]=="PathWrapPoint" else "ordinary"
                g=result.setdefault(group,{"count":0,"max_mm":[0.]*4,"signed_min_mm":[[float("inf")]*3 for _ in range(4)],"signed_max_mm":[[float("-inf")]*3 for _ in range(4)],"over_limit":[0]*4})
                w,u=others[0][j][1],others[1][j][1]
                d=np.stack([v[0],v[1],w[2]-v[2],u[2]-v[2]])*1000
                g["count"]+=1
                for k,row in enumerate(d):
                    n=float(np.linalg.norm(row))
                    g["max_mm"][k]=max(g["max_mm"][k],n)
                    g["over_limit"][k]+=int(n>LIMIT*1000)
                    g["signed_min_mm"][k]=np.minimum(g["signed_min_mm"][k],row).tolist()
                    g["signed_max_mm"][k]=np.maximum(g["signed_max_mm"][k],row).tolist()
    return result,topology

def run():
    import opensim
    if "4.6" not in str(opensim.GetVersion()):
        raise ValueError("VERSION")
    path=Path(os.environ["PUBLIC_OPEN_MODEL_SOURCE_ROOT"])/"Models"/"Rajagopal"/(x.MODEL+".osim")
    raw=path.read_bytes()
    if len(raw)!=x.SIZE or hashlib.sha1(("blob "+str(len(raw))+"\0").encode()+raw).hexdigest()!=x.BLOB:
        raise ValueError("SOURCE_IDENTITY")
    del raw
    poses=[dict(zip(x.KEYS,p)) for p in x.REGRESSION+x.FRESH]
    f=x.Source(path);r=x.Source(path)
    forward=[scan(f,p) for p in poses]
    reverse=list(reversed([scan(r,p) for p in reversed(poses)]))
    fresh=[scan(x.Source(path),p) for p in poses]
    groups,topology=summarize(fresh,forward,reverse)
    # Reproduce previous parent/world discrepancy in reused forward states.
    old=max(float(np.linalg.norm(v[0])) for pose in forward for rows in pose.values() for _,v in rows)*1000
    return dict(groups=groups,channels=["world_minus_parent","world_minus_raw_base","forward_world_minus_fresh","reverse_world_minus_fresh"],topology_changes=topology,states=len(poses),muscles=len(f.muscles),osn03b_parent_max_mm=old,regression_pass=abs(old-8.42127737873162)<=0.001,threshold_mm=0.1,dynamic_go=False)

if __name__=="__main__":
    try:
        print("OSN03D_AGGREGATE",json.dumps(run(),allow_nan=False))
    except Exception as exc:
        print("OSN03D_FINAL ERROR",type(exc).__name__)
        raise SystemExit(1)
