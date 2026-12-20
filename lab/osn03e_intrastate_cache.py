"""OSN03E: isolated within-state cache intervention; no dynamics."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from lab import osn01_native_static as x
from lab import osn03_virtual_work as b

LIMIT=.1
STAGE="preflight"
SYMBOL=""
def norm(v):
    return float(np.linalg.norm(v)*1000)

def invoke(obj,name,*args):
    global SYMBOL
    SYMBOL=name
    return getattr(obj,name)(*args)

def point_probe(p,s,osim,mutate=False):
    f=p.getParentFrame()
    t,r=b.transform(f,s)
    local=b.v3(p.getLocation(s))
    before=b.v3(p.getLocationInGround(s))
    if mutate:
        local=local+np.array([.01,0,0])
        invoke(p,"setLocation",s,osim.Vec3(*map(float,local)))
        local=b.v3(p.getLocation(s))
        before=b.v3(p.getLocationInGround(s))
    valid=bool(invoke(p,"isCacheVariableValid",s,"location"))
    invoke(p,"markCacheVariableInvalid",s,"location")
    after=b.v3(p.getLocationInGround(s))
    end=b.v3(p.getLocation(s))
    return dict(before=norm(before-t-r@local),after=norm(after-t-r@local),
                station_change=norm(end-local),world_change=norm(after-before),valid=valid)

def synthetic(osim):
    # Isolated component, attached to ground; no source model mutation.
    model=osim.Model()
    p=osim.PathWrapPoint()
    p.setName("synthetic")
    p.setParentFrame(model.getGround())
    model.addComponent(p)
    model.finalizeConnections()
    s=model.initSystem()
    model.realizePosition(s)
    invoke(p,"setLocation",s,osim.Vec3(.1,.2,.3))
    invoke(p,"markCacheVariableInvalid",s,"location")
    initial=b.v3(p.getLocationInGround(s))
    result=point_probe(p,s,osim,True)
    result["initial_error_mm"]=norm(initial-np.array([.1,.2,.3]))
    return result

def run():
    global STAGE
    import opensim as osim
    if "4.6" not in str(osim.GetVersion()):
        raise ValueError("VERSION")
    STAGE="synthetic"
    control=synthetic(osim)
    STAGE="source_identity"
    path=Path(os.environ["PUBLIC_OPEN_MODEL_SOURCE_ROOT"])/"Models"/"Rajagopal"/(x.MODEL+".osim")
    raw=path.read_bytes()
    if len(raw)!=x.SIZE or hashlib.sha1(("blob "+str(len(raw))+"\0").encode()+raw).hexdigest()!=x.BLOB:
        raise ValueError("SOURCE_IDENTITY")
    del raw
    STAGE="source_scan"
    groups={}
    topology=0
    ordinary_max=0.
    for pose in x.REGRESSION+x.FRESH:
        src=x.Source(path)
        src.assign(dict(zip(x.KEYS,pose)))
        for m in src.muscles:
            pathobj=m.getGeometryPath()
            current=pathobj.getCurrentPath(src.state)
            keys=lambda c:[(c.get(j).getConcreteClassName(),c.get(j).getName()) for j in range(c.getSize())]
            old=keys(current)
            count=sum(k[0]=="PathWrapPoint" for k in old)
            for j in range(current.getSize()):
                p=current.get(j)
                if old[j][0]!="PathWrapPoint":
                    t,r=b.transform(p.getParentFrame(),src.state)
                    ordinary_max=max(ordinary_max,norm(b.v3(p.getLocationInGround(src.state))-t-r@b.v3(p.getLocation(src.state))))
                    continue
                p=osim.PathWrapPoint.safeDownCast(p)
                z=point_probe(p,src.state,osim)
                g=groups.setdefault("single_pair" if count<=2 else "multiple_pairs",dict(count=0,before_max=0.,after_max=0.,before_over=0,after_over=0,station_change_max=0.,valid_count=0))
                g["count"]+=1
                for k in ("before","after"):
                    g[k+"_max"]=max(g[k+"_max"],z[k])
                    g[k+"_over"]+=int(z[k]>LIMIT)
                g["station_change_max"]=max(g["station_change_max"],z["station_change"])
                g["valid_count"]+=int(z["valid"])
            topology+=int(keys(pathobj.getCurrentPath(src.state))!=old)
    maximum=max(g["before_max"] for g in groups.values())
    over=sum(g["before_over"] for g in groups.values())
    return dict(synthetic=control,groups=groups,ordinary_max_mm=ordinary_max,topology_changes=topology,
                regression_pass=abs(maximum-8.42127737873162)<=.001 and over==28 and ordinary_max<=LIMIT,
                threshold_mm=LIMIT,dynamic_go=False)

if __name__=="__main__":
    try:
        print("OSN03E_AGGREGATE",json.dumps(run(),allow_nan=False))
    except (AttributeError,TypeError,NotImplementedError) as exc:
        print("OSN03E_FINAL",json.dumps(dict(status="UNAVAILABLE",stage=STAGE,symbol=SYMBOL,error_type=type(exc).__name__)))
    except Exception as exc:
        print("OSN03E_FINAL",json.dumps(dict(status="ERROR",stage=STAGE,symbol=SYMBOL,error_type=type(exc).__name__)))
        raise SystemExit(1)
