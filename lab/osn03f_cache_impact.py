"""OSN03F: length and unit-tension force impact, not a solver fix."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from lab import osn01_native_static as x
from lab import osn03_virtual_work as b
from lab import osn03e_intrastate_cache as e

LIMIT=1e-4
STAGE="preflight"
SYMBOL=""

def call(obj,name,*args):
    global SYMBOL
    SYMBOL=name
    return getattr(obj,name)(*args)

def vec(v):
    return np.array([float(v.get(i)) for i in range(v.size())])

def spatial(v):
    return np.stack([b.v3(v.get(i)) for i in (0,1)])

def segment_length(world,ids,arcs):
    # The second point of each adjacent same-wrap pair stores the surface arc.
    n=len(ids)
    if n<2 or world.shape!=(n,3) or len(arcs)!=n:
        raise ValueError("PATH_SHAPE")
    total=0.;pairs=0;used=set()
    for i in range(1,n):
        if ids[i] is not None and ids[i]==ids[i-1]:
            if i-1 in used or i in used or not np.isfinite(arcs[i]) or arcs[i]<=0:
                raise ValueError("INVALID_ARC_PAIR")
            total+=arcs[i];pairs+=1;used.update((i-1,i))
        else:
            total+=float(np.linalg.norm(world[i]-world[i-1]))
    if 2*pairs!=sum(k is not None for k in ids):
        raise ValueError("UNPAIRED_WRAP_POINT")
    if not np.isfinite(total) or total<=0:raise ValueError("INVALID_LENGTH")
    return total,pairs

def snapshot(g,s,osim):
    current=call(g,"getCurrentPath",s)
    keys=[];ids=[];arcs=[];local=[];world=[];direct=[];points=[]
    for j in range(current.getSize()):
        p=current.get(j);f=p.getParentFrame()
        kind=p.getConcreteClassName()
        keys.append((kind,p.getName(),f.getAbsolutePathString()))
        q=b.v3(p.getLocation(s));w=b.v3(p.getLocationInGround(s))
        t,r=b.transform(f,s)
        local.append(q);world.append(w);direct.append(t+r@q)
        if kind=="PathWrapPoint":
            p=call(osim.PathWrapPoint,"safeDownCast",p)
            wo=call(p,"getWrapObject")
            if wo is None:raise ValueError("WRAP_OBJECT_MISSING")
            ids.append((f.getAbsolutePathString(),call(wo,"getAbsolutePathString")))
            arcs.append(float(call(p,"getWrapLength",s)))
            points.append(p)
        else:
            ids.append(None);arcs.append(0.)
    # Never retain mutable wrapper views of points' coordinates.
    local,world,direct=map(np.asarray,(local,world,direct))
    if not all(np.all(np.isfinite(v)) for v in (local,world,direct,arcs)):
        raise ValueError("NONFINITE_PATH")
    length,pairs=segment_length(world,ids,arcs)
    reported=float(call(g,"getLength",s))
    if not np.isfinite(reported) or reported<=0:raise ValueError("REPORTED_LENGTH")
    return dict(keys=keys,ids=ids,arcs=np.array(arcs),local=local,world=world,direct=direct,
                segment=length,pairs=pairs,reported=reported,points=points)

def unchanged(a,z,compare_world=False):
    if a["keys"]!=z["keys"] or a["ids"]!=z["ids"] or a["pairs"]!=z["pairs"]:
        raise ValueError("TOPOLOGY_CHANGED")
    for k in ("arcs","local","direct")+(("world",) if compare_world else ()):
        if np.max(np.abs(a[k]-z[k]))>1e-10:raise ValueError("STATION_OR_ARC_CHANGED")

def read_force(g,s,osim,nb):
    bs=osim.VectorOfSpatialVec(nb,osim.SpatialVec(osim.Vec3(0),osim.Vec3(0)))
    us=osim.Vector(s.getNU(),0.)
    call(g,"addInEquivalentForces",s,1.,bs,us)
    a=np.stack([spatial(bs.get(i)) for i in range(nb)])
    z=vec(us)
    return x.finite(a,(nb,2,3)),x.finite(z,(s.getNU(),))

def body_velocity_basis(src,base,h):
    nb=src.model.getNumBodies()+1
    bodies=src.model.getBodySet()
    frames=[src.model.getGround()]+[bodies.get(i) for i in range(bodies.getSize())]
    idx=[int(call(f,"getMobilizedBodyIndex")) for f in frames]
    if sorted(idx)!=list(range(nb)):raise ValueError("BODY_INDEX_MAP")
    out=[];u=[];qerr=0.;uerr=0.
    for k in x.KEYS:
        terms,_=x.stencil(base[k],*src.ranges[k],h)
        rates=np.zeros(len(src.names))
        for off,coef in terms:
            q=dict(base);q[k]+=off*h
            vals=src.assign(q)
            rates+=coef*np.array([vals[n] for n in src.names])
        rates/=2*h
        src.assign(base)
        for n,v in zip(src.names,rates):
            c=src.coords[n]
            if c.getLocked(src.state):
                if abs(v)>1e-8:raise ValueError("LOCKED_RATE")
            else:c.setSpeedValue(src.state,float(v))
        src.model.realizeVelocity(src.state)
        s=src.state
        actual=np.array([float(call(src.coords[n],"getQDotValue",s)) for n in src.names])
        qerr=max(qerr,float(np.max(np.abs(actual-rates))))
        err=call(s,"getUErr")
        uerr=max(uerr,max((abs(float(err.get(j))) for j in range(err.size())),default=0.))
        if max(qerr,uerr)>1e-8 or not np.all(np.isfinite(actual)):
            raise ValueError("VELOCITY_CONSTRAINT")
        v=np.zeros((nb,2,3))
        for i,f in zip(idx,frames):v[i]=spatial(call(f,"getVelocityInGround",s))
        out.append(x.finite(v,(nb,2,3)))
        u.append(x.finite(vec(s.getU()),(s.getNU(),)))
    return np.stack(out),np.stack(u),qerr,uerr

def projected(bs,us,basis):
    v,u,_,_=basis
    return np.stack((np.einsum("bij,abij->a",bs,v),u@us))

def fixture(o,moving):
    # Exact lever and moving anchor: signed spatial, mobility, total.
    m=o.Model()
    m.setGravity(o.Vec3(0))
    body=o.Body("rotor",1,o.Vec3(0),o.Inertia(1))
    j=o.PinJoint("hinge",m.getGround(),body)
    m.addBody(body);m.addJoint(j)
    c=j.updCoordinate();c.setName("angle")
    a=o.PathActuator();a.setName("unit_tension")
    if moving:
        p=o.MovingPathPoint();p.setName("anchor");p.setParentFrame(m.getGround())
        for axis in "XYZ":getattr(p,"set"+axis+"Coordinate")(c)
        p.set_x_location(o.Constant(.1));p.set_y_location(o.LinearFunction(.03,.2));p.set_z_location(o.Constant(0))
        a.updGeometryPath().updPathPointSet().adoptAndAppend(p);p.thisown=False
    else:a.addNewPathPoint("anchor",m.getGround(),o.Vec3(.1,.2,0))
    a.addNewPathPoint("tip",body,o.Vec3(.1,0,0))
    m.addForce(a);m.finalizeConnections();s=m.initSystem()
    c.setValue(s,0.);c.setSpeedValue(s,1.);m.realizeVelocity(s)
    f,u=read_force(a.getGeometryPath(),s,o,2)
    v=np.zeros((1,2,2,3))
    for fr in (m.getGround(),body):
        v[0,int(call(fr,"getMobilizedBodyIndex"))]=spatial(call(fr,"getVelocityInGround",s))
    p=projected(f,u,(v,vec(s.getU())[None,:],0.,0.))[:,0]
    want=np.array([.1,-.03 if moving else 0.])
    if max(np.max(np.abs(p-want)),abs(p.sum()-want.sum()))>1e-7:
        raise ValueError("SYNTHETIC_PROJECTION")
    return {"spatial_mm":float(p[0]*1000),"mobility_mm":float(p[1]*1000),"total_mm":float(p.sum()*1000)}

def stat(g,k,z,limit=None):
    a=np.asarray(z,dtype=float)
    if a.size==0 or not np.all(np.isfinite(a)):raise ValueError("NONFINITE_METRIC")
    v=g.setdefault(k,dict(n=0,signed_min=float("inf"),signed_max=float("-inf"),max_abs=0.,over=0))
    v["n"]+=a.size;v["signed_min"]=min(v["signed_min"],float(a.min()))
    v["signed_max"]=max(v["signed_max"],float(a.max()))
    v["max_abs"]=max(v["max_abs"],float(np.max(np.abs(a))))
    if limit is not None:v["over"]+=int(np.count_nonzero(np.abs(a)>limit))

def run():
    global STAGE
    import opensim as o
    if "4.6" not in str(o.GetVersion()):raise ValueError("VERSION")
    STAGE="synthetic"
    controls=[fixture(o,k) for k in (False,True)]
    STAGE="source_identity"
    path=Path(os.environ["PUBLIC_OPEN_MODEL_SOURCE_ROOT"])/"Models"/"Rajagopal"/(x.MODEL+".osim")
    raw=path.read_bytes()
    if len(raw)!=x.SIZE or hashlib.sha1(("blob "+str(len(raw))+"\0").encode()+raw).hexdigest()!=x.BLOB:
        raise ValueError("SOURCE_IDENTITY")
    del raw
    STAGE="source_scan"
    groups={};before_over=after_over=ordinary_over=0;before_max=after_max=0.
    convergence_n=convergence_ok=0;velocity_qerr=velocity_uerr=0.
    for pose in x.REGRESSION+x.FRESH:
        base=dict(zip(x.KEYS,pose))
        # Two independent nominal source instances; one separate velocity probe.
        a,z,v=(x.Source(path) for _ in range(3))
        a.assign(base);z.assign(base)
        STAGE="velocity_basis"
        basis=[body_velocity_basis(v,base,h) for h in (1e-6,1e-5)]
        velocity_qerr=max(velocity_qerr,*[q[2] for q in basis])
        velocity_uerr=max(velocity_uerr,*[q[3] for q in basis])
        STAGE="source_scan"
        for ma,mz in zip(a.muscles,z.muscles):
            ga,gz=ma.getGeometryPath(),mz.getGeometryPath()
            aa=snapshot(ga,a.state,o)
            zz=snapshot(gz,z.state,o)
            unchanged(aa,zz,True)
            if abs(aa["reported"]-zz["reported"])>1e-10:raise ValueError("FRESH_LENGTH_MISMATCH")
            for p in zz["points"]:call(p,"markCacheVariableInvalid",z.state,"location")
            bb=snapshot(gz,z.state,o)
            unchanged(zz,bb)
            for i,k in enumerate(aa["ids"]):
                pre=float(np.linalg.norm(aa["world"][i]-aa["direct"][i]))
                post=float(np.linalg.norm(bb["world"][i]-bb["direct"][i]))
                if k is None:ordinary_over+=int(max(pre,post)>LIMIT)
                else:
                    before_over+=int(pre>LIMIT);after_over+=int(post>LIMIT)
                    before_max=max(before_max,pre);after_max=max(after_max,post)
            nb=a.model.getNumBodies()+1
            f0,u0=read_force(ga,a.state,o,nb)
            f1,u1=read_force(gz,z.state,o,nb)
            # Guard against force readout unexpectedly rebuilding the path.
            for old,g,s in ((aa,ga,a.state),(bb,gz,z.state)):
                new=snapshot(g,s,o);unchanged(old,new,True)
                if abs(old["reported"]-new["reported"])>1e-10:raise ValueError("FORCE_CHANGED_LENGTH")
            d=f1-f0;du=u1-u0
            name=("none" if aa["pairs"]==0 else "single" if aa["pairs"]==1 else "multiple")
            g=groups.setdefault(name,{"paths":0})
            g["paths"]+=1
            stat(g,"reported_minus_raw_sum_mm",1000*(aa["reported"]-aa["segment"]),.1)
            stat(g,"reported_minus_refreshed_sum_mm",1000*(bb["reported"]-bb["segment"]),.1)
            stat(g,"refreshed_minus_raw_sum_mm",1000*(bb["segment"]-aa["segment"]),.1)
            stat(g,"reported_change_mm",1000*(bb["reported"]-aa["reported"]),.1)
            stat(g,"body_torque_delta_Nm",d[:,0,:]);stat(g,"body_force_delta_N",d[:,1,:])
            stat(g,"mobility_delta_generalized",du)
            arms=[projected(d,du,q) for q in basis]
            for label,ar in (("spatial",arms[0][0]),("mobility",arms[0][1]),("total",arms[0].sum(axis=0))):
                stat(g,label+"_delta_mm",1000*ar,.1)
            dif=np.abs(arms[0]-arms[1]);total_dif=np.abs(arms[0].sum(axis=0)-arms[1].sum(axis=0))
            convergence_n+=dif.size+total_dif.size
            convergence_ok+=int(np.count_nonzero(dif<=1e-6)+np.count_nonzero(total_dif<=1e-6))
    regression=before_over==28 and after_over==0 and ordinary_over==0 and abs(before_max*1000-8.42127737873162)<=.001
    return dict(controls=controls,groups=groups,states=12,muscles=80,wrap_before_over=before_over,
                wrap_after_over=after_over,ordinary_over=ordinary_over,wrap_before_max_mm=1000*before_max,
                wrap_after_max_mm=1000*after_max,regression_pass=regression,topology_changes=0,
                max_qdot_error=velocity_qerr,max_uerr=velocity_uerr,convergence=convergence_ok/convergence_n,
                threshold_mm=.1,dynamic_go=False)

if __name__=="__main__":
    try:print("OSN03F_AGGREGATE",json.dumps(run(),allow_nan=False))
    except (AttributeError,TypeError,NotImplementedError) as exc:
        print("OSN03F_FINAL",json.dumps(dict(status="UNAVAILABLE",stage=STAGE,symbol=SYMBOL,error_type=type(exc).__name__)))
        raise SystemExit(1)
    except Exception as exc:
        msg=str(exc)
        safe=msg if msg.isupper() and msg.replace("_","").isalpha() and len(msg)<60 else ""
        print("OSN03F_FINAL",json.dumps(dict(status="ERROR",stage=STAGE,symbol=SYMBOL,error_type=type(exc).__name__,reason=safe)))
        raise SystemExit(1)
