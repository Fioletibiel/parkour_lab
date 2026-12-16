"""OSN03: independent virtual work projection, no integration or converter."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import numpy as np
from lab import osn01_native_static as x
from lab import osn02_chain as b2

STAGE="preflight"
ARM_LIMIT=1e-4
FD_LIMIT=1e-6

class BindingUnavailable(RuntimeError):
    pass

def v3(v):
    return x.finite([float(v.get(k)) for k in range(3)],(3,))

def transform(frame,state):
    t=frame.getTransformInGround(state)
    p=v3(t.p())
    r=x.finite([[float(t.R().get(i,j)) for j in range(3)] for i in range(3)],(3,3))
    if x.maxabs(r.T@r-np.eye(3))>1e-9 or abs(np.linalg.det(r)-1)>1e-9:
        raise ValueError("FRAME_ROTATION")
    return p,r

def station_positions(p,r,frame_ids,local):
    return p[frame_ids]+np.einsum("nij,nj->ni",r[frame_ids],local)

def project(forces,derivative,muscle_ids,n=80):
    if forces.shape!=derivative.shape or forces.ndim!=2 or forces.shape[1]!=3 or muscle_ids.shape!=(len(forces),):
        raise ValueError("PROJECTION_SHAPE")
    if not np.all(np.isfinite(forces)) or not np.all(np.isfinite(derivative)) or np.any(muscle_ids<0) or np.any(muscle_ids>=n):
        raise ValueError("PROJECTION_DOMAIN")
    return np.bincount(muscle_ids,weights=np.einsum("ij,ij->i",forces,derivative),minlength=n)

def balance(forces,points,muscle_ids,n=80):
    if forces.shape!=points.shape or not np.all(np.isfinite(points)):
        raise ValueError("BALANCE_SHAPE")
    net=np.zeros((n,3));moment=np.zeros((n,3))
    np.add.at(net,muscle_ids,forces)
    np.add.at(moment,muscle_ids,np.cross(points,forces))
    return float(np.max(np.linalg.norm(net,axis=1))),float(np.max(np.linalg.norm(moment,axis=1)))

def capture(src,base):
    # The PFD array owns pointers only in this short-lived process. Copy
    # directions and local stations immediately; no model data are exported.
    src.assign(base)
    frames=[];lookup={};local=[];directions=[];ids=[];mids=[]
    consistency=0.
    if not hasattr(src.os,"ArrayPointForceDirection"):
        raise BindingUnavailable("array_binding_missing")
    for i,m in enumerate(src.muscles):
        try:
            path=m.getGeometryPath()
            arr=src.os.ArrayPointForceDirection()
            path.getPointForceDirections(src.state,arr)
            n=arr.getSize()
        except (AttributeError,TypeError,NotImplementedError):
            raise BindingUnavailable("point_force_binding_unavailable") from None
        if n<2:
            raise ValueError("EMPTY_POINT_FORCE_PATH")
        for j in range(n):
            try:
                item=arr.get(j)
                frame=item.frame()
                point=item.point()
                direction=item.direction()
                key=frame.getAbsolutePathString()
                pp,rr=transform(frame,src.state)
                loc=v3(point)
                world=v3(frame.findStationLocationInGround(src.state,point))
            except (AttributeError,TypeError,NotImplementedError):
                raise BindingUnavailable("point_force_or_frame_accessor_unavailable") from None
            if not key:
                raise ValueError("EMPTY_FRAME_PATH")
            consistency=max(consistency,x.maxabs(world-(pp+rr@loc)))
            if key not in lookup:
                lookup[key]=len(frames);frames.append(frame)
            ids.append(lookup[key]);mids.append(i)
            local.append(loc);directions.append(v3(direction))
    local=np.asarray(local);directions=np.asarray(directions)
    ids=np.asarray(ids,dtype=int);mids=np.asarray(mids,dtype=int)
    if consistency>1e-9:
        raise ValueError("STATION_TRANSFORM_MISMATCH")
    p,r=frame_arrays(frames,src.state)
    points=station_positions(p,r,ids,local)
    f,t=balance(directions,points,mids)
    if f>1e-9 or t>1e-8:
        raise ValueError("UNIT_TENSION_BALANCE")
    return frames,local,directions,ids,mids,dict(force=f,moment=t,station=consistency)

def frame_arrays(frames,state):
    ts=[transform(frame,state) for frame in frames]
    return np.stack([t[0] for t in ts]),np.stack([t[1] for t in ts])

def measure(src,base):
    frames,local,forces,ids,mids,checks=capture(src,base)
    results=[]
    for h in (1e-6,1e-5):
        columns=[]
        for k in x.KEYS:
            terms,_=x.stencil(base[k],*src.ranges[k],h)
            displacement=np.zeros_like(local)
            for off,coef in terms:
                q=dict(base);q[k]+=off*h
                src.assign(q)
                p,r=frame_arrays(frames,src.state)
                displacement+=coef*station_positions(p,r,ids,local)
            columns.append(project(forces,displacement/(2*h),mids))
        results.append(x.finite(np.stack(columns,axis=-1),(80,4)))
    return results[0],results[1],checks

def metric(a,b):
    if a.shape!=b.shape or a.shape!=(12,80,4) or not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("METRIC_SHAPE")
    delta=np.abs(a-b)
    return dict(max_mm=float(delta.max()*1000),rms_mm=float(np.sqrt(np.mean(delta**2))*1000),
                over_0p1mm=int(np.count_nonzero(delta>ARM_LIMIT)))

def classify(fd,api,convergence):
    if convergence<.99:
        return "VIRTUAL_WORK_FD_CONVERGENCE_FAIL"
    f=fd["over_0p1mm"]==0;a=api["over_0p1mm"]==0
    return "SUPPORTS_BOTH" if f and a else "SUPPORTS_COUPLED_FD_ONLY" if f else "SUPPORTS_API_ONLY" if a else "SUPPORTS_NEITHER"

def replay():
    stream=io.StringIO()
    with contextlib.redirect_stdout(stream):
        b2.run()
    lines=[line for line in stream.getvalue().splitlines() if line.startswith("OSN02_AGGREGATE ")]
    if len(lines)!=1:
        raise ValueError("OSN02_REPLAY_MISSING")
    r=json.loads(lines[0].split(" ",1)[1])
    if not r["replay"] or not r["chain_pass"] or r["convergence"]<.99:
        raise ValueError("OSN02_REPLAY_FAIL")
    return r

def run():
    global STAGE
    import opensim
    if "4.6" not in str(opensim.GetVersion()):
        raise ValueError("VERSION")
    path=Path(os.environ["PUBLIC_OPEN_MODEL_SOURCE_ROOT"])/"Models"/"Rajagopal"/(x.MODEL+".osim")
    raw=path.read_bytes()
    if len(raw)!=x.SIZE or hashlib.sha1(("blob "+str(len(raw))+"\0").encode()+raw).hexdigest()!=x.BLOB:
        raise ValueError("SOURCE_IDENTITY")
    root=ET.fromstring(raw)
    if root.findall(".//MovingPathPoint") or root.findall(".//ConditionalPathPoint"):
        raise ValueError("NON_FIXED_DECLARED_PATH")
    del root,raw
    STAGE="osn02_replay"
    r=replay()
    STAGE="projection"
    src=x.Source(path)
    c=[];api=[];vw=[];vw10=[];checks=[]
    try:
        for pose in x.REGRESSION+x.FRESH:
            base=dict(zip(x.KEYS,pose))
            _,a,a10,b,_=src.geometry(base)
            if np.mean(np.abs(a-a10)<=FD_LIMIT)<.99:
                raise ValueError("COUPLED_FD_CONVERGENCE")
            w,w10,ch=measure(src,base)
            c.append(a);api.append(b);vw.append(w);vw10.append(w10);checks.append(ch)
    except BindingUnavailable as exc:
        return dict(status="UNAVAILABLE",reason=str(exc),osn02_replayed=True,
                    independent_virtual_work=False,dynamic_go=False,completed_states=len(c))
    c,api,vw,vw10=map(np.asarray,(c,api,vw,vw10))
    STAGE="aggregation"
    replay_api=metric(c,api)
    if abs(replay_api["max_mm"]-16.8097392718)>.001 or replay_api["over_0p1mm"]!=74:
        raise ValueError("OSN01_API_REPLAY")
    fd=metric(vw,c);ap=metric(vw,api)
    conv=float(np.mean(np.abs(vw-vw10)<=FD_LIMIT,axis=(1,2)).min())
    return dict(status=classify(fd,ap,conv),osn02_replayed=True,states=12,muscles=80,
        samples=3840,vw_vs_coupled_fd=fd,vw_vs_api=ap,api_vs_coupled_fd=replay_api,
        vw_fd_min_agreement=conv,vw_h_10h_max_mm=x.maxabs(vw-vw10)*1000,
        unit_tension_net_force_max_N=max(z["force"] for z in checks),
        unit_tension_net_moment_max_Nm=max(z["moment"] for z in checks),
        station_transform_max_m=max(z["station"] for z in checks),
        max_qerr=src.max_qerr,max_q_delta=src.max_qdelta,
        independent_virtual_work=True,original_api_fd_gate_pass=False,dynamic_go=False)

def main():
    try:
        out=run()
        print("OSN03_AGGREGATE",json.dumps(out,sort_keys=True,allow_nan=False))
        print("OSN03_FINAL",out["status"],"no_dynamic_go")
        return 0
    except Exception as exc:
        allowed={"NONFINITE_OR_SHAPE","FRAME_ROTATION","PROJECTION_SHAPE","PROJECTION_DOMAIN","BALANCE_SHAPE",
                 "EMPTY_POINT_FORCE_PATH","EMPTY_FRAME_PATH","STATION_TRANSFORM_MISMATCH","UNIT_TENSION_BALANCE",
                 "METRIC_SHAPE","OSN02_REPLAY_MISSING","OSN02_REPLAY_FAIL","VERSION","SOURCE_IDENTITY","NON_FIXED_DECLARED_PATH",
                 "COUPLED_FD_CONVERGENCE","OSN01_API_REPLAY","REALIZED_STATE_CONTRACT","PATH_LENGTH","SOURCE_RANGE","LOCKED_COORD"}
        reason=str(exc) if str(exc) in allowed else "UNCLASSIFIED"
        print("OSN03_FINAL",json.dumps(dict(status="ERROR",stage=STAGE,error_type=type(exc).__name__,reason=reason)))
        return 1
if __name__=="__main__":
    sys.exit(main())
