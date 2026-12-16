"""OSN03B: discriminate point-force interface failure from current-path projection."""
import hashlib
import json
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import numpy as np
from lab import osn01_native_static as x
from lab import osn03_virtual_work as b

STAGE="preflight"
F_LIMIT=1e-9
M_LIMIT=1e-8
P_LIMIT=1e-9

def reconstruct(points,body_ids):
    points=np.asarray(points,dtype=float)
    if points.ndim!=2 or points.shape[1]!=3 or len(points)!=len(body_ids) or len(points)<2 or not np.all(np.isfinite(points)):
        raise ValueError("PATH_INPUT")
    out=np.zeros_like(points)
    for i in range(len(points)-1):
        if body_ids[i]==body_ids[i+1]:
            continue
        d=points[i+1]-points[i]
        n=float(np.linalg.norm(d))
        if not np.isfinite(n) or n<=1e-12:
            raise ValueError("COINCIDENT_CROSS_BODY_STATIONS")
        f=d/n
        out[i]+=f
        out[i+1]-=f
    return out

def checked_arrays(src,base):
    src.assign(base)
    frames=[];lookup={};locals_=[];direct=[];legacy=[];ids=[];mids=[]
    stats=dict(point_world_delta_max_m=0.,legacy_station_delta_max_m=0.,
               legacy_direction_delta_max=0.,legacy_mapping_mismatches=0,
               cross_body_segments=0,wrapped_path_points=0,legacy_unavailable=0)
    for i,m in enumerate(src.muscles):
        path=m.getGeometryPath()
        # Copy vectors before another evaluation can invalidate wrapping caches.
        current=path.getCurrentPath(src.state)
        n=current.getSize()
        if n<2:
            raise ValueError("EMPTY_PATH")
        stations=[];points=[];keys=[];bodies=[];frame_indices=[]
        for j in range(n):
            point=current.get(j)
            frame=point.getParentFrame()
            key=frame.getAbsolutePathString()
            body=frame.findBaseFrame().getAbsolutePathString()
            if not key or not body:
                raise ValueError("EMPTY_FRAME")
            loc=b.v3(point.getLocation(src.state))
            pp,rr=b.transform(frame,src.state)
            ground=pp+rr@loc
            reported=b.v3(point.getLocationInGround(src.state))
            stats["point_world_delta_max_m"]=max(stats["point_world_delta_max_m"],float(np.linalg.norm(ground-reported)))
            if key not in lookup:
                lookup[key]=len(frames);frames.append(frame)
            stations.append(loc);points.append(ground);keys.append(key);bodies.append(body);frame_indices.append(lookup[key])
            stats["wrapped_path_points"]+=int(point.getConcreteClassName()=="PathWrapPoint")
        stations=np.array(stations);points=np.array(points)
        force=reconstruct(points,bodies)
        stats["cross_body_segments"]+=sum(a!=z for a,z in zip(bodies,bodies[1:]))
        # Compare legacy PFD independently; keep its actual positions even when
        # mapping differs, for a faithful balance report.
        try:
            arr=src.os.ArrayPointForceDirection()
            path.getPointForceDirections(src.state,arr)
            lf=[];lp=[];ll=[];lk=[]
            for j in range(arr.getSize()):
                item=arr.get(j)
                frame=item.frame()
                loc=b.v3(item.point())
                pp,rr=b.transform(frame,src.state)
                lf.append(b.v3(item.direction()))
                lp.append(pp+rr@loc);ll.append(loc);lk.append(frame.getAbsolutePathString())
            lf=np.array(lf);lp=np.array(lp);ll=np.array(ll)
            if len(lf)<2:
                raise ValueError("EMPTY_LEGACY")
            fb,mb=b.balance(lf,lp,np.zeros(len(lf),dtype=int),1)
            legacy.append((fb,mb))
            if lk!=keys or ll.shape!=stations.shape:
                stats["legacy_mapping_mismatches"]+=1
            else:
                stats["legacy_station_delta_max_m"]=max(stats["legacy_station_delta_max_m"],x.maxabs(ll-stations))
                stats["legacy_direction_delta_max"]=max(stats["legacy_direction_delta_max"],x.maxabs(lf-force))
        except (AttributeError,TypeError,NotImplementedError):
            stats["legacy_unavailable"]+=1
        locals_.extend(stations);direct.extend(force)
        ids.extend(frame_indices);mids.extend([i]*n)
    local=np.asarray(locals_);force=np.asarray(direct)
    ids=np.asarray(ids,dtype=int);mids=np.asarray(mids,dtype=int)
    p,r=b.frame_arrays(frames,src.state)
    points=b.station_positions(p,r,ids,local)
    df,dm=b.balance(force,points,mids)
    stats.update(direct_force_max_N=df,direct_moment_max_Nm=dm,
                 legacy_force_max_N=max((z[0] for z in legacy),default=0.),
                 legacy_moment_max_Nm=max((z[1] for z in legacy),default=0.),
                 legacy_force_failures=sum(z[0]>F_LIMIT for z in legacy),
                 legacy_moment_failures=sum(z[1]>M_LIMIT for z in legacy),
                 direct_balance_pass=bool(df<=F_LIMIT and dm<=M_LIMIT),
                 direct_frame_pass=bool(stats["point_world_delta_max_m"]<=P_LIMIT))
    return frames,local,force,ids,mids,stats

def measure(src,base):
    frames,local,force,ids,mids,stats=checked_arrays(src,base)
    if not (stats["direct_balance_pass"] and stats["direct_frame_pass"]):
        return None,None,stats
    results=[]
    for h in (1e-6,1e-5):
        cols=[]
        for k in x.KEYS:
            terms,_=x.stencil(base[k],*src.ranges[k],h)
            d=np.zeros_like(local)
            for off,coef in terms:
                q=dict(base);q[k]+=off*h
                src.assign(q)
                p,r=b.frame_arrays(frames,src.state)
                d+=coef*b.station_positions(p,r,ids,local)
            cols.append(b.project(force,d/(2*h),mids))
        results.append(x.finite(np.stack(cols,axis=-1),(80,4)))
    return *results,stats

def summarize_stats(rows):
    out={}
    for k in rows[0]:
        vals=[row[k] for row in rows]
        if k.endswith("_pass"):out[k]=all(vals)
        elif k.endswith("_max") or "_max_" in k:out[k]=max(vals)
        else:out[k]=sum(vals)
    return out

def run():
    global STAGE
    import opensim
    if "4.6" not in str(opensim.GetVersion()):raise ValueError("VERSION")
    path=Path(os.environ["PUBLIC_OPEN_MODEL_SOURCE_ROOT"])/"Models"/"Rajagopal"/(x.MODEL+".osim")
    raw=path.read_bytes()
    if len(raw)!=x.SIZE or hashlib.sha1(("blob "+str(len(raw))+"\0").encode()+raw).hexdigest()!=x.BLOB:
        raise ValueError("SOURCE_IDENTITY")
    root=ET.fromstring(raw)
    if root.findall(".//MovingPathPoint") or root.findall(".//ConditionalPathPoint"):
        raise ValueError("NON_FIXED_DECLARED_PATH")
    del root,raw
    STAGE="osn02_replay"
    b.replay()
    ref=x.Source(path);src=x.Source(path);rev=x.Source(path)
    if ref.names!=src.names or ref.mnames!=src.mnames or rev.names!=src.names or rev.mnames!=src.mnames:
        raise ValueError("SOURCE_MAPPING")
    poses=[dict(zip(x.KEYS,p)) for p in x.REGRESSION+x.FRESH]
    c=[];api=[]
    STAGE="reference"
    for base in poses:
        _,a,a10,z,_=ref.geometry(base)
        if np.mean(np.abs(a-a10)<=b.FD_LIMIT)<.99:raise ValueError("REFERENCE_FD")
        c.append(a);api.append(z)
    c=np.array(c);api=np.array(api)
    replay=b.metric(c,api)
    if abs(replay["max_mm"]-16.8097392718)>.001 or replay["over_0p1mm"]!=74:
        raise ValueError("REFERENCE_REPLAY")
    STAGE="direct_projection"
    fw=[measure(src,p) for p in poses]
    STAGE="reverse_projection"
    rv=list(reversed([measure(rev,p) for p in reversed(poses)]))
    stats=summarize_stats([t[2] for t in fw])
    revstats=summarize_stats([t[2] for t in rv])
    out=dict(osn02_replayed=True,states=12,muscles=80,api_vs_coupled_fd=replay,
             forward=stats,reverse=revstats,original_api_fd_gate_pass=False,dynamic_go=False)
    if not all(t[0] is not None for t in fw+rv):
        out.update(status="DIRECT_POINT_FRAME_OR_BALANCE_FAIL",independent_virtual_work=False)
        return out
    w,w10=np.array([t[0] for t in fw]),np.array([t[1] for t in fw])
    wr,wr10=np.array([t[0] for t in rv]),np.array([t[1] for t in rv])
    repeat=max(x.maxabs(w-wr),x.maxabs(w10-wr10))
    conv=min(float(np.mean(np.abs(w-w10)<=b.FD_LIMIT,axis=(1,2)).min()),
             float(np.mean(np.abs(wr-wr10)<=b.FD_LIMIT,axis=(1,2)).min()))
    fd=b.metric(w,c);ap=b.metric(w,api)
    out.update(status=b.classify(fd,ap,conv) if repeat<=b.FD_LIMIT else "DIRECT_HISTORY_FAIL",
        vw_vs_coupled_fd=fd,vw_vs_api=ap,vw_fd_min_agreement=conv,
        reverse_max_delta_m=repeat,independent_virtual_work=True)
    return out

def main():
    try:
        r=run()
        print("OSN03B_AGGREGATE",json.dumps(r,sort_keys=True,allow_nan=False))
        print("OSN03B_FINAL",r["status"],"no_dynamic_go")
        return 0
    except Exception as exc:
        known={"PATH_INPUT","COINCIDENT_CROSS_BODY_STATIONS","EMPTY_PATH","EMPTY_FRAME","EMPTY_LEGACY","VERSION",
               "SOURCE_IDENTITY","NON_FIXED_DECLARED_PATH","SOURCE_MAPPING","REFERENCE_FD","REFERENCE_REPLAY",
               "FRAME_ROTATION","NONFINITE_OR_SHAPE","REALIZED_STATE_CONTRACT","PROJECTION_DOMAIN","PROJECTION_SHAPE"}
        print("OSN03B_FINAL",json.dumps(dict(status="ERROR",stage=STAGE,error_type=type(exc).__name__,
             reason=str(exc) if str(exc) in known else "UNCLASSIFIED")))
        return 1
if __name__=="__main__":
    sys.exit(main())
