"""OSN01: native OpenSim static numerical contract, no converter or time integration.

Public source files remain ephemeral. Report only fixed aggregates.
"""
import json
import os
from pathlib import Path
import sys
import hashlib
import numpy as np

MODEL="RajagopalLaiUhlrich2023"
BLOB="d296dff62a1340a895dfe3a9ae8be03895b2e9f1"
SIZE=922865
KEYS=("hip_flexion_l","hip_flexion_r","knee_angle_l","knee_angle_r")
REGRESSION=((0,0,0,0),(.35,.40,.30,.45),(1.10,1.20,1.10,1.20),
            (1.35,1.50,1.60,1.80),(1.10,1.25,2.20,2.15),(1.45,1.60,2.30,2.35))
FRESH=((.32,.41,.61,.74),(.74,.61,1.31,1.48),(1.01,1.13,1.78,1.92),
       (1.38,1.27,2.12,2.04),(1.53,1.34,2.29,2.17),(1.12,1.47,2.03,2.32))
ACT=(0.,.25,.5,1.)
N=80
STAGE="preflight"

def finite(x,shape):
    x=np.asarray(x,dtype=float)
    if x.shape!=shape or not np.all(np.isfinite(x)):
        raise ValueError("NONFINITE_OR_SHAPE")
    return x

def maxabs(x):
    return float(np.max(np.abs(x)))

def stencil(q,lo,hi,h):
    if not np.all(np.isfinite([q,lo,hi,h])) or h<=0 or not lo<=q<=hi:
        raise ValueError("INVALID_STENCIL")
    if q-h>=lo and q+h<=hi:
        return ((-1,-1),(1,1)),False
    if q+2*h<=hi:
        return ((0,-3),(1,4),(2,-1)),True
    if q-2*h>=lo:
        return ((0,3),(-1,-4),(-2,1)),True
    raise ValueError("INSUFFICIENT_RANGE")

def signed_arm(lengths,base,key,lo,hi,h):
    terms,one=stencil(base[key],lo,hi,h)
    values=[]
    for offset,coefficient in terms:
        p=dict(base);p[key]+=offset*h
        values.append(coefficient*lengths(p))
    return -sum(values)/(2*h),one

def compare_moments(force,a,b):
    f=np.asarray(force);a=np.asarray(a);b=np.asarray(b)
    if f.ndim!=3 or a.shape!=b.shape or a.shape!=(f.shape[1],f.shape[2],4):
        raise ValueError("MOMENT_SHAPE")
    if not all(np.all(np.isfinite(x)) for x in (f,a,b)) or np.any(f<0):
        raise ValueError("MOMENT_INPUT")
    d=np.sum(f[:,:,:,None]*(a-b)[None,:,:,:],axis=2)
    z=np.einsum("apm,pmj->apj",f,a)-np.einsum("apm,pmj->apj",f,b)
    identity=maxabs(d-z)
    return dict(identity_max_Nm=identity,by_coordinate={
        k:dict(max_abs_Nm=maxabs(d[:,:,j]),rms_Nm=float(np.sqrt(np.mean(d[:,:,j]**2))))
        for j,k in enumerate(KEYS)})

class Source:
    def __init__(self,path):
        import opensim
        self.os=opensim
        self.model=opensim.Model(str(path))
        self.state=self.model.initSystem()
        cs=self.model.getCoordinateSet()
        self.names=[cs.get(i).getName() for i in range(cs.getSize())]
        self.coords={k:cs.get(k) for k in self.names}
        self.defaults={k:float(self.coords[k].getDefaultValue()) for k in self.names}
        muscles=self.model.getMuscles()
        self.muscles=[muscles.get(i) for i in range(muscles.getSize())]
        self.mnames=[m.getName() for m in self.muscles]
        bodies=self.model.getBodySet()
        if (len(self.muscles),bodies.getSize(),self.model.getJointSet().getSize(),len(self.names))!=(80,22,22,39):
            raise ValueError("SOURCE_TOPOLOGY")
        if abs(sum(bodies.get(i).getMass() for i in range(bodies.getSize()))-75.337)>1e-5:
            raise ValueError("SOURCE_MASS")
        if len(set(self.names))!=39 or len(set(self.mnames))!=80 or not set(KEYS)<=set(self.names):
            raise ValueError("SOURCE_NAMES")
        self.ranges={k:(float(self.coords[k].getRangeMin()),float(self.coords[k].getRangeMax())) for k in KEYS}
        self.couplers=[]
        constraints=self.model.getConstraintSet()
        for i in range(constraints.getSize()):
            cc=opensim.CoordinateCouplerConstraint.safeDownCast(constraints.get(i))
            if cc is None:
                raise ValueError("UNSUPPORTED_CONSTRAINT")
            if cc.get_isEnforced():
                ind=cc.getIndependentCoordinateNames()
                self.couplers.append((cc.getDependentCoordinateName(),[ind.get(j) for j in range(ind.getSize())],cc))
        deps=[d for d,_,_ in self.couplers]
        if len(deps)!=len(set(deps)) or set(deps)&set(KEYS):
            raise ValueError("COUPLER_MAPPING")
        self.fmax=finite([m.getMaxIsometricForce() for m in self.muscles],(N,))
        if np.any(self.fmax<=0):
            raise ValueError("FMAX")
        self.minfiber=finite([getattr(opensim,m.getConcreteClassName()).safeDownCast(m).getMinimumFiberLength()
                              for m in self.muscles],(N,))
        self.max_qerr=0.;self.max_qdelta=0.;self.max_speed=0.

    def assign(self,base):
        vals=dict(self.defaults);vals.update(base)
        for k in KEYS:
            lo,hi=self.ranges[k]
            if not np.isfinite(vals[k]) or not lo-1e-12<=vals[k]<=hi+1e-12:
                raise ValueError("SOURCE_RANGE")
        # Topological order, independent of source constraint set ordering.
        pending=list(self.couplers)
        while pending:
            deps={d for d,_,_ in pending}
            ready=[item for item in pending if not set(item[1])&deps]
            if not ready:
                raise ValueError("COUPLER_CYCLE")
            for dep,ind,cc in ready:
                v=self.os.Vector(len(ind),0.)
                for j,k in enumerate(ind):v.set(j,vals[k])
                vals[dep]=float(cc.getFunction().calcValue(v))
                pending.remove((dep,ind,cc))
        if not np.all(np.isfinite(list(vals.values()))):
            raise ValueError("COUPLED_NONFINITE")
        for k in self.names:
            c=self.coords[k]
            if c.getLocked(self.state):
                if abs(c.getValue(self.state)-vals[k])>1e-10:
                    raise ValueError("LOCKED_COORD")
            else:
                c.setValue(self.state,vals[k],False)
                c.setSpeedValue(self.state,0.)
        self.model.realizeVelocity(self.state)
        self.check(vals)
        return vals

    def check(self,vals):
        eq=self.state.getQErr()
        qerr=max((abs(float(eq.get(i))) for i in range(eq.size())),default=0.)
        actual=finite([self.coords[k].getValue(self.state) for k in self.names],(39,))
        speed=finite([self.coords[k].getSpeedValue(self.state) for k in self.names],(39,))
        delta=maxabs(actual-np.array([vals[k] for k in self.names]))
        if not np.isfinite(qerr) or max(qerr,delta,maxabs(speed))>1e-9:
            raise ValueError("REALIZED_STATE_CONTRACT")
        self.max_qerr=max(self.max_qerr,qerr)
        self.max_qdelta=max(self.max_qdelta,delta)
        self.max_speed=max(self.max_speed,maxabs(speed))

    def lengths(self,base):
        self.assign(base)
        l=finite([m.getLength(self.state) for m in self.muscles],(N,))
        if np.any(l<=0):
            raise ValueError("PATH_LENGTH")
        return l

    def geometry(self,base):
        l=self.lengths(base)
        arrays=[];ones=0
        for h in (1e-6,1e-5):
            out=[]
            for k in KEYS:
                arm,one=signed_arm(self.lengths,base,k,*self.ranges[k],h)
                out.append(arm);ones+=int(one)
            arrays.append(finite(np.stack(out,axis=-1),(N,4)))
        vals=self.assign(base)
        api=finite([[m.computeMomentArm(self.state,self.coords[k]) for k in KEYS] for m in self.muscles],(N,4))
        self.model.realizeVelocity(self.state)
        self.check(vals)
        return l,arrays[0],arrays[1],api,ones

    def forces(self,base,activation):
        vals=self.assign(base)
        for m in self.muscles:m.setActivation(self.state,activation)
        self.model.equilibrateMuscles(self.state)
        self.model.realizeDynamics(self.state)
        self.check(vals)
        f=finite([m.getTendonForce(self.state) for m in self.muscles],(N,))
        fiber=finite([m.getFiberForceAlongTendon(self.state) for m in self.muscles],(N,))
        held=finite([m.getActivation(self.state) for m in self.muscles],(N,))
        length=finite([m.getFiberLength(self.state) for m in self.muscles],(N,))
        if np.any(f<0) or np.any(held<0) or np.any(held>1) or np.any(length<=0):
            raise ValueError("FORCE_ACTIVATION_DOMAIN")
        return f,held,np.abs(f-fiber)/self.fmax,int(np.count_nonzero(length<=self.minfiber))

def measure(src,reverse=False):
    poses=[dict(zip(KEYS,p)) for p in REGRESSION+FRESH]
    L=np.empty((12,N));fd=np.empty((12,N,4));fd10=np.empty_like(fd);api=np.empty_like(fd)
    F=np.empty((4,12,N));held=np.empty_like(F);res=np.empty_like(F)
    ones=clamped=0
    for p in (range(11,-1,-1) if reverse else range(12)):
        L[p],fd[p],fd10[p],api[p],n=src.geometry(poses[p]);ones+=n
        for a in (range(3,-1,-1) if reverse else range(4)):
            F[a,p],held[a,p],res[a,p],c=src.forces(poses[p],ACT[a]);clamped+=c
    return dict(L=L,fd=fd,fd10=fd10,api=api,F=F,held=held,res=res,ones=ones,clamped=clamped)

def aggregate(a,b,fmax):
    fd_min=min(float(np.mean(np.abs(x["fd"]-x["fd10"])<=1e-6,axis=(1,2)).min()) for x in (a,b))
    api_error=max(maxabs(x["api"]-x["fd"]) for x in (a,b))
    over=max(int(np.count_nonzero(np.abs(x["api"]-x["fd"])>1e-4)) for x in (a,b))
    eq=max(float(x["res"].max()) for x in (a,b))
    eq_over=max(int(np.count_nonzero(x["res"]>1e-6)) for x in (a,b))
    history_geom=max(maxabs(a[k]-b[k]) for k in ("L","fd","fd10","api"))
    history_force=maxabs((a["F"]-b["F"])/fmax)
    history_held=maxabs(a["held"]-b["held"])
    moments=compare_moments(a["F"],a["api"],a["fd"])
    reverse_moments=compare_moments(b["F"],b["api"],b["fd"])
    gates=dict(fd=fd_min>=.99,api=api_error<=1e-4,equilibrium=eq<=1e-6,
               history_geometry=history_geom<=1e-6,history_force=history_force<=1e-5,
               history_held=history_held<=1e-8,
               moment_identity=max(moments["identity_max_Nm"],reverse_moments["identity_max_Nm"])<=1e-8)
    return dict(gates=gates,contract_pass=all(gates.values()),states=12,muscles=80,
                force_samples_per_order=3840,fd_min_agreement=fd_min,api_fd_max_mm=api_error*1000,
                api_fd_over_0p1mm=over,equilibrium_max_fraction_fmax=eq,equilibrium_over_limit=eq_over,
                history_geometry_max_m=history_geom,history_force_max_fraction_fmax=history_force,
                history_held_max=history_held,requested_held_max=max(maxabs(x["held"]-np.array(ACT)[:,None,None]) for x in (a,b)),
                clamped_samples=[a["clamped"],b["clamped"]],one_sided_stencils=[a["ones"],b["ones"]],
                moments=moments,reverse_moments=reverse_moments,dynamic_or_clinical_go=False)

def run():
    global STAGE
    import opensim
    if "4.6" not in str(opensim.GetVersion()):
        raise ValueError("VERSION")
    if len(set(REGRESSION+FRESH))!=12:
        raise ValueError("POSE_OVERLAP")
    STAGE="identity"
    path=Path(os.environ["PUBLIC_OPEN_MODEL_SOURCE_ROOT"])/"Models"/"Rajagopal"/(MODEL+".osim")
    raw=path.read_bytes()
    if len(raw)!=SIZE or hashlib.sha1(("blob "+str(len(raw))+"\0").encode()+raw).hexdigest()!=BLOB:
        raise ValueError("SOURCE_IDENTITY")
    del raw
    STAGE="forward"
    src=Source(path);a=measure(src)
    STAGE="reverse"
    rev=Source(path)
    if rev.mnames!=src.mnames or rev.names!=src.names or not np.array_equal(rev.fmax,src.fmax):
        raise ValueError("HISTORY_MAPPING")
    b=measure(rev,True)
    STAGE="aggregate"
    out=aggregate(a,b,src.fmax)
    out.update(max_qerr=max(src.max_qerr,rev.max_qerr),max_realized_q_delta=max(src.max_qdelta,rev.max_qdelta),
               max_coordinate_speed=max(src.max_speed,rev.max_speed))
    return out

def main():
    try:
        r=run()
        print("OSN01_AGGREGATE",json.dumps(r,sort_keys=True,allow_nan=False))
        print("OSN01_FINAL","NUMERICAL_CONTRACT_PASS" if r["contract_pass"] else "NUMERICAL_CONTRACT_FAIL","no_dynamic_go")
        return 0
    except Exception as exc:
        print("OSN01_FINAL",json.dumps(dict(status="ERROR",stage=STAGE,error_type=type(exc).__name__)))
        return 1

if __name__=="__main__":
    sys.exit(main())
