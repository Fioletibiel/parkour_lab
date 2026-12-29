// OSN03G2: native static API/FD vs unit-tension virtual-work projection.
#include <OpenSim/Simulation/Model/Model.h>
#include <OpenSim/Simulation/Model/Muscle.h>
#include <OpenSim/Simulation/Model/PathActuator.h>
#include <OpenSim/Simulation/Model/GeometryPath.h>
#include <OpenSim/Simulation/Model/MovingPathPoint.h>
#include <OpenSim/Common/Constant.h>
#include <OpenSim/Common/LinearFunction.h>
#include <OpenSim/Simulation/Wrap/PathWrapPoint.h>
#include <OpenSim/Simulation/SimbodyEngine/Body.h>
#include <OpenSim/Simulation/SimbodyEngine/PinJoint.h>
#include <OpenSim/Simulation/SimbodyEngine/CoordinateCouplerConstraint.h>
#include <OpenSim/Actuators/RegisterTypes_osimActuators.h>
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace OpenSim;
using SimTK::Vec3;
using SimTK::State;
constexpr int NM=80;
constexpr double ARM_TOL=1e-4;
constexpr double CONV_TOL=1e-6; // metres = 0.001 mm
static const std::array<std::string,4> axes = {
    "hip_flexion_l","hip_flexion_r","knee_angle_l","knee_angle_r"};
static const std::array<std::array<double,4>,12> poses = {{
    {0,0,0,0},{.35,.40,.30,.45},{1.10,1.20,1.10,1.20},
    {1.35,1.50,1.60,1.80},{1.10,1.25,2.20,2.15},{1.45,1.60,2.30,2.35},
    {.32,.41,.61,.74},{.74,.61,1.31,1.48},{1.01,1.13,1.78,1.92},
    {1.38,1.27,2.12,2.04},{1.53,1.34,2.29,2.17},{1.12,1.47,2.03,2.32}
}};
struct Term { int off; double coeff; };
struct Stencil { std::vector<Term> terms; };
static void require(bool ok,const char* why) {
    if(!ok) throw std::runtime_error(why);
}
static double checkedFiniteValue(double z) {
    require(std::isfinite(z),"NONFINITE");return z;
}
static void hash_text(uint64_t& h,const std::string& text) {
    for(unsigned char c:text){h^=c;h*=1099511628211ULL;}
    h^=255;h*=1099511628211ULL;
}
static uint64_t topology(const GeometryPath& path,const State& s) {
    uint64_t h=14695981039346656037ULL;
    const auto& pts=path.getCurrentPath(s);
    for(int j=0;j<pts.getSize();++j) {
        const auto& p=*pts[j];
        hash_text(h,p.getConcreteClassName());
        hash_text(h,p.getName());
        hash_text(h,p.getParentFrame().getAbsolutePathString());
        if(const auto* w=dynamic_cast<const PathWrapPoint*>(&p)) {
            const auto* wo=w->getWrapObject();
            require(wo!=nullptr,"WRAP_OBJECT_MISSING");
            hash_text(h,wo->getAbsolutePathString());
        }
    }
    return h;
}
static Stencil stencil(double q,double lo,double hi,double h) {
    require(std::isfinite(q)&&std::isfinite(lo)&&std::isfinite(hi)&&h>0&&lo<=q&&q<=hi,"STENCIL_DOMAIN");
    if(q-h>=lo && q+h<=hi) return {{{-1,-1.},{1,1.}}};
    if(q+2*h<=hi) return {{{0,-3.},{1,4.},{2,-1.}}};
    if(q-2*h>=lo) return {{{0,3.},{-1,-4.},{-2,1.}}};
    throw std::runtime_error("INSUFFICIENT_RANGE");
}
static std::map<std::string,double> assign(Model& model,State& s,const std::array<double,4>& q) {
    const auto& cs=model.getCoordinateSet();
    std::map<std::string,double> values;
    for(int i=0;i<cs.getSize();++i)values[cs.get(i).getName()]=cs.get(i).getDefaultValue();
    for(int i=0;i<4;++i) {
        require(values.count(axes[i])==1,"MISSING_AXIS");
        values[axes[i]]=q[i];
        const auto& c=cs.get(axes[i]);
        require(q[i]>=c.getRangeMin()-1e-12 && q[i]<=c.getRangeMax()+1e-12,"POSE_RANGE");
    }
    std::vector<const CoordinateCouplerConstraint*> pending;
    std::set<std::string> deps;
    const auto& con=model.getConstraintSet();
    for(int i=0;i<con.getSize();++i) {
        const auto* c=dynamic_cast<const CoordinateCouplerConstraint*>(&con.get(i));
        require(c!=nullptr,"UNSUPPORTED_CONSTRAINT");
        if(c->get_isEnforced()) {
            require(deps.insert(c->getDependentCoordinateName()).second,"COUPLER_DUP");
            require(std::find(axes.begin(),axes.end(),c->getDependentCoordinateName())==axes.end(),"DEPENDENT_AXIS");
            pending.push_back(c);
        }
    }
    while(!pending.empty()) {
        bool progressed=false;
        for(auto it=pending.begin();it!=pending.end();) {
            const auto& c=**it;
            auto ind=c.getIndependentCoordinateNames();
            bool ready=true;
            for(int j=0;j<ind.getSize();++j) if(deps.count(ind[j]))ready=false;
            if(!ready){++it;continue;}
            SimTK::Vector v(ind.getSize(),0.);
            for(int j=0;j<ind.getSize();++j)v[j]=values.at(ind[j]);
            values.at(c.getDependentCoordinateName())=checkedFiniteValue(c.getFunction().calcValue(v));
            deps.erase(c.getDependentCoordinateName());
            it=pending.erase(it);progressed=true;
        }
        require(progressed,"COUPLER_CYCLE");
    }
    for(int i=0;i<cs.getSize();++i) {
        const auto& c=cs.get(i);
        const double z=values.at(c.getName());
        if(c.getLocked(s))require(std::abs(c.getValue(s)-z)<1e-10,"LOCKED_AXIS");
        else {c.setValue(s,z,false);c.setSpeedValue(s,0.);}
    }
    model.realizeVelocity(s);
    double maxerr=0;
    for(int i=0;i<cs.getSize();++i) {
        const auto& c=cs.get(i);
        maxerr=std::max(maxerr,checkedFiniteValue(std::abs(c.getValue(s)-values.at(c.getName()))));
        maxerr=std::max(maxerr,checkedFiniteValue(std::abs(c.getSpeedValue(s))));
    }
    const auto& err=s.getQErr();
    for(int i=0;i<err.size();++i)maxerr=std::max(maxerr,checkedFiniteValue(std::abs(err[i])));
    require(maxerr<=1e-9,"REALIZED_STATE_CONTRACT");
    return values;
}
static std::vector<double> values_in_order(const Model& m,const State& s) {
    const auto& cs=m.getCoordinateSet();
    std::vector<double> a(cs.getSize());
    for(int i=0;i<cs.getSize();++i)a[i]=checkedFiniteValue(cs.get(i).getValue(s));
    return a;
}
struct ForceSnap {
    std::vector<SimTK::SpatialVec> body;
    std::vector<double> mobility;
};
static ForceSnap unit_forces(const GeometryPath& p,const State& s,int nb,int nu) {
    ForceSnap f;
    f.body.assign(nb,SimTK::SpatialVec(Vec3(0),Vec3(0)));
    f.mobility.assign(nu,0.);
    SimTK::Vector_<SimTK::SpatialVec> b(nb);
    for(int i=0;i<nb;++i)b[i]=SimTK::SpatialVec(Vec3(0),Vec3(0));
    SimTK::Vector u(nu,0.);
    p.addInEquivalentForces(s,1.,b,u);
    for(int i=0;i<nb;++i)f.body[i]=b[i];
    for(int i=0;i<nu;++i)f.mobility[i]=checkedFiniteValue(u[i]);
    return f;
}
struct Basis {
    std::vector<SimTK::SpatialVec> body_velocity;
    std::vector<double> u;
    double qdot_error=0, u_error=0;
};
static Basis velocity_basis(Model& model,State& s,const std::array<double,4>& q,
                            int axis,double h,const std::vector<std::string>& names) {
    const auto& cs=model.getCoordinateSet();
    const auto term=stencil(q[axis],cs.get(axes[axis]).getRangeMin(),cs.get(axes[axis]).getRangeMax(),h);
    std::vector<double> rates(names.size(),0.);
    for(const auto& t:term.terms) {
        auto shifted=q;shifted[axis]+=t.off*h;
        auto vals=assign(model,s,shifted);
        auto now=values_in_order(model,s);
        for(size_t j=0;j<rates.size();++j)rates[j]+=t.coeff*now[j]/(2*h);
    }
    assign(model,s,q);
    for(size_t j=0;j<names.size();++j) {
        const auto& c=cs.get(names[j]);
        if(c.getLocked(s))require(std::abs(rates[j])<=1e-8,"LOCKED_RATE");
        else c.setSpeedValue(s,rates[j]);
    }
    model.realizeVelocity(s);
    Basis out;
    for(size_t j=0;j<names.size();++j) {
        const auto& c=cs.get(names[j]);
        const double actual=c.getQDotValue(s);
        out.qdot_error=std::max(out.qdot_error,checkedFiniteValue(std::abs(actual-rates[j])));
    }
    const auto& ue=s.getUErr();
    for(int j=0;j<ue.size();++j)out.u_error=std::max(out.u_error,checkedFiniteValue(std::abs(ue[j])));
    require(out.qdot_error<=1e-8 && out.u_error<=1e-8,"VELOCITY_CONSTRAINT");
    const int nb=model.getNumBodies()+1;
    out.body_velocity.assign(nb,SimTK::SpatialVec(Vec3(0),Vec3(0)));
    std::vector<const PhysicalFrame*> frames(nb,nullptr);
    frames[0]=&model.getGround();
    const auto& bs=model.getBodySet();
    for(int j=0;j<bs.getSize();++j) {
        const auto& f=bs.get(j);
        const int idx=static_cast<int>(f.getMobilizedBodyIndex());
        require(idx>=0 && idx<nb && frames[idx]==nullptr,"BODY_INDEX_MAP");
        frames[idx]=&f;
    }
    for(int i=0;i<nb;++i) {
        require(frames[i]!=nullptr,"BODY_INDEX_INCOMPLETE");
        out.body_velocity[i]=frames[i]->getVelocityInGround(s);
    }
    out.u.resize(s.getNU());
    for(int i=0;i<s.getNU();++i)out.u[i]=checkedFiniteValue(s.getU()[i]);
    return out;
}
static double dotv(const Vec3& a,const Vec3& b) {
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}
static std::pair<double,double> project(const ForceSnap& f,const Basis& v) {
    require(f.body.size()==v.body_velocity.size()&&f.mobility.size()==v.u.size(),"PROJECTION_SHAPE");
    double spatial=0,mobility=0;
    for(size_t i=0;i<f.body.size();++i)
        spatial+=dotv(f.body[i][0],v.body_velocity[i][0])+dotv(f.body[i][1],v.body_velocity[i][1]);
    for(size_t i=0;i<f.mobility.size();++i)mobility+=f.mobility[i]*v.u[i];
    return {checkedFiniteValue(spatial),checkedFiniteValue(mobility)};
}
static std::pair<double,double> fixture(bool moving) {
    Model m; m.setGravity(Vec3(0));
    auto* body=new Body("rotor",1,Vec3(0),SimTK::Inertia(1));
    auto* joint=new PinJoint("hinge",m.getGround(),*body);
    m.addBody(body);m.addJoint(joint);
    auto& coord=joint->updCoordinate();coord.setName("angle");
    auto* act=new PathActuator();act->setName("unit_tension");
    if(moving) {
        auto* p=new MovingPathPoint();p->setName("anchor");p->setParentFrame(m.getGround());
        p->setXCoordinate(coord);p->setYCoordinate(coord);p->setZCoordinate(coord);
        p->set_x_location(Constant(.1));p->set_y_location(LinearFunction(.03,.2));p->set_z_location(Constant(0));
        act->updGeometryPath().updPathPointSet().adoptAndAppend(p);
    } else act->addNewPathPoint("anchor",m.getGround(),Vec3(.1,.2,0));
    act->addNewPathPoint("tip",*body,Vec3(.1,0,0));
    m.addForce(act);m.finalizeConnections();State s=m.initSystem();
    coord.setValue(s,0,false);coord.setSpeedValue(s,1);m.realizeVelocity(s);
    auto f=unit_forces(act->getGeometryPath(),s,m.getNumBodies()+1,s.getNU());
    Basis basis;basis.body_velocity.resize(m.getNumBodies()+1);
    basis.body_velocity[0]=m.getGround().getVelocityInGround(s);
    basis.body_velocity[static_cast<int>(body->getMobilizedBodyIndex())]=body->getVelocityInGround(s);
    basis.u.resize(s.getNU());
    for(int i=0;i<s.getNU();++i)basis.u[i]=s.getU()[i];
    auto p=project(f,basis);
    const double expected=moving?.07:.1;
    require(std::abs(p.first-(moving?.1:.1))<=1e-7,"FIXTURE_SPATIAL");
    require(std::abs(p.second-(moving?-.03:0))<=1e-7,"FIXTURE_MOBILITY");
    require(std::abs(p.first+p.second-expected)<=1e-7,"FIXTURE_TOTAL");
    return {p.first,p.second};
}
static int run(const char* model_path,const char* rows_path) {
    std::ofstream rows(rows_path);require(bool(rows),"ROW_FILE");
    rows<<std::setprecision(17);
    const auto fixed=fixture(false),moving=fixture(true);
    int paths=0,topology_bad=0;
    double max_qdot=0,max_uerr=0;
    for(const auto& pose:poses) {
        Model model(model_path);State s=model.initSystem();
        const auto& cs=model.getCoordinateSet();const auto& muscles=model.getMuscles();
        require(cs.getSize()==39&&muscles.getSize()==NM&&model.getBodySet().getSize()==22&&model.getJointSet().getSize()==22,"SOURCE_TOPOLOGY");
        double mass=0;for(int i=0;i<model.getBodySet().getSize();++i)mass+=model.getBodySet().get(i).getMass();
        require(std::abs(mass-75.337)<1e-5,"SOURCE_MASS");
        auto base=assign(model,s,pose);
        std::vector<std::string> names(cs.getSize());
        for(int i=0;i<cs.getSize();++i)names[i]=cs.get(i).getName();
        std::array<GeometryPath*,NM> gp{};
        std::array<uint64_t,NM> base_topo{};
        std::array<double,NM> base_length{};
        std::array<int,NM> wrap_counts{};
        std::array<double,NM> max_iso{};
        std::array<std::array<std::array<std::array<double,NM>,3>,4>,2> lens{};
        std::array<std::array<std::array<std::array<bool,NM>,3>,4>,2> topo_ok{};
        std::array<std::array<int,4>,2> nt{};
        std::array<std::array<Stencil,4>,2> sts;
        for(int i=0;i<NM;++i) {
            gp[i]=const_cast<GeometryPath*>(&muscles.get(i).getGeometryPath());
            base_length[i]=checkedFiniteValue(gp[i]->getLength(s));
            require(base_length[i]>0,"BASE_LENGTH");
            base_topo[i]=topology(*gp[i],s);
            const auto& basepts=gp[i]->getCurrentPath(s);
            for(int j=0;j<basepts.getSize();++j)
                if(dynamic_cast<const PathWrapPoint*>(basepts[j]))++wrap_counts[i];
            max_iso[i]=checkedFiniteValue(muscles.get(i).getMaxIsometricForce());
        }
        for(int ih=0;ih<2;++ih) {
            const double h=ih==0?1e-6:1e-5;
            for(int ax=0;ax<4;++ax) {
                sts[ih][ax]=stencil(pose[ax],cs.get(axes[ax]).getRangeMin(),cs.get(axes[ax]).getRangeMax(),h);
                nt[ih][ax]=static_cast<int>(sts[ih][ax].terms.size());
                for(int term=0;term<nt[ih][ax];++term) {
                    auto shifted=pose;shifted[ax]+=sts[ih][ax].terms[term].off*h;
                    assign(model,s,shifted);
                    for(int mi=0;mi<NM;++mi) {
                        lens[ih][ax][term][mi]=checkedFiniteValue(gp[mi]->getLength(s));
                        topo_ok[ih][ax][term][mi]=topology(*gp[mi],s)==base_topo[mi];
                        topology_bad+=!topo_ok[ih][ax][term][mi];
                    }
                }
            }
        }
        assign(model,s,pose);
        std::array<std::array<double,4>,NM> api{};
        std::array<ForceSnap,NM> forces;
        const int nb=model.getNumBodies()+1,nu=s.getNU();
        for(int mi=0;mi<NM;++mi) {
            for(int ax=0;ax<4;++ax)api[mi][ax]=checkedFiniteValue(gp[mi]->computeMomentArm(s,cs.get(axes[ax])));
            forces[mi]=unit_forces(*gp[mi],s,nb,nu);
        }
        // Verify force collection did not change the path topology.
        for(int mi=0;mi<NM;++mi)require(topology(*gp[mi],s)==base_topo[mi],"FORCE_TOPOLOGY_CHANGED");
        std::array<std::array<Basis,4>,2> basis{};
        for(int ih=0;ih<2;++ih) {
            for(int ax=0;ax<4;++ax) {
                basis[ih][ax]=velocity_basis(model,s,pose,ax,ih==0?1e-6:1e-5,names);
                max_qdot=std::max(max_qdot,basis[ih][ax].qdot_error);
                max_uerr=std::max(max_uerr,basis[ih][ax].u_error);
            }
            assign(model,s,pose);
        }
        for(int mi=0;mi<NM;++mi) {
            for(int ax=0;ax<4;++ax) {
                std::array<double,2> fd{},vw{};
                std::array<bool,2> topopass{};
                for(int ih=0;ih<2;++ih) {
                    const double h=ih==0?1e-6:1e-5;
                    double deriv=0;
                    for(int t=0;t<nt[ih][ax];++t)
                        deriv+=sts[ih][ax].terms[t].coeff*lens[ih][ax][t][mi];
                    fd[ih]=-deriv/(2*h);
                    auto p=project(forces[mi],basis[ih][ax]);
                    vw[ih]=p.first+p.second;
                    bool ok=true;for(int t=0;t<nt[ih][ax];++t)ok=ok&&topo_ok[ih][ax][t][mi];
                    topopass[ih]=ok;
                }
                rows<<paths/320<<' '<<mi<<' '<<ax<<' '<<topopass[0]<<' '<<topopass[1]<<' '
                    <<wrap_counts[mi]<<' '<<max_iso[mi]<<' '
                    <<api[mi][ax]<<' '<<fd[0]<<' '<<fd[1]<<' '<<vw[0]<<' '<<vw[1]<<'\n';
                ++paths;
            }
        }
    }
    rows.close();require(bool(rows),"ROW_WRITE");
    std::cout<<std::setprecision(17)<<"OSN03G2_CPP {"
        <<"\"paths\":"<<paths<<",\"topology_bad\":"<<topology_bad
        <<",\"qdot_error\":"<<max_qdot<<",\"u_error\":"<<max_uerr
        <<",\"fixed_spatial_mm\":"<<fixed.first*1000<<",\"fixed_mobility_mm\":"<<fixed.second*1000
        <<",\"moving_spatial_mm\":"<<moving.first*1000<<",\"moving_mobility_mm\":"<<moving.second*1000
        <<",\"dynamic_go\":false}"<<std::endl;
    return 0;
}
int main(int argc,char** argv) {
    try {
        require(argc==3,"ARGUMENTS");
        RegisterTypes_osimActuators();
        return run(argv[1],argv[2]);
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<std::endl;
        std::cout<<"OSN03G2_FINAL ERROR type="<<typeid(e).name()<<std::endl;
        return 1;
    }
}
