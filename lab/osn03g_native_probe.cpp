// OSN03G1: static matched-build cache qualification; no integration.
#include <OpenSim/Simulation/Model/Model.h>
#include <OpenSim/Simulation/Model/Muscle.h>
#include <OpenSim/Simulation/Model/PathActuator.h>
#include <OpenSim/Simulation/Model/GeometryPath.h>
#include <OpenSim/Simulation/Wrap/PathWrapPoint.h>
#include <OpenSim/Simulation/Wrap/WrapCylinder.h>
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
constexpr double tol = 0.0001;
static const std::array<std::string,4> axes = {
    "hip_flexion_l","hip_flexion_r","knee_angle_l","knee_angle_r"};
static const std::array<std::array<double,4>,12> poses = {{
    {0,0,0,0},{.35,.40,.30,.45},{1.10,1.20,1.10,1.20},
    {1.35,1.50,1.60,1.80},{1.10,1.25,2.20,2.15},{1.45,1.60,2.30,2.35},
    {.32,.41,.61,.74},{.74,.61,1.31,1.48},{1.01,1.13,1.78,1.92},
    {1.38,1.27,2.12,2.04},{1.53,1.34,2.29,2.17},{1.12,1.47,2.03,2.32}
}};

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
struct Measure {
    double report=0,raw=0,direct=0,wrapmax=0,ordinarymax=0;
    int pairs=0,wraps=0,wrapover=0,ordinaryover=0,declared=0;
    uint64_t topology=14695981039346656037ULL;
};
static Measure scan(const GeometryPath& path,const State& s) {
    Measure out;
    out.declared=path.getWrapSet().getSize();
    const auto& points=path.getCurrentPath(s);
    require(points.getSize()>=2,"PATH_SIZE");
    std::vector<Vec3> raw, direct;
    std::vector<const WrapObject*> obj;
    std::vector<double> arcs;
    for(int j=0;j<points.getSize();++j) {
        const auto& p=*points[j];
        const auto& f=p.getParentFrame();
        const Vec3 w=p.getLocationInGround(s);
        const Vec3 d=f.getTransformInGround(s)*p.getLocation(s);
        const double err=checkedFiniteValue((w-d).norm());
        hash_text(out.topology,p.getConcreteClassName());
        hash_text(out.topology,p.getName());
        hash_text(out.topology,f.getAbsolutePathString());
        raw.push_back(w);direct.push_back(d);
        if(const auto* wrap=dynamic_cast<const PathWrapPoint*>(&p)) {
            ++out.wraps;out.wrapover+=err>tol;out.wrapmax=std::max(out.wrapmax,err);
            const auto* wo=wrap->getWrapObject();
            require(wo!=nullptr,"WRAP_OBJECT_MISSING");
            hash_text(out.topology,wo->getName());
            obj.push_back(wo);arcs.push_back(checkedFiniteValue(wrap->getWrapLength(s)));
        } else {
            out.ordinaryover+=err>tol;out.ordinarymax=std::max(out.ordinarymax,err);
            obj.push_back(nullptr);arcs.push_back(0);
        }
    }
    std::vector<bool> used(raw.size(),false);
    for(size_t j=1;j<raw.size();++j) {
        if(obj[j]!=nullptr && obj[j]==obj[j-1]) {
            require(!used[j]&&!used[j-1]&&arcs[j]>0,"ARC_PAIR");
            used[j]=used[j-1]=true;
            out.raw+=arcs[j];out.direct+=arcs[j];++out.pairs;
        } else {
            out.raw+=checkedFiniteValue((raw[j]-raw[j-1]).norm());
            out.direct+=checkedFiniteValue((direct[j]-direct[j-1]).norm());
        }
    }
    require(out.wraps==2*out.pairs,"UNPAIRED_WRAP");
    out.report=checkedFiniteValue(path.getLength(s));
    require(out.report>0 && out.raw>0 && out.direct>0,"INVALID_LENGTH");
    return out;
}
static std::array<double,2> isolated() {
    Model model;
    auto* p=new PathWrapPoint();
    p->setName("controlled_point");
    p->setParentFrame(model.getGround());
    model.addComponent(p);
    model.finalizeConnections();
    State s=model.initSystem();
    model.realizePosition(s);
    p->setLocation(s,Vec3(.1,.2,.3));
    p->markCacheVariableInvalid(s,"location");
    const Vec3 old=p->getLocationInGround(s);
    require((old-Vec3(.1,.2,.3)).norm()<1e-10,"ISOLATED_INITIAL");
    p->setLocation(s,Vec3(.11,.2,.3));
    const double gap=checkedFiniteValue((p->getLocationInGround(s)-p->getLocation(s)).norm());
    p->markCacheVariableInvalid(s,"location"); // isolated control only
    const double post=checkedFiniteValue((p->getLocationInGround(s)-p->getLocation(s)).norm());
    require((p->getLocation(s)-Vec3(.11,.2,.3)).norm()<1e-10,"ISOLATED_STATION");
    return {gap,post};
}
static Measure synthetic(double dy) {
    Model m;
    auto* b=new Body("rotor",1,Vec3(0),SimTK::Inertia(1));
    auto* j=new PinJoint("hinge",m.getGround(),*b);
    m.addBody(b);m.addJoint(j);
    j->updCoordinate().setName("angle");
    auto* a=new PathActuator();
    a->setName("path");
    a->addNewPathPoint("anchor",m.getGround(),Vec3(-.18,0,0));
    a->addNewPathPoint("tip",*b,Vec3(.18,0,0));
    for(int i=0;i<2;++i) {
        auto* w=new WrapCylinder();
        w->setName(i==0?"cylinder_a":"cylinder_b");
        w->set_radius(.04);w->set_length(.2);
        w->set_translation(Vec3(i==0?-.06:.06,i==0?dy:-dy,0));
        m.updGround().addWrapObject(w);
        a->updGeometryPath().addPathWrap(*w);
    }
    m.addForce(a);m.finalizeConnections();
    State s=m.initSystem();j->updCoordinate().setValue(s,0,false);
    j->updCoordinate().setSpeedValue(s,0);m.realizeVelocity(s);
    return scan(a->getGeometryPath(),s);
}
static double assign(Model& model,State& s,const std::array<double,4>& q) {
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
        const double x=values.at(c.getName());
        if(c.getLocked(s))require(std::abs(c.getValue(s)-x)<1e-10,"LOCKED_AXIS");
        else {c.setValue(s,x,false);c.setSpeedValue(s,0.);}
    }
    model.realizeVelocity(s);
    double maxerr=0;
    for(int i=0;i<cs.getSize();++i) {
        const auto& c=cs.get(i);
        maxerr=std::max({maxerr,checkedFiniteValue(std::abs(c.getValue(s)-values.at(c.getName()))),checkedFiniteValue(std::abs(c.getSpeedValue(s)))});
    }
    const auto& err=s.getQErr();
    for(int i=0;i<err.size();++i)maxerr=std::max(maxerr,checkedFiniteValue(std::abs(err[i])));
    require(maxerr<=1e-9,"REALIZED_STATE_CONTRACT");
    return maxerr;
}

int main(int argc,char** argv) {
    std::string stage="preflight";
    try {
        require(argc==3,"ARGUMENTS");
        RegisterTypes_osimActuators();
        stage="synthetic";
        const auto control=isolated();
        std::array<Measure,3> fixtures = {synthetic(0),synthetic(.008),synthetic(.015)};
        int synthetic_multi=0,synthetic_over=0,synthetic_length_over=0;
        double synthetic_max=0,synthetic_len=0;
        for(const auto& f:fixtures) {
            synthetic_multi+=f.pairs>=2;
            synthetic_over+=f.wrapover+f.ordinaryover;
            synthetic_length_over+=std::abs(f.report-f.direct)>tol;
            synthetic_max=std::max({synthetic_max,f.wrapmax,f.ordinarymax});
            synthetic_len=std::max(synthetic_len,std::abs(f.report-f.direct));
        }
        stage="model";
        std::ofstream rows(argv[2]);
        require(bool(rows),"ROW_FILE");
        rows<<std::setprecision(17);
        int npaths=0,wraps=0,wrapover=0,ordinaryover=0,lenover=0,rawlenover=0;
        double wrapmax=0,ordmax=0,lenmax=0,rawlenmax=0,maxerr=0;
        for(size_t k=0;k<poses.size();++k) {
            Model model(argv[1]);
            State s=model.initSystem();
            const auto& ms=model.getMuscles();
            require(ms.getSize()==80 && model.getBodySet().getSize()==22 &&
                    model.getJointSet().getSize()==22 && model.getCoordinateSet().getSize()==39,"SOURCE_TOPOLOGY");
            double mass=0;
            for(int i=0;i<model.getBodySet().getSize();++i)mass+=model.getBodySet().get(i).getMass();
            require(std::abs(mass-75.337)<1e-5,"SOURCE_MASS");
            maxerr=std::max(maxerr,assign(model,s,poses[k]));
            for(int i=0;i<ms.getSize();++i) {
                const auto f=scan(ms.get(i).getGeometryPath(),s);
                ++npaths;wraps+=f.wraps;wrapover+=f.wrapover;ordinaryover+=f.ordinaryover;
                wrapmax=std::max(wrapmax,f.wrapmax);ordmax=std::max(ordmax,f.ordinarymax);
                lenmax=std::max(lenmax,std::abs(f.report-f.direct));
                rawlenmax=std::max(rawlenmax,std::abs(f.report-f.raw));
                lenover+=std::abs(f.report-f.direct)>tol;rawlenover+=std::abs(f.report-f.raw)>tol;
                rows<<k<<' '<<i<<' '<<f.declared<<' '<<f.pairs<<' '<<f.topology<<' '<<f.report<<'\n';
            }
        }
        require(bool(rows),"ROW_WRITE");
        rows.close();
        std::cout<<std::setprecision(17)<<"OSN03G_AGGREGATE {"
            <<"\"isolated_gap_mm\":"<<1000*control[0]<<",\"isolated_post_mm\":"<<1000*control[1]
            <<",\"synthetic_pairs\":["<<fixtures[0].pairs<<","<<fixtures[1].pairs<<","<<fixtures[2].pairs<<"]"
            <<",\"synthetic_multi_cases\":"<<synthetic_multi
            <<",\"synthetic_point_over\":"<<synthetic_over<<",\"synthetic_length_over\":"<<synthetic_length_over
            <<",\"synthetic_point_max_mm\":"<<1000*synthetic_max<<",\"synthetic_length_max_mm\":"<<1000*synthetic_len
            <<",\"paths\":"<<npaths<<",\"wrap_points\":"<<wraps<<",\"wrap_over\":"<<wrapover<<",\"ordinary_over\":"<<ordinaryover
            <<",\"wrap_max_mm\":"<<1000*wrapmax<<",\"ordinary_max_mm\":"<<1000*ordmax
            <<",\"length_over\":"<<lenover<<",\"length_max_mm\":"<<1000*lenmax
            <<",\"raw_length_over\":"<<rawlenover<<",\"raw_length_max_mm\":"<<1000*rawlenmax
            <<",\"q_error\":"<<maxerr<<",\"dynamic_go\":false}"<<std::endl;
        return 0;
    } catch(const std::exception& e) {
        // Raw exception may contain filesystem paths; stdout is filtered in CI.
        std::cerr<<e.what()<<std::endl;
        std::cout<<"OSN03G_FINAL ERROR stage="<<stage<<std::endl;
        return 1;
    }
}
