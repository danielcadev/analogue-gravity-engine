// First variation of the acoustic field in laboratory coordinates.
// The only shared formula is the asymptotic normalization Wave::far.
#include "work/wave.hpp"
#include <array>
#include <algorithm>
#include <cassert>
#include <vector>
using Series = array<C,24>;
struct State { C y,dy,g,dg; }; // homogeneous incident channel, forced opposite channel
State operator+(State a,State b) {return {a.y+b.y,a.dy+b.dy,a.g+b.g,a.dg+b.dg};}
State operator*(double h,State a) {return {h*a.y,h*a.dy,h*a.g,h*a.dg};}

// Coefficient of (r-1)^n of r^p times the d-th derivative.
C term(const Series& u,int p,int d,int n) {
    C z=0.;
    double choose=1.;
    for(int a=0;a<=min(p,n);++a) {
        int j=n-a+d;
        z+=choose*(d==2? j*(j-1) : d==1? j : 1)*u[j];
        choose*=double(p-a)/(a+1);
    }
    return z;
}
C L(const Series& u,int n,double w,double b) {
    // r^6 L_m, b=m*C
    return term(u,6,2,n)-term(u,4,2,n)
        +(1.-2.*I*w)*term(u,5,1,n)+(1.+2.*I*b)*term(u,3,1,n)
        +w*w*term(u,6,0,n)-(1.+2*w*b)*term(u,4,0,n)+(b*b-2.*I*b)*term(u,2,0,n);
}
State regular(double w,double b) {
    // Analytic (ingoing) branch, y(1)=1, g(1)=0. The free multiple of
    // the homogeneous target wave is fixed when matching at the detector.
    Series y={1.},g={};
    for(int n=0;n<=20;++n)
        y[n+1]=-L(y,n,w,b)/(2.*(n+1)*(n+1.-I*(w-b)));
    for(int n=0;n<=19;++n) {
        C source=term(y,2,2,n)+I*w*term(y,3,1,n)-3.*term(y,1,1,n)
                 +(2.+I*b)*term(y,0,0,n)-I*w*term(y,2,0,n);
        g[n+1]=(source-L(g,n,w,-b))/(2.*(n+1)*(n+1.-I*(w+b)));
    }
    State s{};
    for(int j=21;j>=0;--j)
        s={.1*s.y+y[j],.1*s.dy+s.y,.1*s.g+g[j],.1*s.dg+s.g};
    return s;
}
State rhs(double r,State a,double w,double b) {
    double x=1/r, q=x*x, f=1-q, k=w-b*q, l=w+b*q;
    C q1=x*(1+q-2.*I*k), q2=x*(1+q-2.*I*l);
    C z1=k*k-q-2.*I*b*q*q, z2=l*l-q+2.*I*b*q*q;
    C ddy=-(q1*a.dy+z1*a.y)/f;
    C source=q*q*ddy+x*q*(I*w-3.*q)*a.dy+q*q*((2.+I*b)*q-I*w)*a.y;
    return {a.dy,ddy,a.dg,(source-q2*a.dg-z2*a.g)/f};
}
void step(State& a,double r,double h,double w,double b) {
    auto j=rhs(r,a,w,b);
    auto k=rhs(r+h/2,a+(h/2)*j,w,b);
    auto l=rhs(r+h/2,a+(h/2)*k,w,b);
    auto m=rhs(r+h,a+h*l,w,b);
    a=a+(h/6.)*(j+2.*(k+l)+m);
}

struct IO { C in,out; };
IO split(double r,double w,double b,C y,C dy,C extra={}) {
    double q=1/(r*r),f=1-q;
    C J=f*dy-I*(w-b*q)*y/r+extra;
    C H=sqrt(r)*y, d=sqrt(r)*J+f*H/(2*r);
    auto z=Wave{1.,w,b}.far(r); // |m|=1 so m*C=b
    double wr=imag(conj(z.h)*z.d);
    assert(abs(wr/w-1)<1.e-7);
    C factor=sqrt(wr/w)/(2.*I*wr);
    return {(H*z.d-d*z.h)*factor,(conj(z.h)*d-conj(z.d)*H)*factor};
}
double convert(double r,double w,double b,State a,IO source,IO target) {
    // J=partial_r phi - v_r D_t phi. At a finite detector both factors vary.
    double q=1./(r*r);
    C extra=-q*q*a.dy+(.5*q-.5*I*(w-b*q))*q/r*a.y;
    auto forced=split(r,w,-b,a.g,a.dg,extra);
    return norm((forced.out-forced.in*target.out/target.in)/source.in);
}
double balance(IO a,double w,double b) {
    return abs(1.-norm(a.out/a.in)-(w-b)/(w*norm(a.in)));
}
struct Row { double c,w,h,A,B,Gp,Gm,err; int r; };
using Output=array<Row,4>;
Output solve(double c,double w,int n) {
    double h=1./n;
    State p=regular(w,c),m=regular(w,-c);
    int i=11*n/10,ix=0;
    Output results;
    for(int r:{32,64,192,384}) {
        for(;i<r*n;++i) {
            step(p,i*h,h,w,c);
            step(m,i*h,h,w,-c);
        }
        IO plus=split(r,w,c,p.y,p.dy),minus=split(r,w,-c,m.y,m.dy);
        double A=convert(r,w,c,p,plus,minus),B=convert(r,w,-c,m,minus,plus);
        double err=max(balance(plus,w,c),balance(minus,w,-c));
        results[ix++]={c,w,h,A,B,norm(plus.out/plus.in)-1,norm(minus.out/minus.in)-1,err,r};
    }
    return results;
}
int main() {
    double c,w;
    vector<pair<double,double>> points;
    while(scanf("%lf %lf",&c,&w)==2) points.emplace_back(c,w);
    int count=int(points.size());
    vector<Output> rows(2*count);
    #pragma omp parallel for schedule(static)
    for(int i=0;i<2*count;++i) {
        auto [s,omega]=points[i/2];
        rows[i]=solve(s,omega,i%2?100:50);
    }
    puts("C,w,dr,R,A_over_e2,B_over_e2,G_plus,G_minus,balance");
    for(auto& result:rows) for(auto a:result)
        printf("%.12g,%.12g,%.3f,%d,%.17g,%.17g,%.17g,%.17g,%.17g\n",
            a.c,a.w,a.h,a.r,a.A,a.B,a.Gp,a.Gm,a.err);
}
