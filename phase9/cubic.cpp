// Perturbation of the circular acoustic scattering matrix through epsilon^3.
// k=4*n+i labels Taylor order n and angular index i in {-3,-1,1,3}.
#include "wave.hpp"
#include <array>
#include <vector>
#include <cassert>
#include <algorithm>
using Field=array<Pair,16>;
using Coeff=array<C,25>;
using Matrix=array<array<C,4>,16>; // row k, column = the free horizon amplitude
struct Basis { Matrix in{},out{}; double balance=0.; };

constexpr int m(int i){ return 2*i-3; }
struct Problem {
    double w,c;
    vector<int> active;
    Problem(double w,double c,int seed):w(w),c(c) {
        for (int n=0;n<=3;n++)
            for (int i=(seed+n)%2;i<4;i+=2)
                if(abs(i-seed)<=n) active.push_back(4*n+i);
    }

    // F y'' = -q y' - z y + (M V + V M) y_(n-1) + V^2 y_(n-2).
    // t(k,p,d) represents r^p times derivative d, after multiplying by r^8.
    // At an ordinary point the weights supplied by t divide back by r^8.
    template<class Term> C right(int k,Term t) const {
        int i=k%4,j=m(i);
        double b=j*c;
        C rhs=-(1.-2.*I*w)*t(k,7,1)-(1.+2.*I*b)*t(k,5,1)
              -w*w*t(k,8,0)+(j*j+2*w*b)*t(k,6,0)-(b*b-2.*I*b)*t(k,4,0);
        if (k<4) return rhs;
        for(int a : {i-1,i+1}) if(a>=0 && a<4) {
            int p=k-4-i+a;
            double mu=m(a), alpha=-(i-a)*mu, b0=c*mu, mean=.5*(b+b0);
            rhs+=t(p,4,2)+I*w*t(p,5,1)-(2.+alpha+I*mean)*t(p,3,1)
                 +(2.*alpha+I*(b0+alpha*mean))*t(p,2,0)-I*alpha*w*t(p,4,0);
            if(k<8) continue;
            for(int h : {a-1,a+1}) if(h>=0 && h<4) {
                int q=k-8-i+h;
                double inner=-(a-h)*m(h);
                rhs+=.25*(t(q,2,2)-(3.+inner+alpha)*t(q,1,1)+inner*(4.+alpha)*t(q,0,0));
            }
        }
        return rhs;
    }

    Field regular() const {
        // Regular series at r=1. Each forcing uses up to two derivatives of
        // the previous order, so reserve one extra coefficient per lower order.
        array<Coeff,16> y{};
        y[active[0]][0]=1.;
        Field v{};
        for(int k:active) {
            double b=m(k%4)*c;
            for(int n=0;n<23-k/4;n++) {
                auto term=[&](int a,int p,int d) {
                    C sum=0.;
                    double bin=1.;
                    for(int t=0;t<=min(p,n);++t) {
                        int j=n+d-t;
                        sum+=bin*(d==2 ? j*(j-1) : d==1 ? j : 1)*y[a][j];
                        bin*=double(p-t)/(t+1);
                    }
                    return sum;
                };
                C r=right(k,term)-term(k,8,2)+term(k,6,2);
                y[k][n+1]=r/(2.*(n+1)*(n+1.-I*(w-b)));
            }
            for(int j=23-k/4;j>=0;--j)
                v[k]={.1*v[k].h+y[k][j],.1*v[k].d+v[k].h};
        }
        return v;
    }
    Field rhs(double r,const Field& v) const {
        Field z{};
        double x=1/r,powers[9]={};
        powers[8]=1.;
        for(int j=7;j>=0;--j) powers[j]=x*powers[j+1];
        auto term=[&](int a,int p,int d){
            return powers[p]*(d==0?v[a].h:(d==1?v[a].d:z[a].d));
        };
        for(int k:active) z[k]={v[k].d,right(k,term)/(1-powers[6])};
        return z;
    }
    void step(Field& y,double r,double h) const {
        Field v{};
        auto plus=[&](double t,const Field& d) -> const Field& {
            for(int k:active) v[k]=y[k]+t*d[k];
            return v;
        };
        Field a=rhs(r,y),b=rhs(r+h/2,plus(h/2,a));
        Field d=rhs(r+h/2,plus(h/2,b)),e=rhs(r+h,plus(h,d));
        for(int k:active) y[k]=y[k]+(h/6.)*(a[k]+2.*(b[k]+d[k])+e[k]);
    }

    // At the detector J=partial_r psi-v_r(M+epsilon V)psi. This includes
    // the correction to the detector itself at orders one and two.
    void match(Basis& a,const Field& v,double r) const {
        const double x=1/r,q=x*x,F=1-q;
        int seed=active[0];
        for(int k:active) {
            int i=k%4;
            C J=F*v[k].d-I*(w-c*m(i)*q)*x*v[k].h;
            if(k>=4) for(int j:{i-1,i+1}) if(j>=0 && j<4) {
                int p=k-4-i+j;
                double alpha=-(i-j)*m(j);
                J+=.5*q*x*((alpha*q-I*(w-c*m(j)*q))*v[p].h-2*x*v[p].d);
                if(k>=8) for(int l:{j-1,j+1}) if(l>=0 && l<4) {
                    int z=k-8-i+l;
                    J+=.25*q*q*q*(-v[z].d-(j-l)*m(l)*x*v[z].h);
                }
            }
            C H=sqrt(r)*v[k].h,dH=sqrt(r)*J+.5*F*x*H;
            auto z=Wave{double(m(i)),w,c}.far(r);
            double wr=imag(conj(z.h)*z.d);
            assert(abs(wr/w-1)<1e-7);
            C factor=sqrt(wr/w)/(2.*I*wr);
            C u=a.in[k][seed]=(H*z.d-dH*z.h)*factor;
            C d=a.out[k][seed]=(conj(z.h)*dH-conj(z.d)*H)*factor;
            if(k<4) a.balance=max(a.balance,abs(1.-norm(d/u)-(w-m(i)*c)/(w*norm(u))));
        }
    }
};

// Solve I(epsilon)*v(epsilon)=unit incident and expand O(epsilon)*v(epsilon).
struct Transfer { C t1,t3; };
Transfer scattering(const Basis& a,int src) {
    array<array<C,4>,4> v{};
    C out[4]={};
    for(int n=0;n<=3;n++) {
        for(int i=0;i<4;i++) {
            C b=(n==0 && i==src)?1.:0.;
            for(int l=1;l<=n;l++) for(int s=0;s<4;s++)
                b-=a.in[4*l+i][s]*v[n-l][s];
            v[n][i]=b/a.in[i][i];
        }
        for(int l=0;l<=n;l++) for(int s=0;s<4;s++)
            out[n]+=a.out[4*l+(3-src)][s]*v[n-l][s];
    }
    assert(out[0]==C(0) && out[2]==C(0));
    return {out[1],out[3]};
}
constexpr array<int,4> radii={32,64,192,384};
struct Row { Transfer A,B; double err; };
using Table=array<Row,4>;
Table solve(double w,double c,int N) {
    array<Basis,4> bases{};
    double h=1./N;
    for(int seed=0;seed<4;seed++) {
        Problem problem(w,c,seed);
        Field v=problem.regular();
        int i=11*N/10;
        for(int j=0;j<4;j++) {
            for(;i<N*radii[j];++i) problem.step(v,i*h,h);
            problem.match(bases[j],v,radii[j]);
        }
    }
    Table result;
    for(int j=0;j<4;j++) result[j]={scattering(bases[j],2),scattering(bases[j],1),bases[j].balance};
    return result;
}
int main() {
    struct Job { double w,c; int N; };
    vector<Job> cases;
    for(int i=20;i<=52;i++) for(int N:{100,200}) {
        for(double c:{-.0125,-.00625,0.,.00625,.0125})
            cases.push_back({i/40.,c,N});
        if(i==28) for(double c:{.625,.6375,.65,1.})
            cases.push_back({.7,c,N});
    }
    int count=cases.size();
    vector<Table> data(count);
    #pragma omp parallel for schedule(dynamic)
    for(int k=0;k<count;k++) {
        auto j=cases[k];
        data[k]=solve(j.w,j.c,j.N);
    }
    puts("w,C,dr,R,A1_re,A1_im,A3_re,A3_im,B1_re,B1_im,B3_re,B3_im,balance");
    for(int k=0;k<count;k++) for(int j=0;j<4;j++) {
        const Row& z=data[k][j];
        printf("%.12g,%.12g,%.4g,%d",cases[k].w,cases[k].c,1./cases[k].N,radii[j]);
        for(C t:{z.A.t1,z.A.t3,z.B.t1,z.B.t3})
            printf(",%.17g,%.17g",t.real(),t.imag());
        printf(",%.17g\n",z.err);
    }
}
