// Independent check of K at omega=0.7 using only homogeneous, regular waves.
// Integrate the two Green overlaps, not the forced fields of born.cpp.
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
using namespace std;
using Z=complex<double>;
using V=array<Z,6>; // u+, du+, u-, du-, I_A, I_B
constexpr Z I{0,1};
constexpr double w=.7, R=384., start=1.e-5;

Z weight(double r,double b) {
    return exp(-I*((w-b)*log((r-1)*(r+1))+2*b*log(r)));
}
Z source(double r,double b,Z u,Z v,Z acc) {
    // (M_- T + T M_+) u, b=m*C, evaluated by the product rule
    double q=1/(r*r);
    Z M=-v/r-I*(w-b*q)*u;
    Z dM=-acc/r+q*v-I*((w-b*q)*v+2*b*q/r*u);
    Z T=.5*q*(q*u-v/r);
    Z dT=.5*q*(4*q*v-4*q*u/r-acc/r);
    return -dT/r-I*(w+b*q)*T+.5*q*(q*M-dM/r);
}
V initial(double c) {
    V a{};
    for(int j=0;j<2;j++) {
        double b=j?-c:c,k=w-b;
        Z Q=2.-2.*I*k, B=k*k-1.-2.*I*b;
        Z v=-B/Q;
        Z acc=-((B-4.+2.*I*(w-3*b))*v+4*b*k+2.+8.*I*b)/(2.+Q);
        a[2*j]=1.+start*(v+.5*start*acc);
        a[2*j+1]=v+start*acc;
        a[4+j]=source(1,b,1.,v,acc)*start*exp(-I*(w+b)*log(2*start))/(1.-I*(w+b));
    }
    return a;
}
V rhs(double r,double c,const V& a) {
    V f{};
    for(int j=0;j<2;++j) {
        double b=j?-c:c,q=1/(r*r),k=w-b*q;
        Z u=a[2*j],v=a[2*j+1];
        Z acc=((q-k*k+2.*I*b*q*q)*u-(1+q-2.*I*k)*v/r)/(1-q);
        f[2*j]=v; f[2*j+1]=acc;
        f[4+j]=r*weight(r,-b)*a[2-2*j]*source(r,b,u,v,acc);
    }
    return f;
}
int main() {
    puts("C,IA_abs,IB_abs,K");
    double c;
    while(scanf("%lf",&c)==1) {
        V a=initial(c);
        for(double r=1+start;r<R;) {
            double h=min({.005,.005*(r-1),R-r});
            auto inc=[&](double t,V d){ V y=a; for(int j=0;j<6;j++)y[j]+=t*d[j]; return y; };
            V k=rhs(r,c,a),l=rhs(r+h/2,c,inc(h/2,k)),m=rhs(r+h/2,c,inc(h/2,l)),n=rhs(r+h,c,inc(h,m));
            for(int j=0;j<6;j++) a[j]+=h/6*(k[j]+2.*l[j]+2.*m[j]+n[j]);
            r+=h;
        }
        for(int j=0;j<2;j++) {
            double b=j?-c:c,q=1/(R*R);
            Z J=q/R*((.5*q-.5*I*(w-b*q))*a[2*j]-a[2*j+1]/R);
            a[4+j]+=R*weight(R,-b)*a[2-2*j]*J;
        }
        printf("%.12g,%.17g,%.17g,%.17g\n",c,abs(a[4]),abs(a[5]),norm(a[5]/a[4]));
    }
}
