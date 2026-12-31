// Phase 6. Flux basis for circular ports only. No information from inside the detector.
// Reuse Wave from phase 1, not the scattering reference shot from the horizon.
#include <cmath>
#include <complex>
#include <cstdio>
using namespace std;
using C=complex<double>;
constexpr C I(0.,1.);
struct Pair { C h,d; };
Pair operator+(Pair a,Pair b){return {a.h+b.h,a.d+b.d};}
Pair operator*(double v,Pair a){return {v*a.h,v*a.d};}

struct Wave {
    double m,w,spin;
    Pair rhs(double r,Pair a,bool radial) const {
        double q=1/(r*r), f=1-q, k=w-spin*m*q;
        double V=k*k-f*q*(m*m-.25+1.25*q);
        double scale=radial?1/f:1.;
        return {scale*a.d, -scale*V*a.h};
    }
    Pair advance(Pair a,double step,double left,double mid,double right,bool radial) const {
        auto b=rhs(left,a,radial);
        auto c=rhs(mid,a+(step/2)*b,radial);
        auto d=rhs(mid,a+(step/2)*c,radial);
        auto e=rhs(right,a+step*d,radial);
        return a+(step/6)*(b+2.*(c+d)+e);
    }
    // H_out = exp(i w x) sum a_j/r^j. Omit the common unit phase at the start.
    Pair far(double r) const {
        C a[13]={1.};
        C h=1.,der=0.;
        for(int n=1;n<=12;n++) {
            double j=n-1;
            C s=(j*(j+1)-2*spin*m*w-m*m+.25)*a[n-1];
            if(n>=2) s+=2.*I*w*double(n-2)*a[n-2];
            j=n-3;
            if(n>=3) s+=(-2*j*(j+2)+(1+spin*spin)*m*m-1.5)*a[n-3];
            j=n-5;
            if(n>=5) s+=(j*(j+3)+1.25)*a[n-5];
            a[n]=s/(2.*I*w*double(n));
            C term=a[n]/pow(r,n);
            h+=term;
            der-=double(n)*term/r;
        }
        return {h,I*w*h+(1-1/(r*r))*der};
    }
};
int main() {
    double w;
    int spin;
    constexpr int n=400;
    while(scanf("%d %lf",&spin,&w)==2) for(int m=-5;m<=5;m++) {
        Wave wave{double(m),w,double(spin)};
        Pair z=wave.far(120);
        for(int i=120*n;i>24*n;i--) {
            z=wave.advance(z,-1./n,double(i)/n,(i-.5)/n,(i-1.)/n,true);
            if((i-1)%(4*n)==0 && i-1<=64*n)
                printf("%d %d %.17g %d %.17g %.17g %.17g %.17g\n",
                       spin,m,w,(i-1)/n,z.h.real(),z.h.imag(),z.d.real(),z.d.imag());
        }
    }
}
