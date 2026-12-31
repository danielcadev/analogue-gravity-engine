// Independent frequency-domain reference. H and dH/dx; x = r + log((r-1)/(r+1))/2.
// Berti, Cardoso & Lemos gr-qc/0408099, eqs. (12), (39)-(41). Units D=B=c=1.
#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>
using namespace std;
using C=complex<double>;
constexpr C I(0.,1.);
struct Pair { C h,d; };
Pair operator+(Pair a,Pair b){return {a.h+b.h,a.d+b.d};}
Pair operator*(double v,Pair a){return {v*a.h,v*a.d};}

double radius(double x) {
    double y=x>1.5?log(x-1):2*(x-1)+log(2.);
    for(int j=0;j<9;j++) {
        double r=1+exp(y);
        y-=(r+0.5*(y-log(r+1))-x)*(r+1)/(r*r);
    }
    return 1+exp(y);
}
struct Wave {
    double m,w;
    Pair rhs(double r,Pair a,bool radial) const {
        double q=1/(r*r), f=1-q, k=w-m*q;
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
            C s=(j*(j+1)-2*m*w-m*m+.25)*a[n-1];
            if(n>=2) s+=2.*I*w*double(n-2)*a[n-2];
            j=n-3;
            if(n>=3) s+=(-2*j*(j+2)+2*m*m-1.5)*a[n-3];
            j=n-5;
            if(n>=5) s+=(j*(j+3)+1.25)*a[n-5];
            a[n]=s/(2.*I*w*double(n));
            C term=a[n]/pow(r,n);
            h+=term;
            der-=double(n)*term/r;
        }
        return {h,I*w*h+(1-1/(r*r))*der};
    }
    // Shoot from the horizon outward in x. No data from the 2D solution.
    void reference(const vector<double>& radii,double step) const {
        Pair y{1.,-I*(w-m)};
        for(size_t k=0;k+2<radii.size();k+=2)
            y=advance(y,step,radii[k],radii[k+1],radii[k+2],false);
        Pair z=far(radii.back());
        C det=conj(z.h)*z.d-z.h*conj(z.d);
        C inc=(y.h*z.d-y.d*z.h)/det, out=(conj(z.h)*y.d-conj(z.d)*y.h)/det;
        double G=norm(out)/norm(inc)-1,T2=1/norm(inc);
        printf(",%.17g,%.17g,%.17g",G,T2,G+(1-m/w)*T2);
    }
    // Calibrate the outer ports in r from infinity, without using a horizon boundary.
    void ports(int n) const {
        Pair z=far(120);
        for(int i=120*n;i>4*n;i--) {
            z=advance(z,-1./n,double(i)/n,(i-.5)/n,(i-1.)/n,true);
            if(i-1==6*n || i-1==4*n)
                printf(",%.17g,%.17g,%.17g,%.17g",z.h.real(),z.h.imag(),z.d.real(),z.d.imag());
        }
    }
};
int main() {
    vector<double> grids[2];
    for(int k=0;k<2;k++) {
        int n=200<<k;
        for(int j=-32*n;j<=192*n;j++) grids[k].push_back(radius(j/(2.*n)));
    }
    printf("m,w,G200,T200,W200,G400,T400,W400");
    for(int n:{200,400}) for(int r:{6,4}) printf(",hr%d_%d,hi%d_%d,dr%d_%d,di%d_%d",r,n,r,n,r,n,r,n);
    puts("");
    for(int m:{1,2,-1}) for(int j=(m==1?16:m==2?40:20);
            j<=(m==1?52:m==2?92:50);j+=m<0?10:1) {
        Wave wave{double(m),j/40.};
        printf("%d,%.17g",m,wave.w);
        wave.reference(grids[0],.005); wave.reference(grids[1],.0025);
        wave.ports(200); wave.ports(400); puts("");
    }
}
