// Phase 10. Same radial FD5, periodic FD6 and RK4 as ../phase1-2/engine.cpp.
// The background now depends on both r and angle. No modal decomposition on device.
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <vector>
using namespace std;
#define HD __device__ __forceinline__
#define HIP(call) do { hipError_t e=(call); if(e!=hipSuccess) throw runtime_error(hipGetErrorString(e)); } while(0)
struct Grid {
    int n, nr, na, steps, stride, snap;
    int rings[18], count;
    double dt, dr60, da60;
    int size() const {return nr*3*na;}
};
// Derivatives multiplied by 60 h. The last two rows at the outflow
// use degree-four one-sided polynomials, no artificial wall at the drain.
template<class T> HD T at(const double* p,int k) {
    T v;
    __builtin_memcpy(&v,p+k,sizeof(T));
    return v;
}
template<class T> HD void put(double* p,int k,T v) {
    __builtin_memcpy(p+k,&v,sizeof(T));
}
template<class T> HD T up(const double* p,int s,int i,int end) {
    auto u=[=](int k) { return at<T>(p,k); };
    if (i==end)
        return 125.*u(0)-240*u(-s)+180*u(-2*s)-80*u(-3*s)+15*u(-4*s);
    if (i==end-1)
        return 15*u(s)+50*u(0)-90*u(-s)+30*u(-2*s)-5*u(-3*s);
    if (i==1)
        return -15*u(-s)-50*u(0)+90*u(s)-30*u(2*s)+5*u(3*s);
    if (i==2)
        return 5*(u(-2*s)-u(2*s))+40*(u(s)-u(-s));
    return -2*u(-3*s)+15*u(-2*s)-60*u(-s)+20*u(0)+30*u(s)-3*u(2*s);
}
template<bool wrap,class T>
HD T angular(const double* p,int j,int mask) {
    if constexpr(wrap) {
        return 45*(p[(j+1)&mask]-p[(j-1)&mask])-9*(p[(j+2)&mask]-p[(j-2)&mask])
             + (p[(j+3)&mask]-p[(j-3)&mask]);
    } else {
        return 45*(at<T>(p,j+1)-at<T>(p,j-1))-9*(at<T>(p,j+2)-at<T>(p,j-2))
             +(at<T>(p,j+3)-at<T>(p,j-3));
    }
}
struct Buffers {
    double *a,*b,*c,*sum,*trace,*snap,*input;
};
template<int stage,class T>
HD void rk(double* a,double* out,double* acc,int k,T d) {
    if constexpr(stage==1) {put(acc,k,d); put(out,k,at<T>(a,k)+0.5*d);}
    if constexpr(stage==2) {put(acc,k,at<T>(acc,k)+2*d); put(out,k,at<T>(a,k)+0.5*d);}
    if constexpr(stage==3) {put(acc,k,at<T>(acc,k)+2*d); put(out,k,at<T>(a,k)+d);}
    if constexpr(stage==4) {put(a,k,at<T>(a,k)+(at<T>(acc,k)+d)*(1./6.));}
}

// D_t Q and D_t L include both derivatives of the background velocity.
template<int stage> __global__ void sweep(Grid g,Buffers b,int it) {
    const int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx>=g.nr*g.na) return;
    const int N=g.na,i=idx/N,j=idx%N,s=3*N,end=g.nr-1,k=i*s+j;
    const double* x=stage==1?b.a:(stage==3?b.c:b.b);
    double* y=stage==2?b.c:b.b;
    const double *p=x+i*s, *q=p+N, *l=q+N;
    const int W=g.nr*N;
    const double* field=b.input+N+2*g.steps+1+idx;
    const double v=field[0], Om=field[W], vr=field[2*W], Or=field[3*W],
                 va=field[4*W], Oa=field[5*W], ir=field[6*W];
    const double Q=0.5*(q[j]-p[j]);
    const double ap=g.da60*angular<true,double>(p,j,N-1);
    const double am=g.da60*angular<true,double>(q,j,N-1);
    const double al=g.da60*angular<true,double>(l,j,N-1);
    const double common=ir*Q+ir*ir*al, shear=vr*Q+Or*l[j];
    const double dp=(v+1)>=0 ? up<double>(p+j,s,i,end) : -up<double>(p+j,-s,end-i,end);
    const double fp=-(v+1)*g.dr60*dp - Om*ap + common+shear;
    double fl;
    if(i==end) {
        int t=2*it+(stage<=2?1:2);
        (stage==4?b.a:y)[k+N]=b.input[j]*b.input[N+t];
        fl=0.5*((1+v)*ap+(1-v)*am)-Om*al-va*Q-Oa*l[j];
    } else {
        double fm=(v-1)*g.dr60*up<double>(q+j,-s,end-i,end)-Om*am+common-shear;
        rk<stage>(b.a,y,b.sum,k+N,g.dt*fm);
        fl=v*g.dr60*up<double>(l+j,-s,end-i,end)+0.5*(ap+am)-Om*al-va*Q-Oa*l[j];
    }
    rk<stage>(b.a,y,b.sum,k,g.dt*fp);
    rk<stage>(b.a,y,b.sum,k+2*N,g.dt*fl);
}
__global__ void gather(Grid g,Buffers b,int frame) {
    const int k=blockIdx.x*blockDim.x+threadIdx.x;
    const int s=3*g.na;
    if(k<g.count*s) b.trace[frame*g.count*s+k]=b.a[g.rings[k/s]*s+k%s];
}
void evolve(Grid g,Buffers b,int steps) {
    const int blocks=(g.nr*g.na+127)/128;
    for (int t=0;t<=steps;++t) {
        if(t%g.stride==0) gather<<<(g.count*3*g.na+127)/128,128>>>(g,b,t/g.stride);
        if(t%g.snap==0) HIP(hipMemcpyAsync(b.snap+(t/g.snap)*g.size(),b.a,
                                      g.size()*sizeof(double),hipMemcpyDeviceToDevice));
        if(t==steps) break;
        sweep<1><<<blocks,128>>>(g,b,t);
        sweep<2><<<blocks,128>>>(g,b,t);
        sweep<3><<<blocks,128>>>(g,b,t);
        sweep<4><<<blocks,128>>>(g,b,t);
    }
    HIP(hipGetLastError());
    HIP(hipDeviceSynchronize());
}
int main(int argc,char** argv) try {
    if(argc!=3) throw runtime_error("expected n and span");
    int n=atoi(argv[1]);
    if(n!=16 && n!=32 && n!=64) throw runtime_error("unexpected grid");
    int span=atoi(argv[2]);
    if(span!=68 && span!=84) throw runtime_error("span");
    const int nr=15*n/16, na=n<32 ? 32 : 64;
    Grid g{n,span*nr+1,na,3840*n,n/4,20*n,{},2,1./(5*n),nr/60.,na/(120.*acos(-1.))};
    g.rings[1]=2*nr/15;   // r = 0.8
    for(int R=24;R<span;R+=4) g.rings[g.count++]=R*nr-2*nr/3;
    g.rings[g.count++]=span*nr;
    hipDeviceProp_t prop{};
    HIP(hipGetDeviceProperties(&prop,0));
    fprintf(stderr,"%s %s n=%d\n",prop.name,prop.gcnArchName,n);
    if(string(prop.gcnArchName).find("gfx1200")!=0) throw runtime_error("expected gfx1200");
    int sz=g.size(),ni=g.na+2*g.steps+1+7*g.na*g.nr;
    int nt=(g.steps/g.stride+1)*g.count*3*g.na, ns=(g.steps/g.snap+1)*sz;
    vector<double> input(ni),output(nt+ns);
    ifstream in("work/load.bin",ios::binary);
    if(!in.read(reinterpret_cast<char*>(input.data()),8*ni)||in.peek()!=EOF)
        throw runtime_error("input size");
    double* base;
    HIP(hipMalloc(&base,(ni+4*sz+ns+nt)*8UL));
    auto a=base+ni;
    Buffers b{a,a+sz,a+2*sz,a+3*sz,a+4*sz,a+4*sz+nt,base};
    HIP(hipMemcpy(base,input.data(),8*ni,hipMemcpyHostToDevice));
    HIP(hipMemset(b.a,0,8*sz));
    evolve(g,b,g.steps);
    HIP(hipMemcpy(output.data(),b.trace,output.size()*8,hipMemcpyDeviceToHost));
    HIP(hipFree(base));
    for(auto v:output) if(!isfinite(v)) throw runtime_error("nonfinite fields");
    ofstream out("work/state.bin",ios::binary);
    if(!out.write(reinterpret_cast<char*>(output.data()),output.size()*8))
        throw runtime_error("write error");
    return 0;
} catch(const exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
