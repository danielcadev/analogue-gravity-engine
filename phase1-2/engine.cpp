// Analogue Gravity Engine. One grid point per HIP thread or SIMD lane.
// SoA within each radial row: w+, w-, L. All time levels are real FP64.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#define HD __host__ __device__ __forceinline__
#define HIP(call) do { hipError_t e=(call); if(e!=hipSuccess) throw std::runtime_error(hipGetErrorString(e)); } while(0)
#else
#include <omp.h>
#define HD inline __attribute__((always_inline))
#endif

using namespace std;
using Vec=vector<double>;
using Clock=chrono::steady_clock;
struct Grid {
    int n, nr, na, steps, stride, snap;
    int rings[5];
    double dt, dr60, da60;
    HD int size() const { return nr*3*na; }
};
Grid grid(int n) {
    const bool c=n==160;
    Grid g{n, (c?2:8)*n+1, c?64:8*n/5, c?1600:512*n, c?1:n/10, c?160:16*n,
           {0,c?n/10:n/2,c?n/2:7*n/2,c?n:11*n/2,c?2*n:8*n}, 0.25/n, n/60., 0.};
    g.da60=g.na/(120.*3.14159265358979323846);
    return g;
}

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

// P=(w+ + w-)/2, Q=(w- - w+)/2. D_t P=Q_r+Q/r+L_theta/r²,
// D_t Q=P_r-v'Q-Omega'L, D_t L=P_theta. No m or omega in this operator.
template<int stage,bool wrap,class T=double>
HD void point(Grid g, Buffers b, int i, int j, double ir, int it) {
    const int N=g.na, s=3*N, end=g.nr-1, k=i*s+j;
    const double* x=stage==1?b.a:(stage==3?b.c:b.b);
    double* y=stage==2?b.c:b.b;
    const double *p=x+i*s, *q=p+N, *l=q+N;
    const double Om=ir*ir;
    const T Q=0.5*(at<T>(q,j)-at<T>(p,j));
    const T ap=g.da60*angular<wrap,T>(p,j,N-1);
    const T am=g.da60*angular<wrap,T>(q,j,N-1);
    const T al=g.da60*angular<wrap,T>(l,j,N-1);
    const T common=ir*Q+Om*al, shear=Om*(Q-2*ir*at<T>(l,j));
    const T dp=i>=g.n/2 ? up<T>(p+j,s,i,end) : -up<T>(p+j,-s,end-i,end);
    const T fp=(ir-1)*g.dr60*dp - Om*ap + common+shear;
    T fl;
    if (i==end) {
        // Prescribed incoming characteristic, evaluated at the RK substep.
        const int t=2*it+(stage<=2?1:2);
        put(stage==4?b.a:y,k+N,at<T>(b.input,j)*b.input[N+t]);
        fl=0.5*((1-ir)*ap+(1+ir)*am)-Om*al;
    } else {
        const T fm=-(ir+1)*g.dr60*up<T>(q+j,-s,end-i,end) - Om*am + common-shear;
        rk<stage>(b.a,y,b.sum,k+N,g.dt*fm);
        fl=-ir*g.dr60*up<T>(l+j,-s,end-i,end)+0.5*(ap+am)-Om*al;
    }
    rk<stage>(b.a,y,b.sum,k,g.dt*fp);
    rk<stage>(b.a,y,b.sum,k+2*N,g.dt*fl);
}

#ifdef __HIPCC__
template<int stage> __global__ void sweep(Grid g,Buffers b,int it) {
    const int k=blockIdx.x*blockDim.x+threadIdx.x;
    const int i=k/g.na, j=k%g.na;
    if(i<g.nr) point<stage,true>(g,b,i,j,b.input[g.na+2*g.steps+1+i],it);
}
__global__ void gather(Grid g,Buffers b,int frame) {
    const int k=blockIdx.x*blockDim.x+threadIdx.x;
    const int s=3*g.na;
    if(k<5*s) b.trace[frame*5*s+k]=b.a[g.rings[k/s]*s+k%s];
}
void evolve(Grid g,Buffers b,int steps) {
    const int blocks=(g.nr*g.na+127)/128;
    for (int t=0;t<=steps;++t) {
        if(t%g.stride==0) gather<<<(15*g.na+127)/128,128>>>(g,b,t/g.stride);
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
#else
template<int stage> inline void sweep(Grid g,Buffers b,int t) {
    #pragma omp for schedule(static)
    for (int i=0;i<g.nr;++i) {
        const double ir=b.input[g.na+2*g.steps+1+i];
        for (int j=0;j<3;++j) point<stage,true>(g,b,i,j,ir,t);
        // Unaligned AVX2 loads avoid gathering periodic neighbors in the bulk.
        typedef double V4 __attribute__((vector_size(32)));
        int j=3;
        for (;j+3<g.na-3;j+=4) point<stage,false,V4>(g,b,i,j,ir,t);
        for (;j<g.na;++j) point<stage,true>(g,b,i,j,ir,t);
    }
}
void evolve(Grid g,Buffers b,int steps) {
    #pragma omp parallel
    {
        for(int t=0;t<=steps;++t) {
            // Stage 1 only reads A. Its barrier protects the sample copied here.
            #pragma omp masked
            {
                int s=3*g.na;
                if(t%g.stride==0) for(int j=0;j<5;j++)
                    memcpy(b.trace+(t/g.stride*5+j)*s,b.a+g.rings[j]*s,s*sizeof(double));
                if(t%g.snap==0) memcpy(b.snap+(t/g.snap)*g.size(),b.a,g.size()*sizeof(double));
            }
            if(t==steps) break;
            sweep<1>(g,b,t);
            sweep<2>(g,b,t);
            sweep<3>(g,b,t);
            sweep<4>(g,b,t);
        }
    }
}
#endif

int main(int argc,char** argv) try {
    if(argc!=6) throw runtime_error("engine n case threads {pilot|once|bench} prefix");
    int n=stoi(argv[1]), threads=stoi(argv[3]);
    string name=argv[2], mode=argv[4], prefix=argv[5];
    if(n!=20 && n!=40 && n!=80 && n!=160) throw runtime_error("unknown resolution");
    Grid g=grid(n);
    int sz=g.size(), ni=g.na+2*g.steps+1+g.nr,
        nt=(g.steps/g.stride+1)*15*g.na, ns=(g.steps/g.snap+1)*sz;
    Vec hostin(ni+sz), hostout(nt+ns);
    ifstream in("work/"+name+".in",ios::binary);
    if(!in.read(reinterpret_cast<char*>(hostin.data()),hostin.size()*8) || in.peek()!=EOF)
        throw runtime_error("check input size");
    size_t total=4*sz+ni+nt+ns;
    double* base;
#ifdef __HIPCC__
    hipDeviceProp_t prop{};
    HIP(hipGetDeviceProperties(&prop,0));
    fprintf(stderr,"GPU %s %s\n",prop.name,prop.gcnArchName);
    if(string(prop.gcnArchName).find("gfx1200")!=0) throw runtime_error("expected gfx1200");
    HIP(hipMalloc(&base,total*8));
#else
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    #pragma omp parallel
    {
        #pragma omp single
        if(omp_get_num_threads()!=threads) abort();
    }
    Vec pool(total);
    base=pool.data();
#endif
    // contiguous [profile,forcing,1/r,initial | B,C,sum | traces,snapshots]
    auto a=base+ni;
    Buffers b{a,a+sz,a+2*sz,a+3*sz,a+4*sz,a+4*sz+nt,base};
    const bool pilot=mode=="pilot", bench=mode=="bench";
    int reps=pilot?3:bench?5:1;
    for(int k=(pilot||bench)?0:1;k<=reps;++k) {
        int steps=(pilot || k==0)?min(2048,g.steps):g.steps;
        auto start=Clock::now();
#ifdef __HIPCC__
        HIP(hipMemcpy(base,hostin.data(),hostin.size()*8,hipMemcpyHostToDevice));
        HIP(hipDeviceSynchronize());
#else
        memcpy(base,hostin.data(),hostin.size()*8);
#endif
        auto begin=Clock::now();
        evolve(g,b,steps);
        auto finish=Clock::now();
        if(steps==g.steps) {
#ifdef __HIPCC__
            HIP(hipMemcpy(hostout.data(),b.trace,hostout.size()*8,hipMemcpyDeviceToHost));
            HIP(hipDeviceSynchronize());
#else
            memcpy(hostout.data(),b.trace,hostout.size()*8);
#endif
        }
        auto end=Clock::now();
        printf("%s,%d,%d,%d,%d,%.9f,%.9f\n",name.c_str(),threads,k,steps,g.na,
               chrono::duration<double>(finish-begin).count(),chrono::duration<double>(end-start).count());
        fflush(stdout);
        if(steps==g.steps) {
            for(double v:hostout) if(!isfinite(v)) throw runtime_error("non-finite field");
            string file=prefix+"_"+name+".bin";
            if(k==1) {
                ofstream out(file,ios::binary);
                if(!out.write(reinterpret_cast<char*>(hostout.data()),hostout.size()*8))
                    throw runtime_error("output write failed");
            } else {
                ifstream raw(file,ios::binary);
                Vec first(hostout.size());
                if(!raw.read(reinterpret_cast<char*>(first.data()),first.size()*8) ||
                   memcmp(first.data(),hostout.data(),first.size()*8)!=0)
                    throw runtime_error("nonrepeatable output");
            }
        }
    }
#ifdef __HIPCC__
    HIP(hipFree(base));
#endif
    return 0;
} catch(const exception& e) { fprintf(stderr,"ERROR %s\n",e.what()); return 1; }
