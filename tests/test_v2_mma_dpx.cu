// Standalone unit tests for the V2 MMA/DPX kernel.  The implementation file is
// included so the exact production device functions are tested rather than a copy.
#define main sw_fast_0p_gpu_application_main
#include "../cpp/sw_fast_0p_gpu.cu"
#undef main

#include <numeric>
#include <random>

#define TEST_CUDA(x) do{cudaError_t e_=(x);if(e_!=cudaSuccess){std::cerr<<"CUDA error at line "<<__LINE__<<": "<<cudaGetErrorString(e_)<<"\n";return false;}}while(0)

__global__ void test_mma_mapping_kernel(const PackedResidue* qpack,const PackedResidue* tpack,int* out){
    if(threadIdx.x>=32)return;
    const int lane=threadIdx.x;
    const int group=lane>>2;
    const int tig=lane&3;
    #pragma unroll
    for(int rb=0;rb<2;rb++){
        int dot[4];
        v2_compute_dots_stream(qpack,tpack,0,0,32,0,8,0,rb,0,dot);
        #pragma unroll
        for(int z=0;z<4;z++){
            int row=rb*16+group+(z>=2?8:0);
            int col=tig*2+(z&1);
            out[row*8+col]=dot[z];
        }
    }
}

__global__ void test_dpx_kernel(const uint32_t* a,const uint32_t* b,const uint32_t* c,uint32_t* out,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)out[i]=v2_addmax16x2(a[i],b[i],c[i]);
}

static bool test_mma_mapping(){
    std::mt19937 rng(12345);
    std::vector<PackedResidue> hq(32),ht(8);
    for(auto& r:hq){for(int k=0;k<56;k++)r.feat[k]=(int8_t)(k<55?(int)(rng()%181)-90:0);r.rscale=0.01f;r.aa=0;r.pad[0]=r.pad[1]=r.pad[2]=0;}
    for(auto& r:ht){for(int k=0;k<56;k++)r.feat[k]=(int8_t)(k<55?(int)(rng()%181)-90:0);r.rscale=0.01f;r.aa=0;r.pad[0]=r.pad[1]=r.pad[2]=0;}
    // Put nonzero byte patterns in metadata.  Correct fragment construction must
    // never allow bytes 56..63 to contribute to the dot product.
    for(auto& r:hq){r.rscale=123456.0f;r.aa=255;}
    for(auto& r:ht){r.rscale=-98765.0f;r.aa=255;}
    PackedResidue *dq=nullptr,*dt=nullptr;int* dout=nullptr;
    TEST_CUDA(cudaMalloc(&dq,hq.size()*sizeof(PackedResidue)));
    TEST_CUDA(cudaMalloc(&dt,ht.size()*sizeof(PackedResidue)));
    TEST_CUDA(cudaMalloc(&dout,32*8*sizeof(int)));
    TEST_CUDA(cudaMemcpy(dq,hq.data(),hq.size()*sizeof(PackedResidue),cudaMemcpyHostToDevice));
    TEST_CUDA(cudaMemcpy(dt,ht.data(),ht.size()*sizeof(PackedResidue),cudaMemcpyHostToDevice));
    test_mma_mapping_kernel<<<1,32>>>(dq,dt,dout);
    TEST_CUDA(cudaGetLastError());TEST_CUDA(cudaDeviceSynchronize());
    std::vector<int> got(32*8);TEST_CUDA(cudaMemcpy(got.data(),dout,got.size()*sizeof(int),cudaMemcpyDeviceToHost));
    for(int row=0;row<32;row++)for(int col=0;col<8;col++){
        int ref=0;
        for(int k=0;k<55;k++)ref+=(int)hq[row].feat[k]*(int)ht[col].feat[k];
        if(got[row*8+col]!=ref){std::cerr<<"MMA mapping mismatch row "<<row<<" col "<<col<<" got "<<got[row*8+col]<<" ref "<<ref<<"\n";return false;}
    }
    cudaFree(dq);cudaFree(dt);cudaFree(dout);
    std::cout<<"PASS mma_m16n8k32_fragment_mapping\n";
    return true;
}

static bool test_dpx_edge_cases(){
    std::vector<int> vals={-32768,-32767,-32000,-28000,-1024,-1,0,1,1024,28000,32749,32750,32751,32766,32767};
    std::vector<uint32_t> a,b,c;
    for(int alo:vals)for(int ahi:vals){
        uint32_t av=v2_pack16(alo,ahi),bv=v2_pack16((alo+17)&0xffff,(ahi-31)&0xffff),cv=v2_pack16(-32000,-32000);
        a.push_back(av);b.push_back(bv);c.push_back(cv);
    }
    int n=(int)a.size();uint32_t *da,*db,*dc,*dout;
    TEST_CUDA(cudaMalloc(&da,n*4));TEST_CUDA(cudaMalloc(&db,n*4));TEST_CUDA(cudaMalloc(&dc,n*4));TEST_CUDA(cudaMalloc(&dout,n*4));
    TEST_CUDA(cudaMemcpy(da,a.data(),n*4,cudaMemcpyHostToDevice));TEST_CUDA(cudaMemcpy(db,b.data(),n*4,cudaMemcpyHostToDevice));TEST_CUDA(cudaMemcpy(dc,c.data(),n*4,cudaMemcpyHostToDevice));
    test_dpx_kernel<<<(n+127)/128,128>>>(da,db,dc,dout,n);
    TEST_CUDA(cudaGetLastError());TEST_CUDA(cudaDeviceSynchronize());
    std::vector<uint32_t> got(n);TEST_CUDA(cudaMemcpy(got.data(),dout,n*4,cudaMemcpyDeviceToHost));
    for(int i=0;i<n;i++){
        uint32_t ref=v2_addmax16x2_scalar(a[i],b[i],c[i]);
        if(got[i]!=ref){std::cerr<<"DPX edge mismatch at "<<i<<" got "<<std::hex<<got[i]<<" ref "<<ref<<std::dec<<"\n";return false;}
    }
    cudaFree(da);cudaFree(db);cudaFree(dc);cudaFree(dout);
    std::cout<<"PASS dpx_s16x2_edge_overflow_semantics\n";
    return true;
}

static bool test_classification(){
    const int ts=32000;
    if(v2_classify_flags(32749,false,ts)!=V2_SUSPECT_FLAG)return false;
    if(v2_classify_flags(32750,false,ts)!=V2_REPLAY_FLAG)return false;
    if(v2_classify_flags(32751,false,ts)!=V2_REPLAY_FLAG)return false;
    if(v2_classify_flags(100,true,ts)!=V2_REPLAY_FLAG)return false;
    if(v2_classify_flags(31999,false,ts)!=0u)return false;
    std::cout<<"PASS three_tier_saturation_classification\n";
    return true;
}

struct SynthCase{int qL;int tL;};

static bool test_kernel_parity(bool rev_mode){
    std::vector<int> lens={1,15,16,17,31,32,33,63,64,65,319,320,321,2699};
    std::vector<SynthCase> cases;
    if(rev_mode){
        for(int x:lens)cases.push_back({x,x});
        cases.push_back({1,319});cases.push_back({319,1});cases.push_back({17,65});cases.push_back({65,17});
        cases.push_back({33,321});cases.push_back({321,33});
    }else{
        // In no-reverse mode adjacent jobs are packed into low/high halfwords.
        // Each pair therefore must use the same query length, exactly like the
        // production same-query padding logic.  Adjacent unequal target lengths
        // deliberately exercise the inactive-column padding path.
        for(int x:lens){cases.push_back({x,x});cases.push_back({x,x});}
        cases.push_back({319,1});cases.push_back({319,17});
        cases.push_back({65,31});cases.push_back({65,33});
        cases.push_back({321,320});cases.push_back({321,33});
    }
    const size_t nj=cases.size();
    int maxL=2699;
    std::mt19937 rng(9377+(rev_mode?17:0));
    const float sw_scale=16.0f/2.1f;
    const int go=(int)(int16_t)std::lrintf(21.0f*sw_scale);
    const int ge=(int)(int16_t)std::lrintf(2.1f*sw_scale);
    std::vector<PackedResidue> hq((size_t)maxL);
    std::vector<QProf> hp((size_t)maxL);
    for(int i=0;i<maxL;i++){
        for(int k=0;k<56;k++)hq[i].feat[k]=(int8_t)(k<55?(int)(rng()%181)-90:0);
        hq[i].rscale=0.004f+0.000001f*(float)(rng()%1000);
        hq[i].aa=(uint8_t)(rng()%20);hq[i].pad[0]=hq[i].pad[1]=hq[i].pad[2]=0;
        hp[i].rscale=hq[i].rscale;
        hp[i].qscl=55.0f*sw_scale*hq[i].rscale;
        hp[i].bf=-0.25f+0.00001f*(float)(rng()%50000);
        hp[i].br_aligned=-0.25f+0.00001f*(float)(rng()%50000);
        hp[i].delta=(int16_t)((int)(rng()%601)-300);
        hp[i].aa=hq[i].aa<20?hq[i].aa:19;for(int z=0;z<5;z++)hp[i].pad[z]=0;
    }
    std::vector<uint64_t> toff(nj+1,0);
    for(size_t i=0;i<nj;i++)toff[i+1]=toff[i]+(uint64_t)cases[i].tL;
    std::vector<PackedResidue> ht((size_t)toff[nj]);
    for(size_t r=0;r<ht.size();r++){
        for(int k=0;k<56;k++)ht[r].feat[k]=(int8_t)(k<55?(int)(rng()%181)-90:0);
        ht[r].rscale=0.004f+0.000001f*(float)(rng()%1000);
        uint32_t ac=(uint32_t)(rng()%24);
        ht[r].aa=(uint8_t)ac;ht[r].pad[0]=ht[r].pad[1]=ht[r].pad[2]=0;
    }
    std::vector<GpuJob> hj(nj);
    for(size_t i=0;i<nj;i++){
        hj[i].tid=(uint32_t)i;hj[i].qslot=0;hj[i].admission=(uint32_t)i;hj[i].qL=(uint32_t)cases[i].qL;hj[i].tL=(uint32_t)cases[i].tL;
        hj[i].block=0;hj[i].q_res_off=0;hj[i].t_res_off=toff[i];hj[i].pad0=0;
    }
    std::vector<float> aa_pair(21*21,0.0f);
    for(int a=0;a<20;a++)for(int b=0;b<20;b++)aa_pair[(size_t)a*21+b]=1.4f*B62[a][b];

    PackedResidue *dq,*dt;QProf* dp;float* aa;void* frontier;GpuJob* dj;SWResult *dr1,*dr2;int* counter;
    TEST_CUDA(cudaMalloc(&dq,hq.size()*sizeof(PackedResidue)));TEST_CUDA(cudaMalloc(&dt,ht.size()*sizeof(PackedResidue)));
    TEST_CUDA(cudaMalloc(&dp,hp.size()*sizeof(QProf)));TEST_CUDA(cudaMalloc(&aa,aa_pair.size()*sizeof(float)));
    int stride=maxL+1;size_t frontbytes=(size_t)WARPS_PER_CTA*(size_t)stride*4u*sizeof(float);
    TEST_CUDA(cudaMalloc(&frontier,frontbytes));TEST_CUDA(cudaMalloc(&dj,nj*sizeof(GpuJob)));
    TEST_CUDA(cudaMalloc(&dr1,nj*sizeof(SWResult)));TEST_CUDA(cudaMalloc(&dr2,nj*sizeof(SWResult)));TEST_CUDA(cudaMalloc(&counter,4));
    TEST_CUDA(cudaMemcpy(dq,hq.data(),hq.size()*sizeof(PackedResidue),cudaMemcpyHostToDevice));
    TEST_CUDA(cudaMemcpy(dt,ht.data(),ht.size()*sizeof(PackedResidue),cudaMemcpyHostToDevice));
    TEST_CUDA(cudaMemcpy(dp,hp.data(),hp.size()*sizeof(QProf),cudaMemcpyHostToDevice));
    TEST_CUDA(cudaMemcpy(aa,aa_pair.data(),aa_pair.size()*sizeof(float),cudaMemcpyHostToDevice));
    TEST_CUDA(cudaMemcpy(dj,hj.data(),nj*sizeof(GpuJob),cudaMemcpyHostToDevice));
    TEST_CUDA(cudaMemset(dr1,0,nj*sizeof(SWResult)));TEST_CUDA(cudaMemset(dr2,0,nj*sizeof(SWResult)));TEST_CUDA(cudaMemset(counter,0,4));

    sw_i16_kernel<<<1,dim3(32,WARPS_PER_CTA)>>>(dj,(int)nj,dq,dp,dt,0,(int16_t*)frontier,stride,aa,rev_mode?1:0,go,ge,sw_scale,-20.0f,dr1);
    TEST_CUDA(cudaGetLastError());TEST_CUDA(cudaDeviceSynchronize());
    int nwork=rev_mode?(int)nj:((int)nj+1)/2;
    sw_i16x2_mma_kernel<<<1,dim3(32,WARPS_PER_CTA)>>>(dj,(int)nj,nwork,dq,dp,dt,0,(uint32_t*)frontier,stride,aa,rev_mode?1:0,go,ge,sw_scale,-20.0f,32767,counter,dr2);
    TEST_CUDA(cudaGetLastError());TEST_CUDA(cudaDeviceSynchronize());
    std::vector<SWResult> r1(nj),r2(nj);
    TEST_CUDA(cudaMemcpy(r1.data(),dr1,nj*sizeof(SWResult),cudaMemcpyDeviceToHost));
    TEST_CUDA(cudaMemcpy(r2.data(),dr2,nj*sizeof(SWResult),cudaMemcpyDeviceToHost));
    for(size_t i=0;i<nj;i++){
        // When both v1 and v2 flag V2_REPLAY_FLAG (>= SW_SAT_LIM), both directions are
        // discarded and replayed in FP32; v2 exits the integer sweep early at tile boundary.
        bool both_replay=(r1[i].flags==V2_REPLAY_FLAG&&r2[i].flags==V2_REPLAY_FLAG);
        if(!both_replay&&(r1[i].fwd_i16!=r2[i].fwd_i16||r1[i].rev_i16!=r2[i].rev_i16||r1[i].flags!=r2[i].flags)){
            std::cerr<<"kernel parity mismatch case "<<i<<" qL "<<cases[i].qL<<" tL "<<cases[i].tL
                     <<" v1("<<r1[i].fwd_i16<<","<<r1[i].rev_i16<<",f"<<r1[i].flags<<")"
                     <<" v2("<<r2[i].fwd_i16<<","<<r2[i].rev_i16<<",f"<<r2[i].flags<<")\n";
            return false;
        }
    }
    cudaFree(dq);cudaFree(dt);cudaFree(dp);cudaFree(aa);cudaFree(frontier);cudaFree(dj);cudaFree(dr1);cudaFree(dr2);cudaFree(counter);
    std::cout<<"PASS sw_i16x2_vs_sw_i16_"<<(rev_mode?"rev":"norev")<<"_length_parity\n";
    return true;
}

int main(){
    bool ok=true;
    ok=test_mma_mapping()&&ok;
    ok=test_dpx_edge_cases()&&ok;
    ok=test_classification()&&ok;
    ok=test_kernel_parity(false)&&ok;
    ok=test_kernel_parity(true)&&ok;
    if(!ok){std::cerr<<"test_v2_mma_dpx FAILED\n";return 1;}
    std::cout<<"test_v2_mma_dpx: all tests passed\n";
    return 0;
}
