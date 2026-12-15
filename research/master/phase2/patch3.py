p="/home/noahh/zerop/cpp/zerop_fe_gpu.cu"; s=open(p).read()
def rep(a,b,cnt=1):
    global s
    assert s.count(a)==cnt,(s.count(a),a[:100]); s=s.replace(a,b)
rep('''                                        int tile_n, int batch_q, int ldc, uint32_t target0) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tile_n * batch_q) return;
    int qi = idx / tile_n;
    int local_t = idx - qi * tile_n;
    uint32_t tid = target0 + (uint32_t)local_t;
    float s = scores[(size_t)qi * ldc + local_t];''','''                                        int tile_n, int batch_q, int ldc, uint32_t target0,
                                        const float* __restrict bias) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tile_n * batch_q) return;
    int qi = idx / tile_n;
    int local_t = idx - qi * tile_n;
    uint32_t tid = target0 + (uint32_t)local_t;
    float s = scores[(size_t)qi * ldc + local_t];
    if (bias) s -= bias[tid];   // hubness correction (CSLS): s(q,t) - a * r_t''')
rep("    size_t cubbytes=0;bool ping=false;MemTracker* tr=nullptr;\n","    size_t cubbytes=0;bool ping=false;MemTracker* tr=nullptr;const float* bias=nullptr;\n")
rep("keys_in.as<uint64_t>(),vals_in.as<uint32_t>(),tile_n,b,ldc,target0);","keys_in.as<uint64_t>(),vals_in.as<uint32_t>(),tile_n,b,ldc,target0,bias);")
rep("std::string cands_tsv,q_input,","std::string cands_tsv,s1_bias,q_input,")
rep("float len_norm=0.0f;\n};","float len_norm=0.0f;float s1_bias_w=1.0f;\n};")
rep('        else if(arg=="--gate-enable")o.gate=true;\n','''        else if(arg=="--gate-enable")o.gate=true;
        else if(arg=="--s1-bias"){if(a+1>=argc){rc=1;return false;}o.s1_bias=argv[++a];}
        else if(arg=="--s1-bias-w"){if(!nf(o.s1_bias_w,"--s1-bias-w"))return false;}
''')
rep('''        Stage1Selector selector;
        if(Q_cnt>0&&!dense_stage1_free)selector.init(&mem,batch_cap,Ksel,max_tile_domains,D0);''','''        Stage1Selector selector;
        if(Q_cnt>0&&!dense_stage1_free)selector.init(&mem,batch_cap,Ksel,max_tile_domains,D0);
        DevBuf d_s1bias(&mem);
        if(!opt.s1_bias.empty()){
            // per-target Stage-1 bias (float32, target DB entry order); Stage-1 score = dot - w * bias
            std::ifstream fb(opt.s1_bias,std::ios::binary|std::ios::ate);if(!fb)throw std::runtime_error("cannot open --s1-bias");
            size_t nb=(size_t)fb.tellg();if(nb!=(size_t)tdb.hdr->n_doms*4u)throw std::runtime_error("--s1-bias size != 4 * n_targets");
            std::vector<float> hb(tdb.hdr->n_doms);fb.seekg(0);fb.read((char*)hb.data(),nb);
            for(auto& x:hb)x*=opt.s1_bias_w;
            d_s1bias.reset(nb);memcpy_h2d(d_s1bias.p,hb.data(),nb,&mem);selector.bias=d_s1bias.as<float>();
        }''')
rep('<<"  \\"cands_tsv\\": \\""','<<"  \\"s1_bias\\": \\""<<json_escape(opt.s1_bias)<<"\\",\\n  \\"s1_bias_w\\": "<<opt.s1_bias_w<<",\\n  \\"cands_tsv\\": \\""')
rep('[--len-norm P]\\n";','[--len-norm P] [--s1-bias F32FILE [--s1-bias-w W]]\\n";')
open(p,"w").write(s); print("patched")
