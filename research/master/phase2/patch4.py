p="/home/noahh/zerop/cpp/zerop_fe_gpu.cu"; s=open(p).read()
def rep(a,b,cnt=1):
    global s
    assert s.count(a)==cnt,(s.count(a),a[:100]); s=s.replace(a,b)
rep("    size_t cubbytes=0;bool ping=false;MemTracker* tr=nullptr;const float* bias=nullptr;\n",
    "    size_t cubbytes=0;bool ping=false;MemTracker* tr=nullptr;const float* bias=nullptr;\n    int DX=0;const uint16_t* xt=nullptr;DevBuf qx;   // optional extra Stage-1 block (summed vector): dot(qx,xt) added\n")
rep('''            if(st!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("cublasGemmEx failed");
        }else{''','''            if(st!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("cublasGemmEx failed");
            if(DX>0){
                st=cublasGemmEx(blas,CUBLAS_OP_T,CUBLAS_OP_N,tile_n,b,DX,&one,
                    xt+(size_t)target0*DX,CUDA_R_16F,DX,qx.as<uint16_t>(),CUDA_R_16F,DX,&one,
                    scores.as<float>(),CUDA_R_32F,ldc,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT);
                if(st!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("cublasGemmEx (extra) failed");
            }
        }else{''')
rep("std::string cands_tsv,s1_bias,","std::string cands_tsv,s1_bias,s1x_t,s1x_q,")
rep("float len_norm=0.0f;float s1_bias_w=1.0f;","float len_norm=0.0f;float s1_bias_w=1.0f;int s1x_dim=256;")
rep('''        else if(arg=="--s1-bias-w"){''','''        else if(arg=="--s1-extra"){if(a+2>=argc){rc=1;return false;}o.s1x_t=argv[++a];o.s1x_q=argv[++a];}
        else if(arg=="--s1-extra-dim"){if(a+1>=argc){rc=1;return false;}o.s1x_dim=std::stoi(argv[++a]);}
        else if(arg=="--s1-bias-w"){''')
rep('''            d_s1bias.reset(nb);memcpy_h2d(d_s1bias.p,hb.data(),nb,&mem);selector.bias=d_s1bias.as<float>();
        }''','''            d_s1bias.reset(nb);memcpy_h2d(d_s1bias.p,hb.data(),nb,&mem);selector.bias=d_s1bias.as<float>();
        }
        DevBuf d_s1x(&mem);std::vector<uint16_t> h_s1xq;
        if(!opt.s1x_t.empty()){
            // extra Stage-1 block: fp16 target vectors (target DB order, weight folded in) and query vectors (query DB order)
            int DX=opt.s1x_dim;auto rd=[&](const std::string& f,size_t n){std::ifstream fi(f,std::ios::binary|std::ios::ate);
                if(!fi)throw std::runtime_error("cannot open "+f);size_t nb=(size_t)fi.tellg();
                if(nb!=n*(size_t)DX*2u)throw std::runtime_error(f+": size != n * dim * 2");
                std::vector<uint16_t> v(n*(size_t)DX);fi.seekg(0);fi.read((char*)v.data(),nb);return v;};
            std::vector<uint16_t> ht=rd(opt.s1x_t,tdb.hdr->n_doms);h_s1xq=rd(opt.s1x_q,qdb.hdr->n_doms);
            d_s1x.reset(ht.size()*2);memcpy_h2d(d_s1x.p,ht.data(),ht.size()*2,&mem);
            selector.DX=DX;selector.xt=d_s1x.as<uint16_t>();selector.qx.tr=&mem;selector.qx.reset((size_t)batch_cap*DX*2);
        }
        auto upload_qx=[&](size_t qb,int b){
            if(selector.DX<=0)return;int DX=selector.DX;std::vector<uint16_t> v((size_t)b*DX);
            for(int z=0;z<b;z++)memcpy(v.data()+(size_t)z*DX,h_s1xq.data()+(size_t)qids[qb+z]*DX,(size_t)DX*2);
            memcpy_h2d(selector.qx.p,v.data(),v.size()*2,&mem);
        };''')
rep('''                memcpy_h2d(selector.self.p,self_tids.data()+qb,(size_t)b*sizeof(int),&mem);
                selector.reset_batch(b);''','''                memcpy_h2d(selector.self.p,self_tids.data()+qb,(size_t)b*sizeof(int),&mem);
                upload_qx(qb,b);
                selector.reset_batch(b);''',2)
rep('[--s1-bias F32FILE [--s1-bias-w W]]\\n";','[--s1-bias F32FILE [--s1-bias-w W]] [--s1-extra T_F16 Q_F16 [--s1-extra-dim 256]]\\n";')
rep('<<"  \\"s1_bias\\": \\""','<<"  \\"s1_extra\\": \\""<<json_escape(opt.s1x_t)<<"\\",\\n  \\"s1_bias\\": \\""')
open(p,"w").write(s); print("patched")
