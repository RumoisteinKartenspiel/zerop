p="/home/noahh/zerop/cpp/zerop_fe_gpu.cu"; s=open(p).read()
def rep(a,b,cnt=1):
    global s
    assert s.count(a)==cnt,(s.count(a),a[:100]); s=s.replace(a,b)
rep('#include <atomic>\n','#include <atomic>\n#include <mutex>\n#include <condition_variable>\n#include <deque>\n')
rep("static const char* B62_ORDER","static double g_t3_tracesw=0,g_t3_traceback=0,g_t3_metrics=0;\nstatic const char* B62_ORDER")
a="    if(trace_bytes)CUDA_CHECK(cudaMemset(ws.d_trace.p,0,(size_t)trace_bytes));\n"
rep(a,a+"    CUDA_CHECK(cudaDeviceSynchronize());auto pf0=std::chrono::steady_clock::now();\n")
b="    int threads=256,blocks=(int)((n+threads-1)/threads);\n    traceback3d_kernel"
rep(b,"    CUDA_CHECK(cudaDeviceSynchronize());auto pf1=std::chrono::steady_clock::now();g_t3_tracesw+=std::chrono::duration<double>(pf1-pf0).count();\n"+b)
c="    CUDA_CHECK(cudaGetLastError());\n    metrics3d_kernel"
rep(c,"    CUDA_CHECK(cudaGetLastError());\n    CUDA_CHECK(cudaDeviceSynchronize());auto pf2=std::chrono::steady_clock::now();g_t3_traceback+=std::chrono::duration<double>(pf2-pf1).count();\n    metrics3d_kernel")
d="""        ctx.tm_fast1?1:0,ws.maxL,ws.d_tm.as<uint8_t>(),ws.tm_stride,ws.d_out.as<Rescore3DResult>());
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
"""
rep(d,d+"    {auto pf3=std::chrono::steady_clock::now();g_t3_metrics+=std::chrono::duration<double>(pf3-pf2).count();}\n")
e='<<"  \\"db_load_s\\": "<<db_load_s'
rep(e,'<<"  \\"prof_t3_tracesw_s\\": "<<g_t3_tracesw<<",\\n  \\"prof_t3_traceback_s\\": "<<g_t3_traceback<<",\\n  \\"prof_t3_metrics_s\\": "<<g_t3_metrics<<",\\n"'
      '<<"  \\"gate\\": "<<(opt.gate?"true":"false")<<",\\n  \\"gate_thresh\\": "<<opt.gate_thresh<<",\\n  \\"gate_mode\\": "<<opt.gate_mode<<",\\n"'
      '<<"  \\"gate_pass_fwd\\": "<<gate_pass_fwd<<",\\n  \\"gate_pass_final\\": "<<gate_pass_final<<",\\n  \\"len_norm\\": "<<opt.len_norm<<",\\n"'
      '<<"  \\"cands_tsv\\": \\""<<json_escape(opt.cands_tsv)<<"\\",\\n"'+e)
rep("static inline SWResult decode_stage2_result(SWResult r,bool int8_prec,bool rev,float inv_sw_scale);\n\nstruct PrunedRevOutput",
"""static inline SWResult decode_stage2_result(SWResult r,bool int8_prec,bool rev,float inv_sw_scale);
// Rescoring gate (as the CPU engine): stat < thresh -> no 3D rescoring, score = rejected tail (negative, ordered by fwd)
static inline float gate_stat(float s,int n,int m,int mode){
    if(mode==1)return s/std::sqrt((float)n);
    if(mode==2)return s/std::sqrt((float)std::min(n,m));
    return s;
}
static inline float rejected_tail_score(float F){float fp=(F>0.0f)?F:0.0f;return std::min(-1e-7f,-1.0f/(1.0f+0.01f*fp));}

struct PrunedRevOutput""")
rep("""static void rescore3d_hit_batch(std::vector<std::vector<HitLite>>& batch_hits,
                                const std::vector<uint64_t>& qoff,const std::vector<int>& qlens,
                                const MmapDB& tdb,Rescore3DContext& ctx,uint64_t& pairs3d){""",
"""static void rescore3d_hit_batch(std::vector<std::vector<HitLite>>& batch_hits,
                                const std::vector<uint64_t>& qoff,const std::vector<int>& qlens,
                                const MmapDB& tdb,Rescore3DContext& ctx,uint64_t& pairs3d,bool gate=false){""")
rep("""            if(!(h.score>0.0f)){
                h.score=0.0f;h.lddt=0.0f;h.tm=0.0f;
                continue;
            }""","""            if(!(h.score>0.0f)){
                if(!(gate&&h.score<0.0f))h.score=0.0f;
                h.lddt=0.0f;h.tm=0.0f;
                continue;
            }""")
rep('''    if(opt.num_shards>1){
        std::vector<uint32_t> shard_qids;''','''    // --cands-tsv "query<TAB>target": replaces Stage 1; queries and their order come from the file
    std::unordered_map<uint32_t,std::vector<uint32_t>> cands_map;
    if(!opt.cands_tsv.empty()){
        qids.clear();self_tids.clear();
        std::ifstream ft(opt.cands_tsv);if(!ft.good()){std::cerr<<"Cannot open "<<opt.cands_tsv<<"\\n";return 1;}
        std::string line;size_t mx=0,nbad=0;
        while(std::getline(ft,line)){
            size_t t1=line.find('\\t');if(t1==std::string::npos)continue;size_t t2=line.find('\\t',t1+1);
            int qid=q_is_db?qdb.find_name(line.data(),t1):tdb.find_name(line.data(),t1);
            size_t tl=(t2==std::string::npos)?(line.size()-t1-1):(t2-t1-1);
            int tid=tdb.find_name(line.data()+t1+1,tl);
            if(qid<0||tid<0||qdb.doms[qid].L==0||tdb.doms[tid].L==0){nbad++;continue;}
            auto it=cands_map.find((uint32_t)qid);
            if(it==cands_map.end()){
                qids.push_back((uint32_t)qid);
                self_tids.push_back(opt.no_exclude_self?-1:(q_is_db?tdb.find_name(qdb.dom_name(qid),qdb.doms[qid].name_len):qid));
                it=cands_map.emplace((uint32_t)qid,std::vector<uint32_t>()).first;
            }
            it->second.push_back((uint32_t)tid);mx=std::max(mx,it->second.size());
        }
        if((int)mx>opt.topk){std::cerr<<"ERROR: --cands-tsv list longer than --topk ("<<mx<<")\\n";return 1;}
        std::cerr<<"cands-tsv: "<<qids.size()<<" queries, max list "<<mx<<", skipped lines "<<nbad<<"\\n";
    }
    if(opt.num_shards>1){
        std::vector<uint32_t> shard_qids;''')
rep('''            if(Ksel>0){
                std::vector<uint16_t> qe((size_t)b*D0);
                for(int z=0;z<b;z++)memcpy(qe.data()+(size_t)z*D0,qdb.tier0_fp16+(size_t)qids[qb+z]*D0,(size_t)D0*sizeof(uint16_t));
                memcpy_h2d(selector.qemb.p''','''            if(!opt.cands_tsv.empty()){
                cand.assign((size_t)b*(size_t)Ksel,0);candcnt.assign((size_t)b,0);
                for(int z=0;z<b;z++){const auto& v=cands_map[qids[qb+z]];int self=self_tids[(size_t)qb+(size_t)z];int c=0;
                    for(uint32_t t:v)if((int)t!=self)cand[(size_t)z*Ksel+(size_t)(c++)]=t;candcnt[z]=c;}
            }else if(Ksel>0){
                std::vector<uint16_t> qe((size_t)b*D0);
                for(int z=0;z<b;z++)memcpy(qe.data()+(size_t)z*D0,qdb.tier0_fp16+(size_t)qids[qb+z]*D0,(size_t)D0*sizeof(uint16_t));
                memcpy_h2d(selector.qemb.p''')
rep('''            }else{
                for(const auto& j:jobs)total_cells+=(uint64_t)j.qL*j.tL*(opt.rev?2u:1u);
                std::vector<SWResult> rs=execute_stage2_jobs(jobs,tdb,resident,chunk_cap_res,packst,stage2ws,s2ctx,gather_chunks);''',
'''            }else if(opt.gate){
                // pass 1: forward only (two pairs per warp); pass 2: forward+reverse for pairs whose forward score passes
                // the gate. Exact: score = F - R <= F, so a pair failing on F fails on the final score too.
                Stage2Context fctx=s2ctx;fctx.rev=false;
                for(const auto& j:jobs)total_cells+=(uint64_t)j.qL*j.tL;
                std::vector<SWResult> rs1=execute_stage2_jobs(jobs,tdb,resident,chunk_cap_res,packst,stage2ws,fctx,gather_chunks);
                std::vector<GpuJob> jobs2;std::vector<float> fv(jobs.size());std::vector<size_t> idx2;
                for(size_t e=0;e<jobs.size();e++){
                    SWResult r=decode_stage2_result(rs1[e],s2ctx.int8_prec,false,inv_sw_scale);
                    if(s2ctx.int8_prec&&(r.flags&1u)){fp32_fallbacks++;replay_cells+=(uint64_t)jobs[e].qL*jobs[e].tL;}
                    float F=r.score;fv[e]=F;
                    int z=(int)jobs[e].qslot,adm=(int)jobs[e].admission;
                    if(F>0.0f&&gate_stat(F,(int)jobs[e].qL,(int)jobs[e].tL,opt.gate_mode)>=opt.gate_thresh){jobs2.push_back(jobs[e]);idx2.push_back(e);}
                    else if(adm<(int)batch_hits[z].size())batch_hits[z][adm].score=rejected_tail_score(F);
                }
                gate_pass_fwd+=jobs2.size();
                for(const auto& j:jobs2)total_cells+=(uint64_t)j.qL*j.tL*2u;
                std::vector<SWResult> rs2=execute_stage2_jobs(jobs2,tdb,resident,chunk_cap_res,packst,stage2ws,s2ctx,gather_chunks);
                for(size_t k=0;k<jobs2.size();k++){
                    SWResult r=decode_stage2_result(rs2[k],s2ctx.int8_prec,true,inv_sw_scale);
                    if(s2ctx.int8_prec&&(r.flags&1u)){fp32_fallbacks++;replay_cells+=(uint64_t)jobs2[k].qL*jobs2[k].tL*2u;}
                    int z=(int)jobs2[k].qslot,adm=(int)jobs2[k].admission;float F=fv[idx2[k]];
                    float sc=r.score;
                    bool ok=(sc>0.0f)&&gate_stat(sc,(int)jobs2[k].qL,(int)jobs2[k].tL,opt.gate_mode)>=opt.gate_thresh;
                    if(ok)gate_pass_final++;
                    if(adm<(int)batch_hits[z].size())batch_hits[z][adm].score=ok?sc:rejected_tail_score(F);
                }
            }else{
                for(const auto& j:jobs)total_cells+=(uint64_t)j.qL*j.tL*(opt.rev?2u:1u);
                std::vector<SWResult> rs=execute_stage2_jobs(jobs,tdb,resident,chunk_cap_res,packst,stage2ws,s2ctx,gather_chunks);''')
rep("uint64_t v2_suspect_reruns=0,v2_kernel_batches=0,rev_pairs_evaluated=0,rev_pairs_pruned=0;",
    "uint64_t v2_suspect_reruns=0,v2_kernel_batches=0,rev_pairs_evaluated=0,rev_pairs_pruned=0,gate_pass_fwd=0,gate_pass_final=0;")
open(p,"w").write(s); print("patched")
