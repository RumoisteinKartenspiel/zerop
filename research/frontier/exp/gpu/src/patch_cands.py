p="sw_fast_0p_gpu_prof.cu"; s=open(p).read()
def rep(a,b):
    global s; assert s.count(a)==1,a[:80]; s=s.replace(a,b)
rep('"--dump-pre3d","--dump-aln","--dump-top","--cands-tsv",','"--dump-pre3d","--dump-aln","--dump-top",')
rep('std::string q_input,t_prefix,out_path,out_bin_prefix,timing_json,exclude_name,','std::string cands_tsv,q_input,t_prefix,out_path,out_bin_prefix,timing_json,exclude_name,')
rep('        else if(arg=="--dense")o.dense=true;\n','        else if(arg=="--dense")o.dense=true;\n        else if(arg=="--cands-tsv"){if(a+1>=argc){rc=1;return false;}o.cands_tsv=argv[++a];}\n')
rep('''    if(opt.num_shards>1){
        std::vector<uint32_t> shard_qids;''','''    // EXPERIMENTAL (exp/gpu): --cands-tsv "query<TAB>target" replaces Stage 1; queries come from the file (like the CPU engine)
    std::unordered_map<uint32_t,std::vector<uint32_t>> cands_map;
    if(!opt.cands_tsv.empty()){
        qids.clear();self_tids.clear();
        std::ifstream ft(opt.cands_tsv);if(!ft.good()){std::cerr<<"Cannot open "<<opt.cands_tsv<<"\\n";return 1;}
        std::string line;size_t mx=0;
        while(std::getline(ft,line)){
            size_t t1=line.find('\\t');if(t1==std::string::npos)continue;size_t t2=line.find('\\t',t1+1);
            int qid=tdb.find_name(line.data(),t1);size_t tl=(t2==std::string::npos)?(line.size()-t1-1):(t2-t1-1);
            int tid=tdb.find_name(line.data()+t1+1,tl);
            if(qid<0||tid<0||tdb.doms[qid].L==0||tdb.doms[tid].L==0)continue;
            auto it=cands_map.find((uint32_t)qid);
            if(it==cands_map.end()){qids.push_back((uint32_t)qid);self_tids.push_back(qid);it=cands_map.emplace((uint32_t)qid,std::vector<uint32_t>()).first;}
            it->second.push_back((uint32_t)tid);mx=std::max(mx,it->second.size());
        }
        if((int)mx>opt.topk){std::cerr<<"ERROR: --cands-tsv list longer than --topk\\n";return 1;}
        std::cerr<<"cands-tsv: "<<qids.size()<<" queries, max list "<<mx<<"\\n";
    }
    if(opt.num_shards>1){
        std::vector<uint32_t> shard_qids;''')
rep('''            if(Ksel>0){
                std::vector<uint16_t> qe((size_t)b*D0);
                for(int z=0;z<b;z++)memcpy(qe.data()+(size_t)z*D0,qdb.tier0_fp16+(size_t)qids[qb+z]*D0,(size_t)D0*sizeof(uint16_t));
                memcpy_h2d(selector.qemb.p''','''            if(!opt.cands_tsv.empty()){
                cand.assign((size_t)b*(size_t)Ksel,0);candcnt.assign((size_t)b,0);
                for(int z=0;z<b;z++){const auto& v=cands_map[qids[qb+z]];candcnt[z]=(int)v.size();std::copy(v.begin(),v.end(),cand.begin()+(size_t)z*Ksel);}
            }else if(Ksel>0){
                std::vector<uint16_t> qe((size_t)b*D0);
                for(int z=0;z<b;z++)memcpy(qe.data()+(size_t)z*D0,qdb.tier0_fp16+(size_t)qids[qb+z]*D0,(size_t)D0*sizeof(uint16_t));
                memcpy_h2d(selector.qemb.p''')
open(p,"w").write(s)
