p="/home/noahh/zerop/cpp/zerop_fe_gpu.cu"; s=open(p).read()
def rep(a,b,cnt=1):
    global s
    assert s.count(a)==cnt,(s.count(a),a[:100]); s=s.replace(a,b)
rep('''        auto emit_group=[&](uint32_t qid,std::vector<HitLite> hits){
            auto w0=std::chrono::steady_clock::now();
            std::vector<HitLite> hv=finalize_hit_group(tdb,std::move(hits),opt,total_emitted);
            if(binwr.active())binwr.write_query(qid,hv);
            if(write_tsv){
                std::string out=format_hit_group_tsv(qdb,qid,tdb,hv,opt.rescore3d);
                outwr.write(out);
            }
            auto w1=std::chrono::steady_clock::now();write_s+=std::chrono::duration<double>(w1-w0).count();
        };''','''        // Output runs in a background thread (sorting, formatting, writing overlap with GPU work); order is kept.
        std::mutex wq_mu;std::condition_variable wq_cv;std::deque<std::pair<uint32_t,std::vector<HitLite>>> wq;bool wq_done=false;
        double writer_busy_s=0;std::string writer_err;
        std::thread writer([&](){
            for(;;){
                std::pair<uint32_t,std::vector<HitLite>> item;
                {std::unique_lock<std::mutex> lk(wq_mu);wq_cv.wait(lk,[&]{return wq_done||!wq.empty();});
                 if(wq.empty())break;item=std::move(wq.front());wq.pop_front();}
                wq_cv.notify_all();
                auto w0=std::chrono::steady_clock::now();
                try{
                    std::vector<HitLite> hv=finalize_hit_group(tdb,std::move(item.second),opt,total_emitted);
                    if(binwr.active())binwr.write_query(item.first,hv);
                    if(write_tsv){std::string out=format_hit_group_tsv(qdb,item.first,tdb,hv,opt.rescore3d);outwr.write(out);}
                }catch(const std::exception& e){if(writer_err.empty())writer_err=e.what();}
                writer_busy_s+=std::chrono::duration<double>(std::chrono::steady_clock::now()-w0).count();
            }
        });
        auto emit_group=[&](uint32_t qid,std::vector<HitLite> hits){
            auto w0=std::chrono::steady_clock::now();
            if(opt.len_norm>0.0f){float f=1.0f/std::pow((float)qdb.doms[qid].L,opt.len_norm);for(auto& h:hits)h.score*=f;}
            {std::unique_lock<std::mutex> lk(wq_mu);wq_cv.wait(lk,[&]{return wq.size()<256;});wq.emplace_back(qid,std::move(hits));}
            wq_cv.notify_all();
            auto w1=std::chrono::steady_clock::now();write_s+=std::chrono::duration<double>(w1-w0).count();
        };
        auto finish_writer=[&](){
            {std::lock_guard<std::mutex> lk(wq_mu);wq_done=true;}wq_cv.notify_all();
            if(writer.joinable())writer.join();
            if(!writer_err.empty())throw std::runtime_error("output writer: "+writer_err);
        };''')
rep('''        outwr.close();
        binwr.close_and_write_meta(opt,tdb.hdr->n_doms,tdb.hdr->n_alignable);

        auto tdone''','''        {auto w0=std::chrono::steady_clock::now();finish_writer();write_s+=std::chrono::duration<double>(std::chrono::steady_clock::now()-w0).count();}
        outwr.close();
        binwr.close_and_write_meta(opt,tdb.hdr->n_doms,tdb.hdr->n_alignable);

        auto tdone''')
rep('<<"  \\"gate\\": "','<<"  \\"writer_busy_s\\": "<<writer_busy_s<<",\\n  \\"gate\\": "')
open(p,"w").write(s); print("patched")
