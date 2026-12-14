import re,sys
p="sw_fast_0p_gpu_prof.cu"; s=open(p).read()
# globals
s=s.replace("static const char* B62_ORDER","static double g_t3_tracesw=0,g_t3_traceback=0,g_t3_metrics=0,g_t3_host=0;\nstatic const char* B62_ORDER",1)
a="    if(trace_bytes)CUDA_CHECK(cudaMemset(ws.d_trace.p,0,(size_t)trace_bytes));\n"
assert a in s
s=s.replace(a,a+"    CUDA_CHECK(cudaDeviceSynchronize());auto pf0=std::chrono::steady_clock::now();\n",1)
b="    int threads=256,blocks=(int)((n+threads-1)/threads);\n    traceback3d_kernel"
assert b in s
s=s.replace(b,"    CUDA_CHECK(cudaDeviceSynchronize());auto pf1=std::chrono::steady_clock::now();g_t3_tracesw+=std::chrono::duration<double>(pf1-pf0).count();\n"+b,1)
c="    CUDA_CHECK(cudaGetLastError());\n    metrics3d_kernel"
assert c in s
s=s.replace(c,"    CUDA_CHECK(cudaGetLastError());\n    CUDA_CHECK(cudaDeviceSynchronize());auto pf2=std::chrono::steady_clock::now();g_t3_traceback+=std::chrono::duration<double>(pf2-pf1).count();\n    metrics3d_kernel",1)
d="""        ctx.tm_fast1?1:0,ws.maxL,ws.d_tm.as<uint8_t>(),ws.tm_stride,ws.d_out.as<Rescore3DResult>());
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
"""
assert d in s
s=s.replace(d,d+"    {auto pf3=std::chrono::steady_clock::now();g_t3_metrics+=std::chrono::duration<double>(pf3-pf2).count();}\n",1)
e='<<"  \\"db_load_s\\": "<<db_load_s'
assert e in s
s=s.replace(e,'<<"  \\"prof_t3_tracesw_s\\": "<<g_t3_tracesw<<",\\n  \\"prof_t3_traceback_s\\": "<<g_t3_traceback<<",\\n  \\"prof_t3_metrics_s\\": "<<g_t3_metrics<<",\\n"'+e,1)
open(p,"w").write(s)
