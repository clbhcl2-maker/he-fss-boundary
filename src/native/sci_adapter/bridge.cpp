// 调用 SCI 作者整数环 ReLU 与半诚实 GC；不替换比较或 OT 算法。
#include <windows.h>
#include <bcrypt.h>
#include <array>
#include <string>
#include <memory>
#include "Math/math-functions.h"
#include "GC/emp-sh2pc.h"
#include "GC/integer.h"
#include "conversion.h"
SciSend sci_send_callback=nullptr;
SciRecv sci_recv_callback=nullptr;
int sci_stream_count=0;
thread_local std::string sci_error;
extern "C" void shiyan_secure_random(void* out,size_t n) {
    if(BCryptGenRandom(nullptr,static_cast<PUCHAR>(out),static_cast<ULONG>(n),BCRYPT_USE_SYSTEM_PREFERRED_RNG)!=0)
        throw std::runtime_error("BCryptGenRandom failed");
}
struct State {
    int party;
    sci::IOPack* io=nullptr;
    sci::OTPack* ot=nullptr;
    MathFunctions* math=nullptr;
    State(int p,SciSend send,SciRecv recv):party(p) {
        sci_send_callback=send;sci_recv_callback=recv;sci_stream_count=0;
        io=new sci::IOPack(p,0);
        ot=new sci::OTPack(io,p);
        math=new MathFunctions(p,io,ot);
        flush();
    }
    void flush() {io->io->flush();io->io_rev->flush();io->io_GC->flush();}
    ~State() {delete math;delete ot;delete io;}
};
#define API extern "C" __declspec(dllexport)
API const char* sci_last_error() {return sci_error.c_str();}
API void* sci_new(int party,SciSend send,SciRecv recv) {
    try {return new State(party,send,recv);} catch(const std::exception& e) {sci_error=e.what();return nullptr;}
}
API int sci_relu(void* handle,size_t n,const uint32_t* in,uint32_t* out) {
    try {
        auto s=static_cast<State*>(handle);
        std::vector<uint64_t> x(n),y(n);
        for(size_t i=0;i<n;i++) x[i]=in[i];
        s->math->ReLU(static_cast<int32_t>(n),x.data(),y.data(),32,0);
        s->flush();
        for(size_t i=0;i<n;i++) out[i]=static_cast<uint32_t>(y[i]);
        return 0;
    } catch(const std::exception& e) {sci_error=e.what();return -1;}
}
struct GCState {
    int party;
    sci::NetIO* io;
    GCState(int p,size_t n,SciSend send,SciRecv recv):party(p) {
        sci_send_callback=send;sci_recv_callback=recv;sci_stream_count=0;
        io=new sci::NetIO(p==sci::ALICE ? nullptr : "127.0.0.1",0);
        auto protocol=sci::setup_semi_honest<sci::NetIO>(io,p,static_cast<int>(n*33));
        // 生成本 GC 专用的新基础 OT；不复制 ReLU 或其他扩展的密钥。
        if(p==sci::ALICE) protocol->ot->setup_send();
        else protocol->ot->setup_recv();
        io->flush();
    }
    ~GCState() {
        delete prot_exec;delete circ_exec;prot_exec=nullptr;circ_exec=nullptr;
        delete io;
    }
};
API void* sci_gc_new(int party,size_t n,SciSend send,SciRecv recv) {
    try {return new GCState(party,n,send,recv);} catch(const std::exception& e) {sci_error=e.what();return nullptr;}
}
API int sci_carry(void* handle,size_t n,const uint32_t* shares,const uint8_t* q_s,uint8_t* q_c,uint64_t* gates) {
    try {
        auto s=static_cast<GCState*>(handle);
        std::vector<bool> ca(n*32),sa(n*33);
        for(size_t i=0;i<n;i++) {
            for(int b=0;b<32;b++) {
                ca[i*32+b]=s->party==sci::ALICE && ((shares[i]>>b)&1);
                sa[i*33+b]=s->party==sci::BOB && ((shares[i]>>b)&1);
            }
            sa[i*33+32]=s->party==sci::BOB && q_s[i];
        }
        std::unique_ptr<bool[]> cb(new bool[n*32]),sb(new bool[n*33]);
        for(size_t i=0;i<n*32;i++) cb[i]=ca[i];
        for(size_t i=0;i<n*33;i++) sb[i]=sa[i];
        std::vector<sci::block128> lc(n*32),ls(n*33),outputs(n);
        uint64_t executed_and_gates=0;
        prot_exec->feed(lc.data(),sci::ALICE,cb.get(),static_cast<int>(n*32));
        prot_exec->feed(ls.data(),sci::BOB,sb.get(),static_cast<int>(n*33));
        for(size_t i=0;i<n;i++) {
            auto carry=circ_exec->public_label(false);
            for(int b=0;b<32;b++) {
                executed_and_gates+=2;
                auto a=lc[i*32+b], bb=ls[i*33+b];
                carry=circ_exec->xor_gate(circ_exec->and_gate(a,bb),
                  circ_exec->and_gate(circ_exec->xor_gate(a,bb),carry));
            }
            outputs[i]=circ_exec->xor_gate(carry,ls[i*33+32]);
        }
        std::unique_ptr<bool[]> revealed(new bool[n]);
        prot_exec->reveal(revealed.get(),sci::ALICE,outputs.data(),static_cast<int>(n));
        s->io->flush();
        if(s->party==sci::ALICE) for(size_t i=0;i<n;i++) q_c[i]=revealed[i];
        // SCI 的 num_and 返回哈希域编号（每 AND 推进两次）；这里计实际调用。
        *gates=executed_and_gates;
        return 0;
    } catch(const std::exception& e) {sci_error=e.what();return -1;}
}
API void sci_free(void* handle) {delete static_cast<State*>(handle);}
API void sci_gc_free(void* handle) {delete static_cast<GCState*>(handle);}
API int sci_centre(void* handle,size_t n,uint64_t q,const uint64_t* share,const unsigned char* mask,unsigned char* output,uint64_t* gates) {
    try {auto s=static_cast<GCState*>(handle);int result=centre_impl(s->party,n,q,share,mask,output,gates);s->io->flush();return result;}
    catch(const std::exception& e) {sci_error=e.what();return -1;}
}
API int sci_round(void* handle,size_t n,int shift,const unsigned char* u,const uint32_t* mask,uint32_t* output,uint64_t* gates) {
    try {auto s=static_cast<GCState*>(handle);int result=rounding_impl(s->party,n,shift,u,mask,output,gates);s->io->flush();return result;}
    catch(const std::exception& e) {sci_error=e.what();return -1;}
}
API void sci_public_decode(size_t n,size_t slots,const unsigned char* a,const int64_t* cosine,unsigned char* u) {
    public_decode(n,slots,a,cosine,u);
}
API int sci_centre_flags(void* handle,size_t n,uint64_t q,const uint64_t* share,const uint8_t* mask,uint8_t* output,uint64_t* gates) {
    try {auto s=static_cast<GCState*>(handle);int result=centre_flags_impl(s->party,n,q,share,mask,output,gates);s->io->flush();return result;}
    catch(const std::exception& e){sci_error=e.what();return -1;}
}
API int sci_round_opt(void* handle,size_t n,int shift,const unsigned char* u,const uint32_t* mask,uint32_t* output,uint64_t* gates) {
    try {auto s=static_cast<GCState*>(handle);int result=rounding_opt_impl(s->party,n,shift,u,mask,output,gates);s->io->flush();return result;}
    catch(const std::exception& e){sci_error=e.what();return -1;}
}
API int sci_carry_opt(void* handle,size_t n,const uint32_t* shares,const uint8_t* q_s,uint8_t* q_c,uint64_t* gates) {
    try {
        auto s=static_cast<GCState*>(handle);auto before=circ_exec->num_and();
        std::unique_ptr<bool[]> cb(new bool[n*32]),sb(new bool[n*33]),revealed(new bool[n]);
        for(size_t i=0;i<n;i++) {
            for(int b=0;b<32;b++) {
                cb[i*32+b]=s->party==sci::ALICE && ((shares[i]>>b)&1);
                sb[i*33+b]=s->party==sci::BOB && ((shares[i]>>b)&1);
            }
            sb[i*33+32]=s->party==sci::BOB && q_s[i];
        }
        std::vector<sci::block128> lc(n*32),ls(n*33),out(n);
        prot_exec->feed(lc.data(),sci::ALICE,cb.get(),static_cast<int>(lc.size()));
        prot_exec->feed(ls.data(),sci::BOB,sb.get(),static_cast<int>(ls.size()));
        for(size_t i=0;i<n;i++) {
            auto carry=circ_exec->public_label(false);
            for(int b=0;b<32;b++) {
                auto a=circ_exec->xor_gate(lc[i*32+b],carry);
                auto v=circ_exec->xor_gate(ls[i*33+b],carry);
                carry=circ_exec->xor_gate(carry,circ_exec->and_gate(a,v));
            }
            out[i]=circ_exec->xor_gate(carry,ls[i*33+32]);
        }
        prot_exec->reveal(revealed.get(),sci::ALICE,out.data(),static_cast<int>(out.size()));s->io->flush();
        if(s->party==sci::ALICE)for(size_t i=0;i<n;i++)q_c[i]=revealed[i];
        *gates=(circ_exec->num_and()-before)/2;return 0;
    }catch(const std::exception& e){sci_error=e.what();return -1;}
}
