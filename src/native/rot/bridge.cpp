// libOTe 真随机 OT 的单端 ABI；没有本机模拟对手，不向 D 暴露 OT 材料。
#include <array>
#include <vector>
#include <string>
#include <memory>
#include <cstring>
#include <windows.h>
#include <bcrypt.h>
#include "coproto/Socket/BufferingSocket.h"
#include "cryptoTools/Common/Defines.h"
#include "cryptoTools/Common/Aligned.h"
#include "cryptoTools/Common/BitVector.h"
#include "cryptoTools/Crypto/PRNG.h"
#include "libOTe/Base/SimplestOT.h"
#include "libOTe/TwoChooseOne/Iknp/IknpOtExtSender.h"
#include "libOTe/TwoChooseOne/Iknp/IknpOtExtReceiver.h"
#include "macoro/sync_wait.h"
#include "macoro/when_all.h"
using namespace osuCrypto;
namespace cp=coproto;

block entropy() {
    block seed;
    if(BCryptGenRandom(nullptr,reinterpret_cast<PUCHAR>(&seed),sizeof(seed),BCRYPT_USE_SYSTEM_PREFERRED_RNG)!=0)
        throw std::runtime_error("操作系统安全随机源失败");
    return seed;
}

struct State {
    int role;
    size_t n;
    cp::BufferingSocket socket;
    std::array<cp::Socket,2> direction_socket;
    std::array<PRNG,2> rng;
    std::array<AlignedUnVector<std::array<block,2>>,2> pairs;
    std::array<AlignedUnVector<block>,2> selected;
    std::array<BitVector,2> choices;
    macoro::blocking_task<macoro::task<void>> driver;
    std::vector<u8> pending;
    std::string error;

    State(int r,size_t count):role(r),n(count),
        direction_socket{socket.fork(),socket.fork()},
        rng{PRNG(entropy()),PRNG(entropy())},
        driver(macoro::make_blocking(run())) {}

    macoro::task<void> direction(int d) {
        AlignedUnVector<std::array<block,2>> bs(gOtExtBaseOtCount);
        AlignedUnVector<block> br(gOtExtBaseOtCount);
        BitVector bc(gOtExtBaseOtCount);
        SimplestOT base;
        if(role==d) {
            // 扩展发送方执行基础 OT 接收方。
            bc.randomize(rng[d]);
            co_await base.receive(bc,br,rng[d],direction_socket[d]);
            IknpOtExtSender ext;
            ext.setBaseOts(br,bc);
            pairs[d].resize(n);
            co_await ext.send(pairs[d],rng[d],direction_socket[d]);
        } else {
            co_await base.send(bs,rng[d],direction_socket[d]);
            IknpOtExtReceiver ext;
            ext.setBaseOts(bs);
            choices[d].resize(n);
            choices[d].randomize(rng[d]);
            selected[d].resize(n);
            co_await ext.receive(choices[d],selected[d],rng[d],direction_socket[d]);
        }
        co_await direction_socket[d].flush();
    }

    macoro::task<void> run() {
        auto results=co_await macoro::when_all_ready(direction(0),direction(1));
        std::get<0>(results).result();
        std::get<1>(results).result();
        co_await socket.flush();
    }
    bool done() {
        auto &p=driver.m_handle.promise();
        bool ready;
        {std::lock_guard<std::mutex> lock(p.m_mutex);ready=p.m_is_set;}
        if(ready) driver.get();
        return ready;
    }
};

#define API extern "C" __declspec(dllexport)
API void* rot_new(int role,size_t n) {
    try {if(role<0 || role>1 || n==0 || n>(1<<20)) return nullptr; return new State(role,n);}
    catch(...) {return nullptr;}
}
API int rot_ready(void* handle) {
    auto s=static_cast<State*>(handle);
    try {return s->done()?1:0;} catch(const std::exception &e) {s->error=e.what();return -1;}
}
API size_t rot_outbound_size(void* handle) {
    auto s=static_cast<State*>(handle);
    if(s->pending.empty()) {auto v=s->socket.getOutbound();if(v) s->pending=std::move(*v);}
    return s->pending.size();
}
API int rot_pop(void* handle,u8* out,size_t n) {
    auto s=static_cast<State*>(handle);
    if(n!=s->pending.size()) return -1;
    std::memcpy(out,s->pending.data(),n);s->pending.clear();return 0;
}
API int rot_feed(void* handle,const u8* data,size_t n) {
    auto s=static_cast<State*>(handle);
    try {s->socket.processInbound(cp::span<u8>(const_cast<u8*>(data),n));return 0;}
    catch(const std::exception &e) {s->error=e.what();return -1;}
}
API int rot_materials(void* handle,u8* own_sender_pairs,u8* own_receiver_choices,u8* own_selected) {
    auto s=static_cast<State*>(handle);
    try {
        if(!s->done()) return -1;
        std::memcpy(own_sender_pairs,s->pairs[s->role].data(),s->n*32);
        std::memcpy(own_selected,s->selected[1-s->role].data(),s->n*16);
        for(size_t i=0;i<s->n;++i) own_receiver_choices[i]=s->choices[1-s->role][i];
        return 0;
    } catch(const std::exception &e) {s->error=e.what();return -1;}
}
API const char* rot_error(void* handle) {return static_cast<State*>(handle)->error.c_str();}
API void rot_delete(void* handle) {delete static_cast<State*>(handle);}
