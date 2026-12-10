// SCI 传输接口适配：算法不变，字节经 C/S 独立进程的同一认证加密通道发送。
#ifndef NETWORK_IO_CHANNEL
#define NETWORK_IO_CHANNEL
#include "utils/io_channel.h"
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <mutex>
#include <array>
using SciSend = int(*)(int,const void*,size_t);
using SciRecv = int(*)(int,void*,size_t);
extern SciSend sci_send_callback;
extern SciRecv sci_recv_callback;
extern int sci_stream_count;
namespace sci {
class NetIO : public IOChannel<NetIO> {
public:
    uint64_t counter=0, num_rounds=0;
    bool is_server=false;
    int stream_id;
    std::vector<unsigned char> pending;
    std::array<unsigned char,1024*1024> inbound;
    size_t inbound_length=0;
    size_t inbound_position=0;
    std::mutex pending_mutex;
    static inline std::vector<NetIO*> streams;
    int last_operation=0;
    NetIO(const char* address,int port,bool full_buffer=false,bool quiet=false)
      :is_server(address==nullptr),stream_id(sci_stream_count++) {streams.push_back(this);}
    ~NetIO() {
        flush();
        for(auto it=streams.begin();it!=streams.end();++it) if(*it==this) {streams.erase(it);break;}
    }
    void flush() {
        std::lock_guard<std::mutex> lock(pending_mutex);
        if(pending.empty()) return;
        if(sci_send_callback(stream_id,pending.data(),pending.size())!=0)
            throw std::runtime_error("SCI send callback failed");
        pending.clear();
    }
    void send_data(const void* data,int length) {
        if(length<0) throw std::runtime_error("negative length");
        if(last_operation!=1) {num_rounds++;last_operation=1;}
        counter+=length;
        auto p=static_cast<const unsigned char*>(data);
        size_t offset=0;
        while(offset<static_cast<size_t>(length)) {
            bool full;size_t take;
            {std::lock_guard<std::mutex> lock(pending_mutex);
             take=std::min(static_cast<size_t>(length)-offset,size_t(1024*1024)-pending.size());
             pending.insert(pending.end(),p+offset,p+offset+take);full=pending.size()>=1024*1024;}
            offset+=take;
            // 保持固定的公开分帧上限，避免 GC 表逐门发送成为额外等待。
            if(full) flush();
        }
    }
    void recv_data(void* data,int length) {
        if(length<0) throw std::runtime_error("negative length");
        if(last_operation!=2) {num_rounds++;last_operation=2;}
        // 同一端点任一流等待前释放全部已生成字段，保留跨流流水依赖。
        for(auto stream:streams) stream->flush();
        auto target=static_cast<unsigned char*>(data);
        size_t copied=0;
        while(copied<static_cast<size_t>(length)) {
            if(inbound_position==inbound_length) {
                int actual=sci_recv_callback(stream_id,inbound.data(),inbound.size());
                if(actual<=0 || actual>static_cast<int>(inbound.size()))
                    throw std::runtime_error("SCI recv packet callback failed");
                inbound_length=actual;inbound_position=0;
            }
            size_t take=std::min(static_cast<size_t>(length)-copied,inbound_length-inbound_position);
            std::memcpy(target+copied,inbound.data()+inbound_position,take);
            inbound_position+=take;copied+=take;
        }
    }
    void set_FBF() {flush();}
    void set_NBF() {flush();}
    void set_nodelay() {}
    void set_delay() {}
    void sync() {
        unsigned char v=0;
        if(is_server) {send_data(&v,1);recv_data(&v,1);}
        else {recv_data(&v,1);send_data(&v,1);flush();}
    }
};
}
#endif
