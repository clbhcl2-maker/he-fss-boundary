// 秘密份额的有限中心化、确定性取整与公开整数线性解码。
// 布尔运算调用 SCI/EMP 半诚实半门 GC，未用明文比较替代安全计算。
#include "conversion.h"
#include "GC/integer.h"
#include <array>
#include <memory>
#include <vector>
#include <cstring>
using sci::Integer;using sci::Bit;
static Integer from_labels(const sci::block128* labels,int width) {
    Integer x;x.bits.reserve(width);
    for(int b=0;b<width;b++) x.bits.emplace_back(labels[b]);
    return x;
}
int centre_impl(int party,size_t n,uint64_t q,const uint64_t* share,const unsigned char* mask,unsigned char* output,uint64_t* gates) {
    constexpr int width=42;
    auto before=circ_exec->num_and();
    std::unique_ptr<bool[]> ca(new bool[n*width]),sa(new bool[n*(width+128)]),revealed(new bool[n*128]);
    for(size_t i=0;i<n;i++) {
        for(int b=0;b<width;b++) {
            ca[i*width+b]=party==sci::ALICE && ((share[i]>>b)&1);
            sa[i*(width+128)+b]=party==sci::BOB && ((share[i]>>b)&1);
        }
        for(int b=0;b<128;b++) sa[i*(width+128)+width+b]=party==sci::BOB && ((mask[i*16+b/8]>>(b%8))&1);
    }
    std::vector<sci::block128> lc(n*width),ls(n*(width+128)),out(n*128);
    prot_exec->feed(lc.data(),sci::ALICE,ca.get(),static_cast<int>(lc.size()));
    prot_exec->feed(ls.data(),sci::BOB,sa.get(),static_cast<int>(ls.size()));
    Integer modulus(width,static_cast<int64_t>(q)),middle(width,static_cast<int64_t>((q+1)/2));
    for(size_t i=0;i<n;i++) {
        auto v=from_labels(lc.data()+i*width,width)+from_labels(ls.data()+i*(width+128),width);
        v=v.select(v.geq(modulus),v-modulus);
        auto a=v.select(v.geq(middle),v-modulus);a.resize(128,true);
        auto masked=a-from_labels(ls.data()+i*(width+128)+width,128);
        for(int b=0;b<128;b++) out[i*128+b]=masked[b].bit;
    }
    prot_exec->reveal(revealed.get(),sci::ALICE,out.data(),static_cast<int>(out.size()));
    if(party==sci::ALICE) {
        std::memset(output,0,n*16);
        for(size_t i=0;i<n*128;i++) if(revealed[i]) output[i/8]|=1<<(i%8);
    }
    *gates=(circ_exec->num_and()-before)/2;
    return 0;
}
int rounding_impl(int party,size_t n,int shift,const unsigned char* u,const uint32_t* mask,uint32_t* output,uint64_t* gates) {
    if(shift<1 || shift>95) throw std::runtime_error("unsupported public rounding shift");
    auto before=circ_exec->num_and();
    std::unique_ptr<bool[]> ca(new bool[n*128]),sa(new bool[n*160]),revealed(new bool[n*32]);
    for(size_t i=0;i<n;i++) {
        for(int b=0;b<128;b++) {
            ca[i*128+b]=party==sci::ALICE && ((u[i*16+b/8]>>(b%8))&1);
            sa[i*160+b]=party==sci::BOB && ((u[i*16+b/8]>>(b%8))&1);
        }
        for(int b=0;b<32;b++) sa[i*160+128+b]=party==sci::BOB && ((mask[i]>>b)&1);
    }
    std::vector<sci::block128> lc(n*128),ls(n*160),out(n*32);
    prot_exec->feed(lc.data(),sci::ALICE,ca.get(),static_cast<int>(lc.size()));
    prot_exec->feed(ls.data(),sci::BOB,sa.get(),static_cast<int>(ls.size()));
    Integer half(128,1);half=half<<(shift-1);
    for(size_t i=0;i<n;i++) {
        auto value=from_labels(lc.data()+i*128,128)+from_labels(ls.data()+i*160,128);
        Bit sign=value[127];
        auto rounded=((value.abs()+half)>>shift);rounded.resize(32,false);
        rounded=rounded.select(sign,-rounded);
        auto result=rounded-from_labels(ls.data()+i*160+128,32);
        for(int b=0;b<32;b++) out[i*32+b]=result[b].bit;
    }
    prot_exec->reveal(revealed.get(),sci::ALICE,out.data(),static_cast<int>(out.size()));
    if(party==sci::ALICE) {
        std::memset(output,0,n*4);
        for(size_t i=0;i<n*32;i++) if(revealed[i]) output[i/32]|=uint32_t(1)<<(i%32);
    }
    *gates=(circ_exec->num_and()-before)/2;
    return 0;
}
void public_decode(size_t n,size_t slots,const unsigned char* share,const int64_t* cosine,unsigned char* output) {
    using U=unsigned __int128;
    std::vector<U> a(n);
    for(size_t m=0;m<n;m++) std::memcpy(&a[m],share+16*m,16);
    uint64_t e=1;
    for(size_t j=0;j<slots;j++) {
        U total=0;
        for(size_t m=0;m<n;m++) total+=a[m]*static_cast<U>(static_cast<__int128>(cosine[(e*m)&(2*n-1)]));
        std::memcpy(output+j*16,&total,16);
        e=(e*3)&(2*n-1);
    }
}
