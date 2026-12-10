// 保留成熟 SCI/EMP 半门构件；只优化规定有限函数的布尔实现。
#include "conversion.h"
#include "GC/integer.h"
#include <openssl/hmac.h>
#include <openssl/sha.h>
#include <array>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
using sci::Integer;using sci::Bit;
extern thread_local std::string sci_error;
#define OPT_API extern "C" __declspec(dllexport)

static Integer labels_integer(const sci::block128* labels,int width) {
    Integer x;x.bits.reserve(width);
    for(int b=0;b<width;b++)x.bits.emplace_back(labels[b]);
    return x;
}

// x_C,x_S in [0,q).  Center_q((x_C+x_S) mod q)
// = x_C+x_S-q*[x_C+x_S >= (q+1)/2]-q*[x_C+x_S >= q+(q+1)/2].
// GC 只交付两个异或份额；后续真实 OT 在 2^128 环执行算术重分享。
int centre_flags_impl(int party,size_t n,uint64_t q,const uint64_t* share,
                      const uint8_t* mask,uint8_t* output,uint64_t* gates) {
    if(q<3 || !(q&1) || q>=(uint64_t(1)<<40))throw std::runtime_error("centre requires an odd public 40-bit modulus");
    constexpr int width=41;
    auto before=circ_exec->num_and();
    std::unique_ptr<bool[]> ca(new bool[n*width]),sa(new bool[n*(width+2)]),revealed(new bool[n*2]);
    for(size_t i=0;i<n;i++) {
        if(share[i]>=q)throw std::runtime_error("centre input share outside public prime field");
        for(int b=0;b<width;b++) {
            ca[i*width+b]=party==sci::ALICE && ((share[i]>>b)&1);
            sa[i*(width+2)+b]=party==sci::BOB && ((share[i]>>b)&1);
        }
        for(int j=0;j<2;j++)sa[i*(width+2)+width+j]=party==sci::BOB && mask[2*i+j];
    }
    std::vector<sci::block128> lc(n*width),ls(n*(width+2)),out(n*2);
    prot_exec->feed(lc.data(),sci::ALICE,ca.get(),static_cast<int>(lc.size()));
    prot_exec->feed(ls.data(),sci::BOB,sa.get(),static_cast<int>(ls.size()));
    Integer thresholds[2]={Integer(width,static_cast<int64_t>((q+1)/2)),Integer(width,static_cast<int64_t>(q+(q+1)/2))};
    for(size_t i=0;i<n;i++) {
        auto total=labels_integer(lc.data()+i*width,width)+labels_integer(ls.data()+i*(width+2),width);
        for(int j=0;j<2;j++) {
            Integer difference(width,0);Bit borrow;
            // 无符号比较：最后借位为1 iff total < public threshold。
            sci::sub_full(difference.bits.data(),&borrow,total.bits.data(),thresholds[j].bits.data(),nullptr,width);
            out[2*i+j]=circ_exec->xor_gate((!borrow).bit,ls[i*(width+2)+width+j]);
        }
    }
    prot_exec->reveal(revealed.get(),sci::ALICE,out.data(),static_cast<int>(out.size()));
    if(party==sci::ALICE)for(size_t i=0;i<2*n;i++)output[i]=revealed[i];
    *gates=(circ_exec->num_and()-before)/2;return 0;
}

// 对带符号 U，令 Q=floor(U/2^s)，R=U mod 2^s。
// RN_away(U/2^s)=Q + [R>=2^(s-1)]*[U>=0 or R!=2^(s-1)].
// 从商/余数直接生成32位结果，无绝对值或概率性误差。
int rounding_opt_impl(int party,size_t n,int shift,const unsigned char* u,
                      const uint32_t* mask,uint32_t* output,uint64_t* gates) {
    if(shift<1 || shift>95)throw std::runtime_error("unsupported deterministic public shift");
    auto before=circ_exec->num_and();
    std::unique_ptr<bool[]> ca(new bool[n*128]),sa(new bool[n*160]),revealed(new bool[n*32]);
    for(size_t i=0;i<n;i++) {
        for(int b=0;b<128;b++) {
            ca[i*128+b]=party==sci::ALICE && ((u[i*16+b/8]>>(b%8))&1);
            sa[i*160+b]=party==sci::BOB && ((u[i*16+b/8]>>(b%8))&1);
        }
        for(int b=0;b<32;b++)sa[i*160+128+b]=party==sci::BOB && ((mask[i]>>b)&1);
    }
    std::vector<sci::block128> lc(n*128),ls(n*160),out(n*32);
    prot_exec->feed(lc.data(),sci::ALICE,ca.get(),static_cast<int>(lc.size()));
    prot_exec->feed(ls.data(),sci::BOB,sa.get(),static_cast<int>(ls.size()));
    for(size_t i=0;i<n;i++) {
        auto value=labels_integer(lc.data()+i*128,128)+labels_integer(ls.data()+i*160,128);
        Bit lower(false);
        if(shift>1) {
            lower=value[0];
            for(int b=1;b<shift-1;b++)lower=lower|value[b];
        }
        Bit increment=value[shift-1] & (lower | !value[127]);
        Integer rounded(32,0);Bit carry=increment;
        for(int b=0;b<32;b++) {
            rounded[b]=value[shift+b]^carry;
            if(b<31)carry=value[shift+b]&carry;
        }
        auto result=rounded-labels_integer(ls.data()+i*160+128,32);
        for(int b=0;b<32;b++)out[i*32+b]=result[b].bit;
    }
    prot_exec->reveal(revealed.get(),sci::ALICE,out.data(),static_cast<int>(out.size()));
    if(party==sci::ALICE) {
        std::memset(output,0,n*4);
        for(size_t i=0;i<n*32;i++)if(revealed[i])output[i/32]|=uint32_t(1)<<(i%32);
    }
    *gates=(circ_exec->num_and()-before)/2;return 0;
}

// 与既有 Python pad64 的 HMAC-SHA256 输入、密钥、输出截取完全相同。
static std::vector<unsigned char> product_domain(const unsigned char* sid,uint64_t q) {
    const std::string prefix="ShiYan-private-CKKS-product64-v1|";
    std::vector<unsigned char> domain(prefix.begin(),prefix.end());
    domain.insert(domain.end(),sid,sid+16);
    unsigned char qbytes[8];std::memcpy(qbytes,&q,8);domain.insert(domain.end(),qbytes,qbytes+8);
    domain.resize(domain.size()+5);return domain;
}
static uint64_t pad_product(const unsigned char* key,std::vector<unsigned char>& domain,uint32_t index,unsigned char branch) {
    std::memcpy(domain.data()+domain.size()-5,&index,4);domain.back()=branch;
    // HMAC 的标准内外填充；固定16字节密钥。SHA-256调用仍来自成熟OpenSSL。
    // 栈上上下文消除每个消息调用 HMAC() 的 EVP对象分配，不改密码函数。
    unsigned char ipad[64],opad[64],inner_digest[32],digest[32];
    std::memset(ipad,0x36,64);std::memset(opad,0x5c,64);
    for(int k=0;k<16;k++){ipad[k]^=key[k];opad[k]^=key[k];}
    SHA256_CTX inner,outer;
    if(!SHA256_Init(&inner) || !SHA256_Update(&inner,ipad,64) ||
       !SHA256_Update(&inner,domain.data(),domain.size()) || !SHA256_Final(inner_digest,&inner) ||
       !SHA256_Init(&outer) || !SHA256_Update(&outer,opad,64) ||
       !SHA256_Update(&outer,inner_digest,32) || !SHA256_Final(digest,&outer))
        throw std::runtime_error("native standard HMAC-SHA256 failed");
    uint64_t pad;std::memcpy(&pad,digest,8);return pad;
}
OPT_API int sci_product_mask64(size_t n,uint64_t q,const unsigned char* sid,
                               const unsigned char* pairs,const uint8_t* correction,uint64_t* messages) {
    try {
        if(n>UINT32_MAX)throw std::runtime_error("product OT public count too large");
        auto domain=product_domain(sid,q);
        for(size_t i=0;i<n;i++)for(unsigned char branch=0;branch<2;branch++) {
            auto key=pairs+i*32+(branch^correction[i])*16;
            messages[2*i+branch]^=pad_product(key,domain,static_cast<uint32_t>(i),branch);
        }
        return 0;
    }catch(const std::exception& e){sci_error=e.what();return -1;}
}
OPT_API int sci_product_unmask64(size_t n,uint64_t q,const unsigned char* sid,
                                 const unsigned char* selected,const uint8_t* choices,const uint64_t* messages,uint64_t* output) {
    try {
        if(n>UINT32_MAX)throw std::runtime_error("product OT public count too large");
        auto domain=product_domain(sid,q);
        for(size_t i=0;i<n;i++) {
            auto b=choices[i];if(b>1)throw std::runtime_error("invalid OT choice");
            output[i]=messages[2*i+b]^pad_product(selected+i*16,domain,static_cast<uint32_t>(i),b);
            if(output[i]>=q)throw std::runtime_error("native product output outside prime field");
        }
        return 0;
    }catch(const std::exception& e){sci_error=e.what();return -1;}
}
