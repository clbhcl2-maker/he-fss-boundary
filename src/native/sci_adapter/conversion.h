#pragma once
#include <cstddef>
#include <cstdint>
int centre_impl(int,size_t,uint64_t,const uint64_t*,const unsigned char*,unsigned char*,uint64_t*);
int rounding_impl(int,size_t,int,const unsigned char*,const uint32_t*,uint32_t*,uint64_t*);
void public_decode(size_t,size_t,const unsigned char*,const int64_t*,unsigned char*);
int centre_flags_impl(int,size_t,uint64_t,const uint64_t*,const uint8_t*,uint8_t*,uint64_t*);
int rounding_opt_impl(int,size_t,int,const unsigned char*,const uint32_t*,uint32_t*,uint64_t*);
