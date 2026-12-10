// 仅做 ABI 与固定长度序列化适配；DCF 算法直接调用作者 fss-rs 0.6.0。
use fss_rs::dcf::{BoundState, CmpFn, Dcf, DcfImpl};
use fss_rs::group::byte::ByteGroup;
use fss_rs::prg::Aes128MatyasMeyerOseasPrg;
use fss_rs::{Cw, Share};

type G = ByteGroup<16>;
type P = Aes128MatyasMeyerOseasPrg<16,2,4>;
type D = DcfImpl<4,16,P>;
const KEY_BYTES: usize = 16 + 32 * (16 + 16 + 2) + 16;

fn create(prg_bytes: &[u8]) -> D {
    let keys: [[u8;16];4] = std::array::from_fn(|i| prg_bytes[i*16..i*16+16].try_into().unwrap());
    D::new(P::new(&std::array::from_fn(|i| &keys[i])))
}

fn encode(k: &Share<16,G>, party: usize, out: &mut [u8]) {
    out[..16].copy_from_slice(&k.s0s[party]);
    let mut off=16;
    for cw in &k.cws {
        out[off..off+16].copy_from_slice(&cw.s); off+=16;
        out[off..off+16].copy_from_slice(&cw.v.0); off+=16;
        out[off]=cw.tl as u8; out[off+1]=cw.tr as u8; off+=2;
    }
    out[off..off+16].copy_from_slice(&k.cw_np1.0);
}

fn decode(data: &[u8]) -> Share<16,G> {
    let mut off=16;
    let mut cws=Vec::with_capacity(32);
    for _ in 0..32 {
        cws.push(Cw {s:data[off..off+16].try_into().unwrap(),
            v:ByteGroup(data[off+16..off+32].try_into().unwrap()),
            tl:data[off+32]!=0,tr:data[off+33]!=0});
        off+=34;
    }
    Share {s0s:vec![data[..16].try_into().unwrap()],cws,
           cw_np1:ByteGroup(data[off..off+16].try_into().unwrap())}
}

#[no_mangle]
pub extern "C" fn dcf_key_bytes() -> usize { KEY_BYTES }

#[no_mangle]
pub unsafe extern "C" fn dcf_generate(n: usize, masks: *const u32,
    prg_keys: *const u8, independent_roots: *const u8, out_c: *mut u8, out_s: *mut u8) -> i32 {
    if n==0 || n>65536 {return -1;}
    let masks=std::slice::from_raw_parts(masks,n);
    let roots=std::slice::from_raw_parts(independent_roots,n*64);
    let dcf=create(std::slice::from_raw_parts(prg_keys,64));
    let c=std::slice::from_raw_parts_mut(out_c,n*2*KEY_BYTES);
    let s=std::slice::from_raw_parts_mut(out_s,n*2*KEY_BYTES);
    for i in 0..n {
        for prefix in 0..2 {
            let threshold=masks[i].wrapping_add((prefix as u32)<<31);
            let mut beta=[0u8;16]; beta[0]=1;
            let f=CmpFn { alpha:threshold.to_be_bytes(),beta:ByteGroup(beta),bound:BoundState::LtAlpha };
            // 每个前缀的两端根种子独立；根种子由 Python secrets.token_bytes 从操作系统产生。
            let off=i*64+prefix*32;
            let r0: [u8;16]=roots[off..off+16].try_into().unwrap();
            let r1: [u8;16]=roots[off+16..off+32].try_into().unwrap();
            let k=dcf.gen(&f,[&r0,&r1]);
            let ko=(i*2+prefix)*KEY_BYTES;
            encode(&k,0,&mut c[ko..ko+KEY_BYTES]);
            encode(&k,1,&mut s[ko..ko+KEY_BYTES]);
        }
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn dcf_evaluate(n: usize, party: u8, keys: *const u8,
    prg_keys: *const u8, inputs: *const u32, delta_share: *const u8, bits: *mut u8) -> i32 {
    if n==0 || n>65536 || party>1 {return -1;}
    let keys=std::slice::from_raw_parts(keys,n*2*KEY_BYTES);
    let xs=std::slice::from_raw_parts(inputs,n);
    let ds=std::slice::from_raw_parts(delta_share,n);
    let out=std::slice::from_raw_parts_mut(bits,n);
    let dcf=create(std::slice::from_raw_parts(prg_keys,64));
    for i in 0..n {
        let mut bit=ds[i]&1;
        let x=xs[i].to_be_bytes();
        for prefix in 0..2 {
            let off=(i*2+prefix)*KEY_BYTES;
            let key=decode(&keys[off..off+KEY_BYTES]);
            let mut y=ByteGroup([0u8;16]);
            dcf.eval(party!=0,&key,&[&x],&mut [&mut y]);
            // XOR 群投影到第一个比特，仍为 Z_2 的 DCF 输出。
            bit^=y.0[0]&1;
        }
        out[i]=bit;
    }
    0
}
