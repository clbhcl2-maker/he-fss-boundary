from common import OUTPUT, NATIVE_DIR, TOOLS
"""SCI 原语 ABI 与受保护记录适配；所有原语材料仅留在本端进程。"""
import ctypes,os,queue,struct,threading,time,traceback
import numpy as np
from common import ROOT

SEND=ctypes.CFUNCTYPE(ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_size_t)
RECV=ctypes.CFUNCTYPE(ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_size_t)

class SciTransport:
    def __init__(self,ch):
        self.ch=ch
        self.queues=[queue.Queue() for _ in range(3)]
        self.applications={k:queue.Queue() for k in (6,7,8,14)}
        self.buffers=[bytearray() for _ in range(3)]
        self.current_event=[None]*3
        self.consumed=[None]*3
        self.lock=threading.Lock()
        self.phase='一次性 SCI 预处理'
        self.error=None
        self.stopping=False
        self.send_callback=SEND(self._send)
        self.recv_callback=RECV(self._receive)
        self.thread=threading.Thread(target=self._reader,daemon=True)
        self.thread.start()

    def debug(self,operation,stream,length):
        if os.environ.get('SHIYAN_SCI_DEBUG')=='1':
            with (OUTPUT/'diagnostics'/f'sci_callback_{self.ch.role}.csv').open('a',encoding='utf-8') as f:
                f.write(f'{time.perf_counter_ns()},{operation},{stream},{length}\n')

    def _reader(self):
        try:
            while not self.stopping:
                kind,fields,head=self.ch.receive_raw()
                if kind not in (9,12,13,6,7,8,14):
                    raise ValueError('SCI 传输消息类型错误')
                data=self.ch.finish_receive(fields,head)
                if kind in self.applications:
                    self.applications[kind].put((data,self.ch.last_received))
                    continue
                if not data or data[0]>2:
                    raise ValueError('SCI 流编号错误')
                self.queues[data[0]].put((data[1:],self.ch.last_received))
                self.debug('wire_received',data[0],len(data)-1)
        except Exception:
            if not self.stopping:
                self.error=traceback.format_exc()
                for q in self.queues:q.put((None,None))

    def _send(self,stream,pointer,length):
        try:
            if self.error:raise RuntimeError(self.error)
            data=bytes([stream])+ctypes.string_at(pointer,length)
            self.debug('send',stream,length)
            with self.lock:
                self.ch.protocol_stage=self.phase
                kind=9 if '预处理' in self.phase else (13 if '进位' in self.phase else 12)
                dependencies=[x for x in self.consumed if x]
                self.ch.send(kind,protected=data,deps=dependencies)
                self.ch.events[-1]['native_stream']=stream
                self.ch.events[-1]['native_payload_bytes']=length
            return 0
        except Exception:
            self.error=traceback.format_exc();return -1

    def _receive(self,stream,pointer,length):
        try:
            self.debug('recv_start',stream,length)
            block,event=self.queues[stream].get(timeout=300)
            if block is None:raise RuntimeError(self.error)
            if len(block)>length:raise ValueError('SCI 原生接收缓冲区不足')
            self.consumed[stream]=event
            ctypes.memmove(pointer,block,len(block))
            self.debug('recv_end',stream,len(block))
            return len(block)
        except Exception:
            self.error=traceback.format_exc();return -1

    def close(self):
        self.stopping=True

    def receive_application(self,kind):
        data,event=self.applications[kind].get(timeout=300)
        self.consumed[2]=event
        return data

    def send_application(self,kind,data):
        with self.lock:
            self.ch.protocol_stage=self.phase
            return self.ch.send(kind,protected=data,deps=[x for x in self.consumed if x])

class SCI:
    def __init__(self,role,transport,n=None,gc=False):
        self.directories=[]
        for path in (TOOLS/'openmp/Library/bin',TOOLS/'gmp/Library/bin',
                     NATIVE_DIR,TOOLS/'openssl/Library/bin'):
            if os.path.isdir(path):self.directories.append(os.add_dll_directory(str(path)))
        self.lib=ctypes.CDLL(str(NATIVE_DIR/'shiyan_sci.dll'))
        self.lib.sci_last_error.restype=ctypes.c_char_p
        self.lib.sci_new.argtypes=[ctypes.c_int,SEND,RECV];self.lib.sci_new.restype=ctypes.c_void_p
        self.lib.sci_gc_new.argtypes=[ctypes.c_int,ctypes.c_size_t,SEND,RECV];self.lib.sci_gc_new.restype=ctypes.c_void_p
        self.lib.sci_relu.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_void_p]
        self.lib.sci_carry.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.POINTER(ctypes.c_uint64)]
        self.lib.sci_centre.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_uint64,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.POINTER(ctypes.c_uint64)]
        self.lib.sci_round.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.POINTER(ctypes.c_uint64)]
        self.lib.sci_public_decode.argtypes=[ctypes.c_size_t,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p]
        self.lib.sci_centre_flags.argtypes=self.lib.sci_centre.argtypes
        self.lib.sci_round_opt.argtypes=self.lib.sci_round.argtypes
        self.lib.sci_carry_opt.argtypes=self.lib.sci_carry.argtypes
        self.lib.sci_free.argtypes=[ctypes.c_void_p];self.lib.sci_gc_free.argtypes=[ctypes.c_void_p]
        self.gc=gc
        self.transport=transport
        party=1 if role=='C' else 2
        if gc:self.handle=self.lib.sci_gc_new(party,n,transport.send_callback,transport.recv_callback)
        else:self.handle=self.lib.sci_new(party,transport.send_callback,transport.recv_callback)
        if not self.handle:self.check(-1)

    def check(self,status):
        if status!=0:raise RuntimeError(self.lib.sci_last_error().decode('utf-8','replace')+' '+str(self.transport.error))

    def relu(self,x):
        x=np.ascontiguousarray(x,dtype=np.uint32);y=np.empty_like(x)
        self.check(self.lib.sci_relu(self.handle,len(x),x.ctypes.data,y.ctypes.data))
        return y

    def carry(self,y,q_s,optimized=False):
        y=np.ascontiguousarray(y,dtype=np.uint32)
        q_s=np.ascontiguousarray(q_s,dtype=np.uint8)
        q_c=np.zeros(len(y),dtype=np.uint8);gates=ctypes.c_uint64()
        fn=self.lib.sci_carry_opt if optimized else self.lib.sci_carry
        self.check(fn(self.handle,len(y),y.ctypes.data,q_s.ctypes.data,q_c.ctypes.data,ctypes.byref(gates)))
        return q_c,gates.value

    def close(self):
        if self.handle:
            (self.lib.sci_gc_free if self.gc else self.lib.sci_free)(self.handle);self.handle=None

    def centre(self,share,q,mask):
        share=np.ascontiguousarray(share,dtype=np.uint64)
        mb=ctypes.create_string_buffer(mask);out=ctypes.create_string_buffer(len(share)*16);gates=ctypes.c_uint64()
        self.check(self.lib.sci_centre(self.handle,len(share),q,share.ctypes.data,mb,out,ctypes.byref(gates)))
        return out.raw,gates.value

    def public_decode(self,a,cosine,slots):
        av=ctypes.create_string_buffer(a);cosine=np.ascontiguousarray(cosine,dtype=np.int64)
        out=ctypes.create_string_buffer(slots*16)
        self.lib.sci_public_decode(len(a)//16,slots,av,cosine.ctypes.data,out)
        return out.raw

    def rounding(self,u,mask,shift=58,optimized=False):
        n=len(u)//16;uv=ctypes.create_string_buffer(u);mask=np.ascontiguousarray(mask,dtype=np.uint32)
        out=np.zeros(n,dtype=np.uint32);gates=ctypes.c_uint64()
        fn=self.lib.sci_round_opt if optimized else self.lib.sci_round
        self.check(fn(self.handle,n,shift,uv,mask.ctypes.data,out.ctypes.data,ctypes.byref(gates)))
        return out,gates.value

    def centre_flags(self,share,q,mask):
        share=np.ascontiguousarray(share,dtype=np.uint64);mask=np.ascontiguousarray(mask,dtype=np.uint8)
        if len(mask)!=2*len(share):raise ValueError('中心化比较位遮罩数量错误')
        out=np.zeros(len(mask),dtype=np.uint8);gates=ctypes.c_uint64()
        self.check(self.lib.sci_centre_flags(self.handle,len(share),q,share.ctypes.data,mask.ctypes.data,out.ctypes.data,ctypes.byref(gates)))
        return out,gates.value
