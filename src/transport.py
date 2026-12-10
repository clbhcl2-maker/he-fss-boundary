"""实际 TCP 帧的本机转发；每帧到达后安排单向延迟，保留 FIFO。"""
import queue
import socket
import struct
import threading
import time
import ctypes
import os

MAX_FRAME = 32 * 1024 * 1024

class PreciseWait:
    """Windows 进程内高分辨率等待对象；不调用全局 timeBeginPeriod。"""
    def __init__(self):
        self.handle=None
        if os.name=='nt':
            self.kernel=ctypes.WinDLL('kernel32',use_last_error=True)
            self.kernel.CreateWaitableTimerExW.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_uint32,ctypes.c_uint32]
            self.kernel.CreateWaitableTimerExW.restype=ctypes.c_void_p
            self.kernel.SetWaitableTimer.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_int64),ctypes.c_long,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int]
            self.kernel.WaitForSingleObject.argtypes=[ctypes.c_void_p,ctypes.c_uint32]
            self.kernel.CloseHandle.argtypes=[ctypes.c_void_p]
            self.handle=self.kernel.CreateWaitableTimerExW(None,None,2,0x1F0003)
            if not self.handle:
                raise OSError(ctypes.get_last_error(),'无法创建高分辨率等待器')

    def wait(self,seconds):
        if seconds<=0:
            return
        if self.handle:
            due=ctypes.c_int64(-max(1,int(seconds*10_000_000)))
            if not self.kernel.SetWaitableTimer(self.handle,ctypes.byref(due),0,None,None,False):
                raise OSError(ctypes.get_last_error(),'等待器配置失败')
            self.kernel.WaitForSingleObject(self.handle,0xFFFFFFFF)
        else:
            time.sleep(seconds)

    def close(self):
        if self.handle:
            self.kernel.CloseHandle(self.handle);self.handle=None

def recv_exact(sock, n):
    parts = []
    while n:
        block = sock.recv(n)
        if not block:
            raise EOFError('连接关闭')
        parts.append(block)
        n -= len(block)
    return b''.join(parts)

def send_frame(sock, data):
    sock.sendall(struct.pack('!I',len(data))+data)

def recv_frame(sock):
    n, = struct.unpack('!I',recv_exact(sock,4))
    if n > MAX_FRAME:
        raise ValueError('帧长度越界')
    return recv_exact(sock,n)

def connect(port):
    sock=socket.create_connection(('127.0.0.1',port),timeout=30)
    sock.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
    return sock

class DelayProxy:
    def __init__(self, rtt_ms=0):
        self.delay = rtt_ms/2000
        self.listeners=[]
        self.sockets=[]
        self.trace=[]
        self.errors=[]
        self.threads=[]
        self.closed=threading.Event()
        self.ready=threading.Event()
        for _ in range(2):
            s=socket.socket()
            s.bind(('127.0.0.1',0))
            s.listen(1)
            self.listeners.append(s)
        self.ports=[s.getsockname()[1] for s in self.listeners]
        self.launch=threading.Thread(target=self._accept,daemon=True)
        self.launch.start()

    def _accept(self):
        try:
            self.sockets=[s.accept()[0] for s in self.listeners]
            for s in self.sockets:
                s.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
            for direction in range(2):
                q=queue.Queue()
                for fn,args in [(self._read,(direction,q)),(self._write,(direction,q))]:
                    t=threading.Thread(target=fn,args=args,daemon=True)
                    self.threads.append(t)
                    t.start()
            self.ready.set()
        except OSError as e:
            if not self.closed.is_set():
                self.errors.append(str(e))

    def _read(self,direction,q):
        try:
            while not self.closed.is_set():
                data=recv_frame(self.sockets[direction])
                received=time.perf_counter_ns()
                entry={'direction':'C→S' if direction==0 else 'S→C',
                       'proxy_received_ns':received,'length':len(data)+4,'frame':data}
                self.trace.append(entry)
                q.put((received + int(self.delay*1e9),data,entry))
        except (EOFError,OSError) as e:
            if not self.closed.is_set() and isinstance(e,OSError):
                self.errors.append(str(e))
        finally:
            q.put(None)

    def _write(self,direction,q):
        timer=PreciseWait()
        try:
            while not self.closed.is_set():
                item=q.get()
                if item is None:
                    return
                due,data,entry=item
                remaining=(due-time.perf_counter_ns())/1e9
                if remaining>0:
                    timer.wait(remaining)
                if self.closed.is_set():
                    return
                send_frame(self.sockets[1-direction],data)
                entry['proxy_forwarded_ns']=time.perf_counter_ns()
        except OSError as e:
            if not self.closed.is_set():
                self.errors.append(str(e))
        finally:
            timer.close()

    def close(self):
        self.closed.set()
        for s in self.sockets+self.listeners:
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            s.close()
        for t in self.threads:
            t.join(timeout=1)
        self.launch.join(timeout=1)

def calibrate(rtt_ms,warmups=5,repetitions=20):
    proxy=DelayProxy(rtt_ms)
    c,s=connect(proxy.ports[0]),connect(proxy.ports[1])
    def echo():
        for _ in range(warmups+repetitions):
            send_frame(s,recv_frame(s))
    thread=threading.Thread(target=echo)
    thread.start()
    proxy.ready.wait(10)
    rows=[]
    for i in range(warmups+repetitions):
        start=time.perf_counter_ns()
        send_frame(c,b'ping-64-'+bytes(56))
        received=recv_frame(c)
        end=time.perf_counter_ns()
        rows.append({'target_rtt_ms':rtt_ms,'trial':i-warmups,'warmup':i<warmups,
                     'actual_rtt_ms':(end-start)/1e6,'error':int(len(received)!=64)})
    thread.join()
    c.close();s.close();proxy.close()
    return rows
