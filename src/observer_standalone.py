"""独立 D 程序：只读取标准输入中的自身遮罩与监听帧，不导入实验配置。"""
import pickle
import struct
import sys
import numpy as np

HEADER=struct.Struct('!4sB16s32sIIBQHI')
TLV=struct.Struct('!HI')

def exact(stream,n):
    parts=[]
    while n:
        part=stream.read(n)
        if not part:
            raise EOFError('观察者控制管道关闭')
        parts.append(part);n-=len(part)
    return b''.join(parts)

def packet_read():
    size,=struct.unpack('!I',exact(sys.stdin.buffer,4))
    return pickle.loads(exact(sys.stdin.buffer,size))

def packet_write(value):
    data=pickle.dumps(value,protocol=5)
    sys.stdout.buffer.write(struct.pack('!I',len(data))+data)
    sys.stdout.buffer.flush()

def observe(request):
    records={0:[],1:[]}
    visible=set();protected=0
    for frame in request['listening_frames']:
        direction=HEADER.unpack_from(frame)[6]
        fields={};offset=HEADER.size
        while offset<len(frame):
            kind,size=TLV.unpack_from(frame,offset);offset+=TLV.size
            fields[kind]=frame[offset:offset+size];offset+=size
        visible.update(fields);protected+=int(5 in fields)
        if 6 in fields:
            records[direction].append(fields[6])
    result={'visible_field_ids':sorted(visible),'protected_records':protected,
            'available_clear_mask_records':sum(len(x) for x in records.values())}
    for epoch,mask in enumerate(request['dealer_masks']):
        available=all(len(records[d])>epoch for d in (0,1))
        result[f'method_has_inputs_{epoch}']=available
        if available:
            c=np.frombuffer(records[0][epoch],dtype='<u4')
            s=np.frombuffer(records[1][epoch],dtype='<u4')
            r=np.frombuffer(mask,dtype='<u4')
            result[f'candidate_{epoch}']=(c+s-r).astype(np.uint32).tobytes()
        else:
            result[f'candidate_{epoch}']=None
    return result

if __name__=='__main__':
    while True:
        request=packet_read()
        if request is None:
            break
        packet_write(observe(request))
