"""仅调整 SCI 熵源与传输；保存补丁和源文件校验。"""
import difflib, hashlib, json, pathlib, os, shutil
ROOT=pathlib.Path(__file__).resolve().parents[1]
HOME=pathlib.Path(os.environ.get('HEFSS_HOME',str(ROOT.parent/(ROOT.name+'-local'))))
UPSTREAM=HOME/'sources/EzPC/SCI/src'
OVERLAY=HOME/'generated/overlay'
LOGS=HOME/'build/logs'
LOGS.mkdir(parents=True,exist_ok=True)
(OVERLAY/'utils').mkdir(parents=True,exist_ok=True)
shutil.copy2(ROOT/'src/native/sci_adapter/overlay/utils/net_io_channel.h',OVERLAY/'utils/net_io_channel.h')
src=UPSTREAM/'utils/prg.h'
text=src.read_text(encoding='utf-8')
start=text.index('      block128 v;\n#ifdef EMP_USE_RANDOM_DEVICE')
end=text.index('      reseed(&v);',start)
text=text[:start]+'      block128 v;\n      shiyan_secure_random(&v,sizeof(v));\n'+text[end:]
start=text.index('      alignas(32) block256 v;\n#ifdef EMP_USE_RANDOM_DEVICE')
end=text.index('      reseed(&v);',start)
text=text[:start]+'      alignas(32) block256 v;\n      shiyan_secure_random(&v,sizeof(v));\n'+text[end:]
text=text.replace('namespace sci {','extern "C" void shiyan_secure_random(void*,size_t);\nnamespace sci {',1)
dst=OVERLAY/'utils/prg.h'
dst.write_text(text,encoding='utf-8')
patch=''.join(difflib.unified_diff(src.read_text(encoding='utf-8').splitlines(True),text.splitlines(True),fromfile='SCI/utils/prg.h',tofile='overlay/utils/prg.h'))
(LOGS/'sci_entropy_patch.diff').write_text(patch,encoding='utf-8')
record={'upstream_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'overlay_sha256':hashlib.sha256(dst.read_bytes()).hexdigest(),'变更':'默认 PRG128/PRG256 的根种子改由 BCryptGenRandom 产生，避免不检查 RDSEED 成功位；AES 扩展算法不变。'}
(LOGS/'sci_adapter_source_audit.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
protocol_source=UPSTREAM/'GC/protocol_execution.h'
protocol_text=protocol_source.read_text(encoding='utf-8')
protocol_overlay=OVERLAY/'GC/protocol_execution.h'
protocol_overlay.parent.mkdir(parents=True,exist_ok=True)
protocol_overlay.write_text(protocol_text.replace('#include <pthread.h>\n',''),encoding='utf-8')
(LOGS/'sci_portability_patch.diff').write_text(''.join(difflib.unified_diff(protocol_text.splitlines(True),protocol_overlay.read_text(encoding='utf-8').splitlines(True),fromfile='SCI/GC/protocol_execution.h',tofile='overlay/GC/protocol_execution.h')),encoding='utf-8')
ot_source=UPSTREAM/'OT/split-iknp.h'
ot_text=ot_source.read_text(encoding='utf-8')
old='    cot_send_post(data0, corr, length);\n'
if ot_text.count(old)!=1:raise ValueError('SCI send_cot 源码版本不匹配')
ot_updated=ot_text.replace(old,old+'    io->flush(); // 保护记录适配：并行发送方向结束时提交已生成消息。\n')
ot_overlay=OVERLAY/'OT/split-iknp.h'
ot_overlay.parent.mkdir(parents=True,exist_ok=True);ot_overlay.write_text(ot_updated,encoding='utf-8')
(LOGS/'sci_transport_flush_patch.diff').write_text(''.join(difflib.unified_diff(ot_text.splitlines(True),ot_updated.splitlines(True),fromfile='SCI/OT/split-iknp.h',tofile='overlay/OT/split-iknp.h')),encoding='utf-8')
