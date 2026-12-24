"""Byte-accounting reference requested alongside FP16 compression; no QA claim."""
import struct,zlib,statistics
from .common import *

def encode(texts):
    data=[s.encode('utf-8') for s in texts];offsets=[0]
    for b in data:offsets.append(offsets[-1]+len(b))
    if len(texts)>255 or offsets[-1]>65535:raise ValueError('Reference format limit, no truncation')
    body=b''.join(data);header=struct.pack('<4sBBHI',b'DMUT',1,len(texts),len(body),zlib.crc32(body));blob=header+struct.pack('<'+'H'*len(offsets),*offsets)+body;return blob+bytes((-len(blob))%8)

def decode(blob):
    magic,version,n,size,crc=struct.unpack_from('<4sBBHI',blob);assert magic==b'DMUT' and version==1;start=12+2*(n+1);off=struct.unpack_from('<'+'H'*(n+1),blob,12);body=blob[start:start+size];assert zlib.crc32(body)==crc and off[0]==0 and off[-1]==size and len(blob)-start-size<8 and not any(blob[start+size:]);return [body[off[i]:off[i+1]].decode('utf-8') for i in range(n)]

def execute(ctx):
    assert (ctx.run/'section5_prototype_report.md').exists()
    items=rows(latest(ctx.run,'encode')/'input_manifest.jsonl');records=[]
    for x in items:
        rs=rows(Path(x['folder'])/'rows.jsonl');texts=[r['ref'] for r in rs];blob=encode(texts);restored=decode(blob);assert restored==texts
        folder=ctx.out/'roots'/digest(x['root_id']);folder.mkdir(parents=True);path=folder/'text.bin';path.write_bytes(blob);assert decode(path.read_bytes())==texts
        records.append(dict(root_id=x['root_id'],condition=x['condition'],source=x['source'],sentences=len(texts),UTF8_text_bytes=sum(len(s.encode()) for s in texts),header_bytes=12,index_bytes=2*(len(texts)+1),actual_root_bytes=len(blob),within_32768=len(blob)<=32768,exact_roundtrip_sentences=len(restored),compression_vs_FP16=131072/len(blob),shared_decoder_parameter_bytes=0,root_sha256=sha(path)))
    csvwrite(ctx.out/'actual_bytes_and_roundtrip.csv',records);summary=[]
    for source in ['controlled','natural']:
        rs=[r for r in records if r['source']==source];summary.append(dict(source=source,roots=len(rs),text_bytes_mean=statistics.mean(r['UTF8_text_bytes'] for r in rs),serialized_bytes_mean=statistics.mean(r['actual_root_bytes'] for r in rs),serialized_bytes_max=max(r['actual_root_bytes'] for r in rs),fits32KiB=sum(r['within_32768'] for r in rs),exact_sentence_roundtrip=sum(r['exact_roundtrip_sentences'] for r in rs)))
    doc='# 原文UTF8存储字节参照\n\n'+table(summary)+'\n\n该参照只证明输入文字能否在同一容量上限内无损保存并原字符串恢复；不声称完成自然问题理解或查询问答。头部、CRC、65个偏移和对齐全部计入实际字节，读取函数只访问text.bin。若原文已能装入32KiB，PCA根相对128KiB FP16向量的4倍压缩不能解释为比原文节省空间。后续查询比较须同时报告文字检索/索引/编码成本，不能把文字本来可保存的事实损失归因于字节上限本身。\n'
    (ctx.out/'report.md').write_text(doc);(ctx.run/'plaintext_storage_reference.md').write_text(doc);write(ctx.out/'summary.json',summary);return dict(roots=len(records),fit32KiB=sum(r['within_32768'] for r in records),new_training_updates=0,QA_evaluated=False)
