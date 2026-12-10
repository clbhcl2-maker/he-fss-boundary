"""Fetch immutable native sources/packages into HEFSS_HOME, never the repository."""
import argparse,concurrent.futures,hashlib,io,json,os,tarfile,urllib.request,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
HOME=Path(os.environ.get('HEFSS_HOME',str(ROOT.parent/(ROOT.name+'-local')))).resolve()

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def extract(tar,destination,strip=False):
    destination.mkdir(parents=True,exist_ok=True)
    for member in tar:
        parts=Path(member.name).parts
        if strip:parts=parts[1:]
        if not parts:continue
        target=destination.joinpath(*parts).resolve()
        if destination.resolve() not in target.parents:raise ValueError('Archive path escape')
        if member.issym() or member.islnk():raise ValueError('Archive link not allowed')
        if member.isdir():target.mkdir(parents=True,exist_ok=True)
        elif member.isfile():
            target.parent.mkdir(parents=True,exist_ok=True)
            with tar.extractfile(member) as src,target.open('wb') as dst:
                import shutil
                shutil.copyfileobj(src,dst)

def fetch(item,record=False):
    name,spec=item;cache=HOME/'downloads';cache.mkdir(parents=True,exist_ok=True)
    archive=cache/(name+'.archive');expected=spec.get('sha256')
    if not expected and not record:raise ValueError('Missing locked SHA256: '+name)
    if not archive.exists() or (expected and digest(archive)!=expected):
        tmp=archive.with_suffix('.tmp')
        request=urllib.request.Request(spec['url'],headers={'User-Agent':'he-fss-boundary/1'})
        with urllib.request.urlopen(request,timeout=180) as src,tmp.open('wb') as dst:
            import shutil
            shutil.copyfileobj(src,dst)
        if expected and digest(tmp)!=expected:raise ValueError('Checksum mismatch: '+name)
        os.replace(tmp,archive)
    actual=digest(archive)
    dest=HOME/spec['destination'];marker=dest/('.he-fss-'+name+'.json')
    if not marker.exists() or json.loads(marker.read_text()).get('sha256')!=actual:
        if spec['kind']=='zip':
            dest.mkdir(parents=True,exist_ok=True)
            with zipfile.ZipFile(archive) as z:
                for member in z.infolist():
                    name_in=member.filename
                    prefix=spec.get('strip_prefix','')
                    if prefix and not name_in.startswith(prefix):continue
                    if prefix:name_in=name_in[len(prefix):]
                    if not name_in:continue
                    target=(dest/name_in).resolve()
                    if dest.resolve() not in target.parents:raise ValueError('Zip path escape')
                    if member.is_dir():target.mkdir(parents=True,exist_ok=True)
                    else:
                        target.parent.mkdir(parents=True,exist_ok=True)
                        with z.open(member) as src,target.open('wb') as dst:
                            import shutil
                            shutil.copyfileobj(src,dst)
        elif spec['kind']=='conda':
            import zstandard
            with zipfile.ZipFile(archive) as z:
                for n in z.namelist():
                    if n.endswith('.tar.zst'):
                        with z.open(n) as compressed,zstandard.ZstdDecompressor().stream_reader(compressed) as stream:
                            with tarfile.open(fileobj=stream,mode='r|') as tar:extract(tar,dest)
        else:
            with tarfile.open(archive,mode='r:*') as tar:extract(tar,dest,strip=True)
        marker.write_text(json.dumps({'url':spec['url'],'sha256':actual},indent=2))
    print(name,actual,flush=True)
    return name,actual

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--record-lock',action='store_true',help='Maintainer-only: record SHA256 of fixed revision archives');a=p.parse_args()
    path=ROOT/'configs/dependencies.lock.json';lock=json.loads(path.read_text())
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        results=list(pool.map(lambda item:fetch(item,a.record_lock),lock.items()))
    if a.record_lock:
        for name,sha in results:lock[name]['sha256']=sha
        path.write_text(json.dumps(lock,indent=2)+'\n')
    (HOME/'dependencies_verified.json').write_text(json.dumps(dict(results),indent=2))
