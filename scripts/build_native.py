"""Rebuild real DCF, libOTe/ROT and SCI from pinned sources. All products external."""
import hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
HOME=Path(os.environ.get('HEFSS_HOME',str(ROOT.parent/(ROOT.name+'-local')))).resolve()
BUILD=HOME/'build';LOGS=BUILD/'logs';LOGS.mkdir(parents=True,exist_ok=True)
STAGE=HOME/'stage';SOURCES=HOME/'sources';TOOLS=HOME/'tools';NATIVE=HOME/'native';NATIVE.mkdir(exist_ok=True)
CMAKE=HOME/'venv/Lib/site-packages/cmake/data/bin/cmake.exe'

def run(name,cmd):
    print('BUILD',name,flush=True)
    with (LOGS/(name+'.log')).open('w',encoding='utf-8') as log:
        result=subprocess.run([str(x) for x in cmd],stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
    if result.returncode:
        print((LOGS/(name+'.log')).read_text(encoding='utf-8',errors='replace')[-7000:],flush=True)
        raise RuntimeError('Build failed: '+name)

def cmake(name,source,options=(),compiler=None,install=True):
    directory=BUILD/name
    args=[CMAKE,'--fresh','-S',source,'-B',directory,'-G','Ninja','-DCMAKE_BUILD_TYPE=Release','-DCMAKE_TRY_COMPILE_CONFIGURATION=Release','-DCMAKE_INSTALL_PREFIX='+STAGE.as_posix(),'-DCMAKE_PREFIX_PATH='+STAGE.as_posix()]
    if compiler:args+=['-DCMAKE_CXX_COMPILER='+str(compiler)]
    args+=list(options);run(name+'_configure',args);run(name+'_build',[CMAKE,'--build',directory,'--parallel','2']+(['--target',{'libote':'libOTe','macoro':'macoro','coproto':'coproto','rot':'shiyan_rot','sci':'shiyan_sci'}[name]] if name in ('libote','macoro','coproto','rot','sci') else []))
    if install:run(name+'_install',[CMAKE,'--install',directory,'--config','Release'])

def portable_msvc():
    vc=next((TOOLS/'msvc/VC/Tools/MSVC').iterdir())
    sdk=TOOLS/'windows-sdk';version=next((sdk/'c/Include').iterdir()).name
    bins=[vc/'bin/Hostx64/x64',sdk/'bin'/version/'x64',HOME/'python',HOME/'venv/Scripts']
    os.environ['PATH']=os.pathsep.join(str(x) for x in bins)+os.pathsep+os.environ['PATH']
    os.environ['INCLUDE']=';'.join(str(x) for x in [vc/'include',*[sdk/'c/Include'/version/n for n in ('ucrt','shared','um','winrt','cppwinrt')]])
    os.environ['LIB']=';'.join(str(x) for x in [vc/'lib/x64',vc/'lib/onecore/x64',sdk/'c/ucrt/x64',sdk/'c/um/x64'])
    os.environ['VCToolsInstallDir']=str(vc)+os.sep
    os.environ['WindowsSdkDir']=str(sdk/'c')+os.sep
    os.environ['WindowsSDKVersion']=version+os.sep
    for binary in ('cl','link','lib','rc','mt'):
        if not shutil.which(binary):raise FileNotFoundError('Portable tool missing: '+binary)

if __name__=='__main__':
    portable_msvc()
    clang=TOOLS/'clang/Library/bin/clang-cl.exe'
    if not clang.exists():os.link(TOOLS/'clang/Library/bin/clang-20.exe',clang)
    lib=SOURCES/'libOTe';deps=lib/'out'
    cmake('function2',deps/'function2',['-DBUILD_TESTING=OFF'])
    cmake('span',deps/'span-lite',['-DSPAN_LITE_OPT_BUILD_TESTS=OFF','-DSPAN_LITE_OPT_BUILD_EXAMPLES=OFF'])
    cmake('macoro',deps/'macoro',['-DMACORO_CPP_VER=20','-DMACORO_TESTS=OFF','-DMACORO_FETCH_AUTO=OFF'])
    cmake('coproto',deps/'coproto',['-DCOPROTO_CPP_VER=20','-DCOPROTO_ENABLE_BOOST=OFF','-DCOPROTO_ENABLE_OPENSSL=OFF','-DCOPROTO_FETCH_AUTO=OFF'])
    cmake('libote',lib,['-DLIBOTE_BUILD_DIR='+(BUILD/'libote').as_posix(),'-DOC_THIRDPARTY_HINT='+STAGE.as_posix(),'-DENABLE_SIMPLESTOT=ON','-DENABLE_IKNP=ON','-DENABLE_KOS=ON','-DENABLE_MOCK_OT=OFF','-DENABLE_LOGVOLE=OFF','-DENABLE_SODIUM=OFF','-DENABLE_RELIC=OFF','-DENABLE_BOOST=OFF','-DENABLE_OPENSSL=OFF','-DENABLE_PORTABLE_AES=ON','-DENABLE_SPAN_LITE=ON','-DFETCH_AUTO=OFF','-DCRYPTO_TOOLS_STD_VER=20','-DLIBDIVIDE_INCLUDE_DIRS='+(deps/'libdivide').as_posix()],install=False)
    # Patch the registry dependency to the checksum-verified, external crate source.
    patch='patch.crates-io.fss-rs.path="'+(SOURCES/'fss-rs').as_posix()+'"'
    run('dcf',[shutil.which('cargo'),'--config',patch,'build','--release','--locked','--manifest-path',ROOT/'src/native/dcf/Cargo.toml'])
    shutil.copy2(BUILD/'dcf/release/shiyan_dcf.dll',NATIVE/'shiyan_dcf.dll')
    cmake('rot',ROOT/'src/native/rot',['-DHEFSS_HOME='+HOME.as_posix()],install=False)
    shutil.copy2(BUILD/'rot/shiyan_rot.dll',NATIVE/'shiyan_rot.dll')
    run('sci_overlay',[sys.executable,'-B',ROOT/'scripts/prepare_sci_overlay.py'])
    cmake('sci',ROOT/'src/native/sci_adapter',['-DHEFSS_HOME='+HOME.as_posix()],compiler=clang,install=False)
    shutil.copy2(BUILD/'sci/shiyan_sci.dll',NATIVE/'shiyan_sci.dll')
    manifest={'source_lock_sha256':hashlib.sha256((ROOT/'configs/dependencies.lock.json').read_bytes()).hexdigest(),'compiler':{'rust':subprocess.check_output(['rustc','--version'],text=True).strip(), 'msvc':subprocess.run(['cl'],capture_output=True,text=True).stderr.splitlines()[0], 'clang':subprocess.check_output([str(clang),'--version'],text=True).splitlines()[0], 'sdk_include_version':next((TOOLS/'windows-sdk/c/Include').iterdir()).name},'dlls':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in NATIVE.glob('*.dll')},'built_from_sources':True,'timestamp':time.time()}
    (HOME/'native_build.json').write_text(json.dumps(manifest,indent=2))
    print('All three real native backends built:',NATIVE,flush=True)
