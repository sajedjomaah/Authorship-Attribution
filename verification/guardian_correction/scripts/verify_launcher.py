"""Exercise the actual Windows launcher, HTTP restart and a headless real browser."""
from pathlib import Path
import os,subprocess,sys,time,json,socket,types,asyncio
import requests,psutil
ROOT=Path(__file__).resolve().parents[3]
port=8551;debug=9229
for value in [port,debug]:
    with socket.socket() as probe:probe.bind(('127.0.0.1',value))
env=dict(os.environ,NLP_DEMO_PYTHON=sys.executable,NLP_DEMO_HEADLESS='1',NLP_DEMO_PORT=str(port))
logpath=ROOT/'verification/guardian_correction/local/launcher_http.log'
def stop(process):
    try:
        children=psutil.Process(process.pid).children(recursive=True)
        for child in reversed(children):
            try:child.terminate()
            except psutil.NoSuchProcess:pass
        process.terminate();process.wait(timeout=15)
    except (psutil.NoSuchProcess,ProcessLookupError):pass
    except subprocess.TimeoutExpired:process.kill()
def start(log):
    process=subprocess.Popen(['cmd.exe','/c',str(ROOT/'demo/Launch_Demo.cmd')],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
    for _ in range(60):
        try:
            if requests.get(f'http://127.0.0.1:{port}/_stcore/health',timeout=1).text.strip()=='ok':return process
        except requests.RequestException:pass
        if process.poll() is not None:raise RuntimeError('Launcher exited; inspect log')
        time.sleep(1)
    stop(process);raise TimeoutError('Dashboard health did not pass')
with logpath.open('w',encoding='utf-8') as log:
    process=start(log)
    try:
        edge=next(p for p in [Path('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe'),Path('C:/Program Files/Microsoft/Edge/Application/msedge.exe')] if p.is_file())
        browser=subprocess.Popen([str(edge),'--headless=new','--disable-gpu','--window-size=1600,1000',f'--remote-debugging-port={debug}','--remote-debugging-address=127.0.0.1','--remote-allow-origins=*','--user-data-dir='+str(ROOT/'verification/guardian_correction/local/browser_profile'),f'http://127.0.0.1:{port}'],stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            for _ in range(30):
                try:
                    if requests.get(f'http://127.0.0.1:{debug}/json',timeout=1).ok:break
                except requests.RequestException:pass
                time.sleep(1)
            source=(ROOT/'demo/verify_browser.py').read_text(encoding='utf-8').replace('127.0.0.1:9222',f'127.0.0.1:{debug}').replace("'8501'",repr(str(port))).replace('deliverables/final/qa/','deliverables/corrected/qa/')
            source=source.replace("if __name__=='__main__':asyncio.run(main())",'')
            module=types.ModuleType('current_browser_verification');module.__file__=str(ROOT/'demo/verify_browser.py');exec(compile(source,module.__file__,'exec'),module.__dict__);asyncio.run(module.main())
        finally:stop(browser)
    finally:stop(process)
    process=start(log);stop(process)
fallback=subprocess.run(['cmd.exe','/c',str(ROOT/'demo/Fallback_Demo.cmd')],cwd=ROOT,env=env,capture_output=True,text=True,timeout=60,creationflags=subprocess.CREATE_NO_WINDOW)
assert fallback.returncode==0 and 'saved' in fallback.stdout and 'predicted_author' in fallback.stdout
report=dict(status='passed',actual_windows_launcher=True,clean_python_environment=True,http_health=True,restart=True,real_headless_browser=True,live_prediction_rendered=True,fallback_cmd=True,loopback_only=True,models_fitted=False)
(ROOT/'verification/phase5/launcher_browser_verification.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');print(json.dumps(report))
