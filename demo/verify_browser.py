"""Headless Edge browser check through its local DevTools WebSocket."""
import asyncio,base64,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'demo/local/ui_deps'))
import requests
from tornado.websocket import websocket_connect

async def main():
    tabs=requests.get('http://127.0.0.1:9222/json',timeout=10).json();target=next(t for t in tabs if t['type']=='page' and '8501' in t['url'])
    ws=await websocket_connect(target['webSocketDebuggerUrl']);counter=0
    async def command(method,params=None):
        nonlocal counter
        counter+=1;current=counter;await ws.write_message(json.dumps(dict(id=current,method=method,params=params or {})))
        while True:
            value=json.loads(await ws.read_message())
            if value.get('id')==current:
                if 'error' in value:raise RuntimeError(value['error'])
                return value.get('result',{})
    async def evaluate(expression):return await command('Runtime.evaluate',dict(expression=expression,awaitPromise=True,returnByValue=True))
    for _ in range(15):
        value=await evaluate("new Promise(resolve=>setTimeout(()=>resolve(document.body.innerText.includes('Authorship Lab')),1000))")
        if value.get('result',{}).get('value'):break
    else:raise AssertionError('Dashboard did not finish rendering.')
    await evaluate("new Promise(resolve=>setTimeout(resolve,1500))")
    await evaluate("window.scrollTo(0,0);document.documentElement.scrollLeft=0;document.body.scrollLeft=0")
    geometry=await evaluate("JSON.stringify({x:window.scrollX,y:window.scrollY,w:window.innerWidth,h:window.innerHeight,side:document.querySelector('[data-testid=stSidebar]').getBoundingClientRect().toJSON()})")
    print('Browser geometry',geometry['result']['value'])
    shot=await command('Page.captureScreenshot',dict(format='png',captureBeyondViewport=False));(ROOT/'deliverables/final/qa/dashboard_initial.png').write_bytes(base64.b64decode(shot['data']))
    clicked=await evaluate("(()=>{const b=Array.from(document.querySelectorAll('button')).find(x=>x.textContent.includes('Predict author')); if(!b) return false; b.click(); return true;})()")
    assert clicked['result']['value']
    for _ in range(15):
        status=await evaluate("new Promise(resolve=>setTimeout(()=>resolve(document.body.innerText.includes('Predicted author')),1000))")
        if status.get('result',{}).get('value'):break
    else:raise AssertionError('Live browser prediction did not appear.')
    await evaluate("new Promise(resolve=>setTimeout(resolve,1000))")
    await evaluate("window.scrollTo(0,0)")
    shot=await command('Page.captureScreenshot',dict(format='png',captureBeyondViewport=False));(ROOT/'deliverables/final/qa/dashboard_prediction.png').write_bytes(base64.b64decode(shot['data']))
    p=ROOT/'demo/ui_verification.json';v=json.loads(p.read_text());v['browser_verification']=dict(browser='Installed Microsoft Edge,headless',initial_dashboard_rendered=True,live_predict_button_clicked=True,predicted_author_rendered=True,screenshots=['deliverables/final/qa/dashboard_initial.png','deliverables/final/qa/dashboard_prediction.png']);p.write_text(json.dumps(v,indent=2)+'\n',encoding='utf-8')
    await command('Browser.close');print('Real browser rendering and live prediction passed.')

if __name__=='__main__':asyncio.run(main())
