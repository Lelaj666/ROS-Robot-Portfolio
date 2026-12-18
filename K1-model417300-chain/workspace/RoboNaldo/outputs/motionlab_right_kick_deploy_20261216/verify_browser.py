import json
from pathlib import Path
from playwright.sync_api import sync_playwright
base=Path(__file__).resolve().parent
deploy=json.loads((base/'deployment.json').read_text())
errors=[]
with sync_playwright() as p:
    browser=p.chromium.launch(executable_path='/workspace/supermimic_vibed/.runtime/browser131/chrome-headless-shell-linux64/chrome-headless-shell',headless=True,args=['--no-sandbox','--use-angle=swiftshader','--enable-unsafe-swiftshader'])
    page=browser.new_page(viewport={'width':1440,'height':1050})
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto(deploy['url'],wait_until='networkidle')
    page.wait_for_function("window.motionLab?.data?.kind === 'policy'",timeout=60000)
    assert page.locator('#viewport > canvas').count()==1
    assert page.locator('.joint-row').count()==22
    assert page.evaluate('motionLab.data.ball.pose.length')==612
    page.locator('#timeline').evaluate("el=>{el.value=110;el.dispatchEvent(new Event('input',{bubbles:true}));}")
    page.screenshot(path=str(base/'motionlab_football.png'),full_page=True)
    report={'url':deploy['url'],'errors':errors,'webgl_canvas':True,'joints':22,'frames':page.evaluate('motionLab.data.frames'),'ball_frames':page.evaluate('motionLab.data.ball.pose.length'),'failed':page.evaluate('motionLab.data.failed'),'scene':page.locator('#scene-select').input_value(),'checkpoint':page.evaluate('motionLab.data.checkpoint')}
    assert not errors,errors
    assert report['scene']=='football'
    (base/'browser_validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(report,ensure_ascii=False))
    browser.close()
