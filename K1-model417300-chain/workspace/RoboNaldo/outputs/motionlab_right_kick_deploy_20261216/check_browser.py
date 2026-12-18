import json
from pathlib import Path
from playwright.sync_api import sync_playwright

out = Path(__file__).resolve().parent
run = 'robonaldo_k1_right_kick_417300_deploy_20261216'
url = ('http://127.0.0.1:8765/?run=' + run + '&clip=k1_right_kick'
       '&checkpoint=ckpt_417300.pt&scene=football&view=iso&autoplay=1')
errors = []
with sync_playwright() as p:
    browser = p.chromium.launch(headless=True, executable_path=
        '/workspace/supermimic_vibed/.runtime/browsers/chromium_headless_shell-1248/chrome-headless-shell-linux64/chrome-headless-shell',
        args=['--no-sandbox', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'])
    page = browser.new_page(viewport={'width': 1512, 'height': 1100})
    page.on('pageerror', lambda e: errors.append(str(e)))
    page.goto(url, wait_until='networkidle')
    page.wait_for_function("motionLab.data?.kind === 'policy'", timeout=60000)
    info = page.evaluate('''() => ({frames: motionLab.data.frames, backend: motionLab.data.backend,
        ballFrames: motionLab.data.ball.pose.length, joints: motionLab.data.joint_names.length,
        scene: motionLab.scene, field: motionLab.data.scene,
        bodyFrames: motionLab.data.policy.body_p.length})''')
    assert info['frames'] == info['ballFrames'] == info['bodyFrames'] == 612, info
    assert info['joints'] == 22 and info['scene'] == 'football', info
    assert page.locator('#viewport > canvas').count() == 1
    page.locator('#timeline').evaluate("el => {el.value=200; el.dispatchEvent(new Event('input',{bubbles:true}));}")
    page.screenshot(path=str(out / 'motionlab_football.png'), full_page=True)
    assert not errors, errors
    (out / 'browser_validation.json').write_text(json.dumps({'url':url, 'errors':errors, **info}, ensure_ascii=False, indent=2))
    print(json.dumps(info, ensure_ascii=False))
    browser.close()
