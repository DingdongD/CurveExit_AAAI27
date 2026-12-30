"""Exercise real WebGL output, shared cameras, playback and mobile framing."""
import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8766/demo/')
    args = parser.parse_args()
    output = Path('results/3d-browser')
    output.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel='chromium-headless-shell', args=['--enable-webgl', '--use-gl=angle', '--use-angle=swiftshader'])
        page = browser.new_page(viewport={'width':1440, 'height':1050})
        errors = []
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.goto(args.url)
        page.wait_for_function("document.querySelector('#status').textContent === 'Paused'")
        assert page.locator('#cloud-a').get_attribute('data-engine') == 'three-webgl'
        assert page.locator('#eval-a').inner_text() == '512'
        assert page.locator('#eval-b').inner_text() == '23'
        assert page.locator('#skip-b').inner_text() == '400'
        assert page.locator('#bit-b').inner_text() == '86'
        assert page.locator('#strip-b .active').count() == 7
        right = page.locator('#cloud-b')
        original = right.evaluate('c=>c.toDataURL()')
        page.locator('#boxes').uncheck()
        assert right.evaluate('c=>c.toDataURL()') != original
        page.locator('#boxes').check()
        page.locator('#next').click()
        assert page.locator('#strip-b .active').count() == 15
        assert right.evaluate('c=>c.toDataURL()') != original
        page.locator('[data-mode=samples]').click()
        page.locator('#scrub').fill('24')
        page.locator('#scrub').dispatch_event('input')
        assert page.locator('#selected-b').inner_text() == '24 / 64'
        assert page.locator('#overlap-b').inner_text() == '100.0%'
        canvas = page.locator('#cloud-a')
        def pixels():
            return canvas.evaluate('''c => {const gl=c.getContext('webgl2'); const a=new Uint8Array(c.width*c.height*4);gl.readPixels(0,0,c.width,c.height,gl.RGBA,gl.UNSIGNED_BYTE,a); let bright=0;for(let i=0;i<a.length;i+=4)if(Math.max(a[i],a[i+1],a[i+2])>110)bright++;return bright;}''')
        assert pixels() > 150, 'Real point cloud must be visible, not only the background'
        before = canvas.get_attribute('data-camera')
        frame_before = canvas.evaluate('c=>c.toDataURL()')
        bounds = canvas.bounding_box()
        page.mouse.move(bounds['x']+bounds['width']*.4, bounds['y']+bounds['height']*.5)
        page.mouse.down()
        page.mouse.move(bounds['x']+bounds['width']*.65,bounds['y']+bounds['height']*.6,steps=12)
        page.mouse.up()
        page.wait_for_timeout(300)
        assert canvas.get_attribute('data-camera') != before
        assert canvas.evaluate('c=>c.toDataURL()') != frame_before
        assert canvas.get_attribute('data-camera') == page.locator('#cloud-b').get_attribute('data-camera')
        before = canvas.get_attribute('data-camera')
        page.mouse.wheel(0,200)
        page.wait_for_timeout(300)
        assert canvas.get_attribute('data-camera') != before
        second=page.locator('#cloud-b')
        before=second.get_attribute('data-camera')
        bounds=second.bounding_box()
        page.mouse.move(bounds['x']+bounds['width']*.4,bounds['y']+bounds['height']*.5)
        page.keyboard.down('Shift')
        page.mouse.down()
        page.mouse.move(bounds['x']+bounds['width']*.55,bounds['y']+bounds['height']*.6,steps=8)
        page.mouse.up()
        page.keyboard.up('Shift')
        page.wait_for_timeout(100)
        assert second.get_attribute('data-camera') != before
        assert second.get_attribute('data-camera') == canvas.get_attribute('data-camera')
        page.locator('[data-plane="xy"]').click()
        page.locator('[data-plane="3d"]').click()
        canvas.click()
        page.locator('#autorotate').check()
        before = canvas.get_attribute('data-camera')
        page.wait_for_timeout(400)
        assert canvas.get_attribute('data-camera') != before
        page.locator('#cloud-b').click()
        page.wait_for_timeout(300)
        assert page.evaluate("document.querySelector('#cloud-a').dataset.camera === document.querySelector('#cloud-b').dataset.camera"), 'Rotation stays synchronized when active pane changes'
        page.locator('#autorotate').uncheck()
        page.locator('#path').check()
        page.locator('[data-mode=distance]').click()
        page.locator('#next').click()
        assert page.locator('#step').inner_text() == '25 / 64'
        page.locator('#back').click()
        page.locator('#speed').select_option('80')
        page.locator('#play').click()
        page.wait_for_function("Number(document.querySelector('#scrub').value)>25")
        page.locator('#play').click()
        page.locator('#scrub').fill('24')
        page.locator('#scrub').dispatch_event('input')
        page.locator('[data-mode=candidates]').click()
        page.locator('#path').uncheck()
        for width, height in [(1440,1050),(901,844),(900,844),(700,844),(651,844),(390,844),(320,844)]:
            page.set_viewport_size({'width':width,'height':height})
            page.wait_for_timeout(300)
            assert not page.evaluate('document.documentElement.scrollWidth > innerWidth')
            assert canvas.bounding_box()['height'] >= 240
            assert pixels() > 100
            page.locator('#camera-reset').click()
            assert right.evaluate('''c => {
                const gl=c.getContext('webgl2'), a=new Uint8Array(c.width*c.height*4);
                gl.readPixels(0,0,c.width,c.height,gl.RGBA,gl.UNSIGNED_BYTE,a);
                let pink=0, cyan=0;
                for(let i=0;i<a.length;i+=4){
                    if(a[i]>220 && a[i+1]<175 && a[i+2]>125) pink++;
                    if(a[i]<160 && a[i+1]>180 && a[i+2]>225) cyan++;
                }
                return pink>10 && cyan>5;
            }'''), f'Missing candidate colors at {width}px'
            framed = canvas.evaluate('''async c => {
                const T=await import('./vendor/three/three.module.js');
                const data=await (await fetch('traces.json')).json();
                const points=data.datasets[0].points;
                const lo=[0,1,2].map(k=>Math.min(...points.map(p=>p[k])));
                const hi=[0,1,2].map(k=>Math.max(...points.map(p=>p[k])));
                const scale=2/Math.max(...hi.map((v,k)=>v-lo[k]));
                const camera=new T.PerspectiveCamera(40,c.clientWidth/c.clientHeight,.01,100);
                const pose=JSON.parse(c.dataset.camera);
                camera.up.set(0,0,1);camera.position.fromArray(pose);camera.lookAt(new T.Vector3(...pose.slice(3)));camera.updateMatrixWorld();
                return points.every(p=>{const q=new T.Vector3(...p.map((v,k)=>(v-(lo[k]+hi[k])/2)*scale)).project(camera);return Math.abs(q.x)<1&&Math.abs(q.y)<1&&Math.abs(q.z)<1;});
            }''')
            assert framed, f'All default-cloud points must fit at {width}px'
            page.screenshot(path=str(output/f'{width}.png'), full_page=True)
        page.locator('#dataset').select_option('clusters')
        assert page.locator('#step').inner_text() == '10 / 64'
        page.locator('#reset').click()
        assert page.locator('#step').inner_text() == '0 / 64'
        page.locator('#method-b').select_option('random')
        assert page.locator('#work-b').inner_text() == 'Not applicable'
        with page.expect_download() as pending:
            page.locator('#download').click()
        assert pending.value.suggested_filename == 'fpsbench-comparison.json'
        lost=browser.new_page()
        lost.goto(args.url)
        lost.wait_for_function("document.querySelector('#status').textContent === 'Paused'")
        lost.locator('#scrub').fill('24')
        lost.locator('#scrub').dispatch_event('input')
        lost.locator('#cloud-a').evaluate("c=>c.getContext('webgl2').getExtension('WEBGL_lose_context').loseContext()")
        lost.locator('#error').wait_for(state='visible')
        lost.set_viewport_size({'width':900,'height':844})
        lost.wait_for_timeout(150)
        assert lost.locator('#next').is_disabled()
        assert lost.locator('#back').is_disabled()
        lost.close()
        failed = browser.new_page()
        failed.route('**/traces.json', lambda route: route.fulfill(status=503, body='unavailable'))
        failed.goto(args.url)
        failed.locator('#error').wait_for(state='visible')
        assert failed.locator('#play').is_disabled()
        unavailable=browser.new_page()
        unavailable.add_init_script("HTMLCanvasElement.prototype.getContext = () => null")
        unavailable.goto(args.url)
        unavailable.locator('#error').wait_for(state='visible')
        assert unavailable.locator('#play').is_disabled()
        assert unavailable.locator('[data-plane="xy"]').is_disabled()
        assert unavailable.locator('#autorotate').is_disabled()
        assert not errors, errors
        browser.close()
    print('3D checks passed: WebGL pixels, orbit, zoom, synchronized cameras, rotation, playback, export, errors and desktop/mobile')


if __name__ == '__main__':
    main()
