"""python trace.py photo.jpg  ->  wheels.json + preview.png, using the website's own tracing.
Needs: pip install playwright && playwright install chromium"""
import sys,threading,functools,pathlib,http.server as H
from playwright.sync_api import sync_playwright
class Q(H.SimpleHTTPRequestHandler):
    def log_message(self,*a):pass
srv=H.ThreadingHTTPServer(('127.0.0.1',0),functools.partial(Q,directory=str(pathlib.Path(__file__).resolve().parent)))
threading.Thread(target=srv.serve_forever,daemon=True).start()
with sync_playwright() as p:
    g=p.chromium.launch(args=['--enable-unsafe-swiftshader']).new_page()
    g.goto(f'http://127.0.0.1:{srv.server_port}');g.click('#lamp');g.set_input_files('#file',sys.argv[1])
    g.wait_for_function("!document.getElementById('fix').hidden||/couldn.t find a face|little knot|didn.t load|try another|handsome sandwich|only sew/.test(document.getElementById('note').textContent)",timeout=120000)
    if not g.is_visible('#ok'):sys.exit(g.inner_text('#note'))
    g.click('#ok');open('wheels.json','w').write(g.evaluate('JSON.stringify(D)'))
    g.eval_on_selector('#s','e=>{e.value=1000;e.oninput()}');g.wait_for_timeout(1000);g.locator('#c').screenshot(path='preview.png')
