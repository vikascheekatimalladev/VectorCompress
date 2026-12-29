"""Build the static Vercel site with Python 3.11+ and npm ci."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import shutil, tomllib, json
base = Path(__file__).resolve().parent
src = base / 'src'
out = base / 'site'
out.mkdir(exist_ok=True)
shutil.copytree(base/'node_modules/@stlite/browser/build',out/'runtime',dirs_exist_ok=True,ignore=shutil.ignore_patterns('*.map','*.d.ts'))
with ZipFile(out/'vectorcompress.zip','w',ZIP_DEFLATED) as z:
    for path in sorted(src.rglob('*')):
        if path.is_file() and path.suffix in {'.py','.png','.json','.csv'}:
            z.write(path,path.relative_to(src))
config=tomllib.loads((src/'.streamlit/config.toml').read_text())
options = {f'{k}.{key}':value for k,m in config.items() for key,value in m.items() if key not in ('address','fileWatcherType')}
shutil.copytree(base/'web',out,dirs_exist_ok=True)
shutil.copyfile(base/'index.html',out/'index.html')
(out/'lab.html').write_text((base/'lab.html').read_text().replace('__CONFIG__',json.dumps(options)))
shutil.copyfile(base/'vercel.json',out/'vercel.json')
