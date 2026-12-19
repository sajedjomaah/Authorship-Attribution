"""Install the documented stack in the new isolated environment,recording real output."""
from pathlib import Path
import json,subprocess,time,sys,datetime
ROOT=Path(__file__).resolve().parents[3];BASE=ROOT/'verification/phase5';ENV=BASE/'local/venv';python=ENV/'Scripts/python.exe'
for _ in range(1200):
 if python.exists() and (ENV/'Lib/site-packages/pip/__init__.py').is_file():break
 time.sleep(1)
else:raise TimeoutError('Workspace preparation did not finish.')
# EnvBuilder writes a final setup marker only after pip is ready;give the short
# ensurepip child time to finish before concurrently invoking that same environment.
time.sleep(3)
command=[str(python),'-B','-m','pip','install','-r',str(BASE/'environment_requirements.txt')]
started=datetime.datetime.now(datetime.timezone.utc).isoformat()
with (BASE/'local/environment_install.log').open('w',encoding='utf-8') as log:
 result=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
(BASE/'environment_installation.json').write_text(json.dumps(dict(started_utc=started,command=['<clean-python>','-B','-m','pip','install','-r','verification/phase5/environment_requirements.txt'],returncode=result.returncode,log='local/environment_install.log',existing_environments_modified=False),indent=2)+'\n',encoding='utf-8')
print('ENVIRONMENT_INSTALL_EXIT',result.returncode,flush=True)
if result.returncode:sys.exit(result.returncode)
subprocess.run([str(python),'-B','-m','pip','check'],check=True)
freeze=subprocess.check_output([str(python),'-B','-m','pip','freeze'],text=True)
(BASE/'installed_versions.txt').write_text(freeze,encoding='utf-8')
subprocess.run([str(python),'-B','-m','ipykernel','install','--prefix',str(BASE/'local/jupyter'),'--name','phase5-clean','--display-name','Phase5 clean CPU'],check=True)
print('CLEAN_ENVIRONMENT_READY',flush=True)
