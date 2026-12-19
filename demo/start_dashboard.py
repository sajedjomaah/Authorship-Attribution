"""Start the local dashboard with its isolated UI dependency overlay."""
from pathlib import Path
import sys,os
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'demo/local/ui_deps'));sys.path.insert(0,str(ROOT))
from streamlit.web import cli
headless='true' if '--headless' in sys.argv or os.environ.get('NLP_DEMO_HEADLESS')=='1' else 'false'
sys.argv=['streamlit','run',str(ROOT/'demo/app.py'),'--global.developmentMode=false','--server.address=127.0.0.1','--server.port='+os.environ.get('NLP_DEMO_PORT','8501'),'--server.fileWatcherType=none','--server.headless='+headless,'--browser.gatherUsageStats=false','--server.enableCORS=true','--server.enableXsrfProtection=true','--logger.level=warning','--theme.base=light','--theme.primaryColor=#147D86','--theme.backgroundColor=#FFFFFF','--theme.secondaryBackgroundColor=#EDF4F6','--theme.textColor=#243B4B']
if __name__=='__main__':sys.exit(cli.main())
