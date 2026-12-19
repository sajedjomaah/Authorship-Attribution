"""Run unittest with exact method and skip-event accounting (subtests can skip too)."""
import argparse
import json
from pathlib import Path
import sys
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

class CountedResult(unittest.TextTestResult):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.successful_methods=[]
        self.skipped_methods=set()
        self.skip_events=[]
    def addSuccess(self,test):
        super().addSuccess(test)
        self.successful_methods.append(test.id())
    def addSkip(self,test,reason):
        super().addSkip(test,reason)
        parent=getattr(test,'test_case',test)
        self.skipped_methods.add(parent.id())
        self.skip_events.append(dict(test=test.id(),method=parent.id(),reason=reason))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'))
    result=unittest.TextTestRunner(verbosity=2,resultclass=CountedResult).run(suite)
    report=dict(test_methods_run=result.testsRun,successful_methods=len(result.successful_methods),
                skipped_methods=len(result.skipped_methods),skip_records=len(result.skip_events),
                failures=len(result.failures),errors=len(result.errors),
                skipped=result.skip_events,status='passed' if result.wasSuccessful() else 'failed',
                accounting='Successful methods reported by addSuccess; subtest skips count as events and their parent as a skipped method.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='skipped'},indent=2))
    return 0 if result.wasSuccessful() else 1
if __name__=='__main__':
    raise SystemExit(main())
