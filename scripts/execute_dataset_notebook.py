"""Execute the audit notebook with IPython and save real captured outputs.

This lightweight runner uses the installed IPython runtime without a kernel
server. Normal Jupyter Run All is also supported. Stop on the first error.
"""
import json
import argparse
from pathlib import Path

from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('notebook', nargs='?', default='notebooks/01_dataset_exploration.ipynb')
    args = parser.parse_args()
    path = root / args.notebook
    notebook = json.loads(path.read_text(encoding='utf-8'))
    shell = InteractiveShell.instance()
    count = 0
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        count += 1
        cell['outputs'] = []
        cell['execution_count'] = count
        with capture_output() as captured:
            result = shell.run_cell(''.join(cell['source']), store_history=False)
        if result.error_before_exec or result.error_in_exec:
            raise RuntimeError(f'Notebook cell {count} failed: {captured.stdout} {captured.stderr}')
        for name, value in [('stdout', captured.stdout), ('stderr', captured.stderr)]:
            if value:
                cell['outputs'].append(dict(output_type='stream', name=name, text=value))
        for output in captured.outputs:
            cell['outputs'].append(dict(output_type='display_data', data=output.data,
                                        metadata=output.metadata or {}))
    path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'Executed and saved {count} code cells: {path}')


if __name__ == '__main__':
    main()
