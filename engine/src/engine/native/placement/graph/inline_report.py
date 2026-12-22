# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
from refill_report import collect,models,summarize,stats

if __name__=='__main__':
    root=Path(__file__).parent
    print((root/'refills.csv').read_text().splitlines()[0])
    for name in models:
        data,counts=collect((root/(name+'.inline.txt')).read_text().splitlines(),name)
        for m in range(4):
            row=summarize(data,m)+stats(counts,m,0)+stats(counts,m,1)
            print(name,m,*(f'{v:.4f}' for v in row),sep=',')
