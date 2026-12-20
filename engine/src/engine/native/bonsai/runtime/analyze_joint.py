# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
from analyze_single import parse,report

if __name__=='__main__':
    modes=('paired','joint')
    lines=Path(__file__).with_name('joint.txt').read_text().splitlines()
    report(parse(lines,modes,'joint-pairs'),modes)
