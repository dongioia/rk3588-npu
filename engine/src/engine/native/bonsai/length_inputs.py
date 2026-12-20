# SPDX-License-Identifier: AGPL-3.0-only
"""Use the same prompt and length order in both independent processes."""
from pathlib import Path

def inputs(s):
    old='for(auto name:{"porto.txt","queue.txt"}){'
    assert s.count(old)==1 and s.count('constexpr int n=64,steps=16;')==1
    s=s.replace('constexpr int n=64,steps=16;', 'constexpr int steps=16;')
    return s.replace(old,'''for(auto name:{"porto.txt","queue.txt","garden.txt","chart.txt"})
 for(int length=0;length<3;length++){
 constexpr int order_n[]={64,32,128};
 int n=order_n[(length+index/3)%3];
 cout<<"input "<<index<<" "<<name<<" "<<n<<endl;''')

if __name__=="__main__":
    with Path("length_oracle.cpp").open("x") as f:
        f.write(inputs(Path("bench.cpp").read_text()))
