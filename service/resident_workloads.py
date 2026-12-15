# SPDX-License-Identifier: MIT
"""Fixed prompts and common HTTP measurements for resident text servers."""
import http.client,json,time,os
from pathlib import Path
tasks={
 'italiano':'Scrivi in italiano una frase di massimo dieci parole che contenga la parola mare.',
 'shell':'Quale comando Linux mostra la cartella corrente? Rispondi con il solo comando.',
 'codice':'Completa questa funzione Python. Rispondi solo con la riga di return.\ndef doppio(x):',
 'revisione':'Quale errore genera Python con 1/0? Scrivi solo il nome della classe.',
 'sintesi':'Il consiglio ha approvato il bilancio lunedì. La seduta è durata due ore. Riassumi in quattro parole.',
 'json':'Restituisci solo un oggetto JSON con chiave numero e valore intero 7.',
 'dialogo':'Quale parola ti ho chiesto di ricordare? Rispondi con la parola sola.',
 'lungo':'Qual è il codice in apertura? Rispondi solo con il codice.'}
def render(key):
    context=''
    if key=='dialogo':
        context='<|im_start|>user\nRicorda la parola LIMONE.<|im_end|>\n<|im_start|>assistant\nOK<|im_end|>\n'
    if key=='lungo':
        context='<|im_start|>user\nCodice in apertura: ZEBRA.\n'+''.join(f'Riga {i}: dato {i*37%101}.\n' for i in range(100))+'<|im_end|>\n<|im_start|>assistant\nOK<|im_end|>\n'
    return context+'<|im_start|>user\n'+tasks[key]+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
def post(port,path,data):
    c=http.client.HTTPConnection('127.0.0.1',port,timeout=140)
    c.request('POST',path,json.dumps(data),{'Content-Type':'application/json'})
    r=c.getresponse()
    if r.status!=200:raise RuntimeError((r.status,r.read(300)))
    return c,r
def encode(port,text):
    c,r=post(port,'/tokenize',dict(content=text,add_special=False,parse_special=True))
    ids=json.load(r)['tokens']
    c.close()
    return ids
def stats(pid):
    f=Path('/proc')/str(pid)
    times=(f/'stat').read_text().split()
    rss=next(int(l.split()[1]) for l in (f/'status').read_text().splitlines() if l.startswith('VmRSS:'))
    return (int(times[13])+int(times[14]))/os.sysconf('SC_CLK_TCK'),rss
def temp():
    return max(int(p.read_text()) for p in Path('/sys/class/thermal').glob('thermal_zone*/temp'))
def measure(port,pid,model,label,ids,limit,*,batch_tail=False,cache_prompt=False):
    cpu,rss=stats(pid)
    entry=temp()
    t=time.monotonic()
    c,r=post(port,'/v1/completions',dict(model=model,prompt=ids,stream=True,temperature=0,seed=42,
          max_tokens=limit,cache_prompt=cache_prompt,rocket_batch_tail=batch_tail,stream_options=dict(include_usage=True)))
    if r.headers.get_content_type()!='text/event-stream':raise ValueError('expected SSE')
    text=''; done=False; first=finish=usage=timings=None
    for line in r:
        if not line.strip() or line.startswith(b':'):continue
        if done or not line.startswith(b'data:'):raise ValueError('invalid stream')
        chunk=line[5:].strip()
        if chunk==b'[DONE]':
            done=True
            continue
        obj=json.loads(chunk)
        if obj.get('usage'):usage=obj['usage']
        if obj.get('timings'):timings=obj['timings']
        for choice in obj['choices']:
            if choice.get('text'):
                if first is None:first=time.monotonic()-t
                text+=choice['text']
            if choice.get('finish_reason'):finish=choice['finish_reason']
    duration=time.monotonic()-t
    c.close()
    cpu2,rss2=stats(pid)
    if not (done and finish and usage and usage['prompt_tokens']==len(ids) and text):
        raise ValueError((label,finish,usage,len(ids),text[:100]))
    if not cache_prompt and usage.get('prompt_tokens_details', {}).get('cached_tokens', 0):
        raise ValueError('unexpected cache hit')
    return dict(label=label,usage=usage,finish=finish,seconds=duration,first=first,text=text,timings=timings,
                cpu_seconds=cpu2-cpu,rss_kib=[rss,rss2],temp_mc=[entry,temp()])


def main():
    """Probe an already supervised local server. No board configuration."""
    import argparse
    import hashlib
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--pid', type=int, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--prompt', type=Path, required=True)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--tokenize', action='store_true')
    tails = parser.add_mutually_exclusive_group()
    tails.add_argument('--auto-tail', action='store_true',
                       help='select the Rocket prefill path after cache reuse')
    tails.add_argument('--compare-tails', action='store_true',
                        help='pair default and padded Rocket requests, including 127/128/129 tokens')
    args = parser.parse_args()
    if args.pid <= 0 or not 1 <= args.port <= 65535:
        parser.error('invalid PID or port')
    raw = args.prompt.read_bytes()
    if hashlib.sha256(raw).hexdigest() != '0741f361b9d90549d5c21869b12d7e3d2c72d92822aa8723ac417578f398d079':
        parser.error('expected the 512-token G1 fixture')
    prompt, = json.loads(raw)
    if args.tokenize:
        inputs = {k: encode(args.port, render(k)) for k in tasks}
        with args.inputs.open('x') as out:
            json.dump(inputs, out)
    else:
        inputs = json.loads(args.inputs.read_bytes())
    if list(inputs) != list(tasks) or any(
        not isinstance(v, list) or not 0 < len(v) <= 4064 or
        any(type(t) is not int or t < 0 for t in v) for v in inputs.values()
    ):
        parser.error('invalid task windows')
    if args.compare_tails:
        def run(key, rep, batch):
            ids = inputs.get(key, prompt)
            limit = 32 if key in tasks else 8 if key in inputs else 129
            result = measure(args.port, args.pid, args.model, f'{key}-{rep}-{int(batch)}',
                             ids, limit, batch_tail=batch)
            print(json.dumps(result), flush=True)

        run('warm', 0, False)
        for n in (127, 128, 129):
            inputs[str(n)] = prompt[:n]
        cases = ['shell', '127', '128', '129', 'italiano', 'codice', 'revisione',
                 'sintesi', 'json', 'dialogo', 'shell', 'shell', 'lungo']
        counts = {}
        for i, key in enumerate(cases):
            rep = counts[key] = counts.get(key, 0) + 1
            first_batch = rep % 2 == 0 if key == 'shell' else i % 2 == 1
            run(key, rep, first_batch)
            run(key, rep, not first_batch)
        run('final', 0, True)
        return
    for key in ['warm', 'g1a', 'g1b', 'g1c', *inputs]:
        record = measure(args.port, args.pid, args.model, key, inputs.get(key, prompt),
                         32 if key in inputs else 129, batch_tail="auto" if args.auto_tail else False)
        print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
